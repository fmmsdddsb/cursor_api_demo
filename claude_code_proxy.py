#!/usr/bin/env python3
"""
Anthropic Messages API proxy that translates requests to Cursor's API.

Allows Claude Code (and any Anthropic-compatible client) to use Cursor's backend.

Usage:
    python claude_code_proxy.py [--port 8082] [--host 127.0.0.1]

Then configure Claude Code:
    export ANTHROPIC_BASE_URL=http://127.0.0.1:8082
    export ANTHROPIC_API_KEY=dummy
    claude
"""

import asyncio
import json
import uuid
import time
import sys
import os
import argparse
import logging
from typing import Optional, Dict, List, Any, Tuple

import httpx
from aiohttp import web

from cursor_auth_reader import CursorAuthReader
from cursor_chat_proto import ProtobufEncoder, ProtobufDecoder

# Stream chunk types
CHUNK_TEXT = "text"
CHUNK_THINKING = "thinking"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("proxy")

# ---------------------------------------------------------------------------
# Model mapping: Anthropic model names -> Cursor model names
# ---------------------------------------------------------------------------
MODEL_MAP = {
    # Claude 3.5
    "claude-3-5-sonnet-20241022": "claude-3.5-sonnet",
    "claude-3.5-sonnet": "claude-3.5-sonnet",
    "claude-3-5-haiku-20241022": "claude-3.5-haiku",
    "claude-3.5-haiku": "claude-3.5-haiku",
    # Claude 4 Sonnet
    "claude-sonnet-4-20250514": "claude-4-sonnet",
    "claude-4-sonnet": "claude-4-sonnet",
    # Claude 4 Opus
    "claude-opus-4-20250514": "claude-4-opus",
    "claude-4-opus": "claude-4-opus",
    # Claude 4.5 Haiku
    "claude-haiku-4-5-20251001": "claude-4.5-haiku",
    "claude-4.5-haiku": "claude-4.5-haiku",
    # Claude 4.5 Sonnet
    "claude-4.5-sonnet": "claude-4.5-sonnet-thinking",
    # Claude 4.5 Opus
    "claude-4.5-opus": "claude-4.5-opus-high-thinking",
    # Claude 4.6 Sonnet (Cursor uses "claude-4.6-sonnet-medium-thinking")
    "claude-sonnet-4-6-20250620": "claude-4.6-sonnet-medium-thinking",
    "claude-sonnet-4-6": "claude-4.6-sonnet-medium-thinking",
    "claude-4.6-sonnet": "claude-4.6-sonnet-medium-thinking",
    # Claude 4.6 Opus
    "claude-opus-4-6": "claude-4.6-opus-high-thinking",
    "claude-4.6-opus": "claude-4.6-opus-high-thinking",
}

DEFAULT_CURSOR_MODEL = "claude-4.6-opus-high-thinking"


def map_model(anthropic_model: str) -> str:
    return MODEL_MAP.get(anthropic_model, DEFAULT_CURSOR_MODEL)


# ---------------------------------------------------------------------------
# Cursor protocol helpers (reusing existing codebase logic)
# ---------------------------------------------------------------------------

class CursorBackend:
    """Thin wrapper around the Cursor HTTP/2 + ConnectRPC protocol."""

    def __init__(self):
        self.auth_reader = CursorAuthReader()
        self.token = self.auth_reader.get_bearer_token()
        self.base_url = "https://api2.cursor.sh"

        if not self.token:
            log.error("No Cursor auth token found. Make sure Cursor is logged in.")
            sys.exit(1)

        self.auth_token = self.token
        if "::" in self.auth_token:
            self.auth_token = self.auth_token.split("::")[1]

        import hashlib, platform
        self.session_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, self.auth_token))
        self.client_key = hashlib.sha256(self.auth_token.encode()).hexdigest()
        self.machine_id = self._get_machine_id()

        log.info("Cursor backend initialized (token: %s...)", self.auth_token[:12])

    def _get_machine_id(self) -> Optional[str]:
        import sqlite3
        db_path = self.auth_reader.storage_path
        if not db_path:
            return None
        try:
            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()
            cur.execute("SELECT value FROM ItemTable WHERE key = 'storage.serviceMachineId'")
            row = cur.fetchone()
            conn.close()
            if row:
                val = row[0]
                return val.decode("utf-8") if isinstance(val, bytes) else val
        except Exception:
            pass
        return None

    def _checksum(self) -> str:
        import hashlib
        machine_id = self.machine_id or hashlib.sha256(
            (self.auth_token + "machineId").encode()
        ).hexdigest()

        ts = int(time.time() * 1000 // 1_000_000)
        ba = bytearray([
            (ts >> 40) & 255, (ts >> 32) & 255, (ts >> 24) & 255,
            (ts >> 16) & 255, (ts >> 8) & 255, ts & 255,
        ])
        t = 165
        for i in range(len(ba)):
            ba[i] = ((ba[i] ^ t) + (i % 256)) & 255
            t = ba[i]

        alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
        enc = ""
        for i in range(0, len(ba), 3):
            a = ba[i]
            b = ba[i + 1] if i + 1 < len(ba) else 0
            c = ba[i + 2] if i + 2 < len(ba) else 0
            enc += alpha[a >> 2]
            enc += alpha[((a & 3) << 4) | (b >> 4)]
            if i + 1 < len(ba):
                enc += alpha[((b & 15) << 2) | (c >> 6)]
            if i + 2 < len(ba):
                enc += alpha[c & 63]
        return f"{enc}{machine_id}"

    def _headers(self) -> Dict[str, str]:
        import platform
        return {
            "authorization": f"Bearer {self.auth_token}",
            "connect-accept-encoding": "gzip",
            "connect-protocol-version": "1",
            "content-type": "application/connect+proto",
            "user-agent": "connect-es/1.6.1",
            "x-amzn-trace-id": f"Root={uuid.uuid4()}",
            "x-client-key": self.client_key,
            "x-cursor-checksum": self._checksum(),
            "x-cursor-client-version": "2.6.22",
            "x-cursor-client-type": "ide",
            "x-cursor-client-os": sys.platform,
            "x-cursor-client-arch": platform.machine(),
            "x-cursor-client-device-type": "desktop",
            "x-cursor-timezone": "Asia/Shanghai",
            "x-ghost-mode": "true",
            "x-request-id": str(uuid.uuid4()),
            "x-session-id": self.session_id,
            "Host": "api2.cursor.sh",
        }

    # -- Protobuf encoding (Ask mode) --

    def _encode_message(self, content: str, role: int, msg_id: str,
                        chat_mode_enum: Optional[int] = None) -> bytes:
        msg = b""
        msg += ProtobufEncoder.encode_field(1, 2, content)
        msg += ProtobufEncoder.encode_field(2, 0, role)
        msg += ProtobufEncoder.encode_field(13, 2, msg_id)
        if chat_mode_enum is not None:
            msg += ProtobufEncoder.encode_field(47, 0, chat_mode_enum)
        return msg

    def _encode_request(self, messages: List[Dict], model_name: str) -> bytes:
        msg = b""
        formatted = []
        msg_ids = []

        for m in messages:
            role_str = m.get("role", "user")
            if role_str == "assistant":
                role_int = 2
            else:
                role_int = 1
            mid = str(uuid.uuid4())
            content = m.get("content", "")
            if isinstance(content, list):
                # Handle Anthropic content blocks format
                parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(block["text"])
                    elif isinstance(block, str):
                        parts.append(block)
                content = "\n".join(parts)
            formatted.append({"content": content, "role": role_int, "messageId": mid,
                              "chatModeEnum": 1 if role_int == 1 else None})
            msg_ids.append({"messageId": mid, "role": role_int})

        for fm in formatted:
            mb = self._encode_message(fm["content"], fm["role"],
                                      fm["messageId"], fm.get("chatModeEnum"))
            msg += ProtobufEncoder.encode_field(1, 2, mb)

        msg += ProtobufEncoder.encode_field(2, 0, 1)

        inst = ProtobufEncoder.encode_field(1, 2, "")
        msg += ProtobufEncoder.encode_field(3, 2, inst)
        msg += ProtobufEncoder.encode_field(4, 0, 1)

        model_msg = b""
        model_msg += ProtobufEncoder.encode_field(1, 2, model_name)
        model_msg += ProtobufEncoder.encode_field(4, 2, b"")
        msg += ProtobufEncoder.encode_field(5, 2, model_msg)

        msg += ProtobufEncoder.encode_field(8, 2, "")
        msg += ProtobufEncoder.encode_field(13, 0, 1)

        # CursorSetting
        cs = b""
        cs += ProtobufEncoder.encode_field(1, 2, "cursor\\aisettings")
        cs += ProtobufEncoder.encode_field(3, 2, b"")
        u6 = ProtobufEncoder.encode_field(1, 2, b"") + ProtobufEncoder.encode_field(2, 2, b"")
        cs += ProtobufEncoder.encode_field(6, 2, u6)
        cs += ProtobufEncoder.encode_field(8, 0, 1)
        cs += ProtobufEncoder.encode_field(9, 0, 1)
        msg += ProtobufEncoder.encode_field(15, 2, cs)

        msg += ProtobufEncoder.encode_field(19, 0, 1)
        msg += ProtobufEncoder.encode_field(23, 2, str(uuid.uuid4()))

        # Metadata
        import platform
        from datetime import datetime
        meta = b""
        meta += ProtobufEncoder.encode_field(1, 2, sys.platform)
        meta += ProtobufEncoder.encode_field(2, 2, platform.machine())
        meta += ProtobufEncoder.encode_field(3, 2, "6.13.0")
        meta += ProtobufEncoder.encode_field(4, 2, sys.executable or "/usr/bin/python3")
        meta += ProtobufEncoder.encode_field(5, 2, datetime.now().isoformat())
        msg += ProtobufEncoder.encode_field(26, 2, meta)

        msg += ProtobufEncoder.encode_field(27, 0, 0)

        for mid in msg_ids:
            mi = b""
            mi += ProtobufEncoder.encode_field(1, 2, mid["messageId"])
            mi += ProtobufEncoder.encode_field(3, 0, mid["role"])
            msg += ProtobufEncoder.encode_field(30, 2, mi)

        msg += ProtobufEncoder.encode_field(35, 0, 0)
        msg += ProtobufEncoder.encode_field(38, 0, 0)
        msg += ProtobufEncoder.encode_field(46, 0, 1)
        msg += ProtobufEncoder.encode_field(47, 2, "")
        msg += ProtobufEncoder.encode_field(48, 0, 0)
        msg += ProtobufEncoder.encode_field(49, 0, 0)
        msg += ProtobufEncoder.encode_field(51, 0, 0)
        msg += ProtobufEncoder.encode_field(53, 0, 1)
        msg += ProtobufEncoder.encode_field(54, 2, "Ask")
        return msg

    def build_body(self, messages: List[Dict], model: str) -> tuple[bytes, bool]:
        import gzip as gz
        req = ProtobufEncoder.encode_field(1, 2, self._encode_request(messages, model))
        compressed = len(messages) >= 3
        if compressed:
            req = gz.compress(req)
        magic = 0x01 if compressed else 0x00
        length_bytes = len(req).to_bytes(4, "big")
        return bytes([magic]) + length_bytes + req, compressed

    async def stream_chat(self, messages: List[Dict], model: str):
        """Async generator yielding (chunk_type, content) tuples.

        For thinking models, text deltas arriving before the field-25
        separator are labelled CHUNK_THINKING; after it, CHUNK_TEXT.
        Non-thinking models always yield CHUNK_TEXT.
        """
        is_thinking_model = "thinking" in model
        phase = CHUNK_THINKING if is_thinking_model else CHUNK_TEXT

        url = f"{self.base_url}/aiserver.v1.ChatService/StreamUnifiedChatWithTools"
        headers = self._headers()
        body, compressed = self.build_body(messages, model)
        if compressed:
            headers["connect-content-encoding"] = "gzip"

        timeout = httpx.Timeout(connect=15.0, read=180.0, write=15.0, pool=15.0)
        async with httpx.AsyncClient(http2=True, timeout=timeout) as client:
            async with client.stream("POST", url, headers=headers, content=body) as resp:
                if resp.status_code != 200:
                    error_body = await resp.aread()
                    error_text = error_body.decode("utf-8", errors="ignore")[:500]
                    log.error("Cursor API returned %d: %s", resp.status_code, error_text)
                    raise RuntimeError(
                        f"Cursor API error {resp.status_code}: {error_text}"
                    )
                log.info("HTTP Request: POST %s \"HTTP/2 %d %s\"",
                         url, resp.status_code, "OK")
                buf = bytearray()
                frame_idx = 0
                async for raw_chunk in resp.aiter_bytes():
                    buf.extend(raw_chunk)
                    while len(buf) >= 5:
                        msg_type = buf[0]
                        msg_len = int.from_bytes(buf[1:5], "big")
                        if len(buf) < 5 + msg_len:
                            break
                        payload = bytes(buf[5:5 + msg_len])
                        buf = buf[5 + msg_len:]
                        frame_idx += 1
                        if msg_len == 0:
                            continue
                        result = self._extract_content(msg_type, payload)
                        if result is None:
                            log.debug("Frame #%d: type=%d len=%d -> skip",
                                      frame_idx, msg_type, msg_len)
                            continue
                        rtype, rcontent = result
                        if rtype == "separator":
                            if phase == CHUNK_THINKING:
                                log.info("Thinking phase complete, switching to text")
                            phase = CHUNK_TEXT
                        elif rtype == "text":
                            yield (phase, rcontent)

    def _extract_content(self, msg_type: int, payload: bytes) -> Optional[Tuple[str, str]]:
        """Extract typed content from a ConnectRPC frame.

        Returns ("text", content), ("separator", "") for thinking boundary,
        or None for non-content frames (metadata, trailers, stats).
        """
        import gzip as gz
        try:
            if msg_type == 1:
                payload = gz.decompress(payload)
                msg_type = 0
            if msg_type == 3:
                payload = gz.decompress(payload)
                msg_type = 2

            if msg_type == 0:
                return self._extract_chunk(payload)
            elif msg_type == 2:
                if len(payload) <= 2:
                    return None
                try:
                    trailer = json.loads(payload)
                    if "error" in trailer:
                        log.error("Cursor backend error in trailer: %s", trailer)
                        raise RuntimeError(trailer["error"])
                except (json.JSONDecodeError, TypeError):
                    pass
                return None
        except RuntimeError:
            raise
        except Exception as e:
            log.warning("_extract_content failed for msg_type=%d len=%d: %s",
                        msg_type, len(payload), e)
        return None

    @staticmethod
    def _dump_fields(data: bytes, prefix: str = "") -> str:
        """Recursively dump protobuf fields for debugging."""
        lines = []
        try:
            fields = ProtobufDecoder.decode_message(data)
            for fnum in sorted(fields.keys()):
                for wt, val in fields[fnum]:
                    if wt == 0:
                        lines.append(f"{prefix}field {fnum}: varint={val}")
                    elif wt == 2 and isinstance(val, bytes):
                        try:
                            s = val.decode("utf-8")
                            if len(s) <= 120 and all(c.isprintable() or c in "\n\r\t" for c in s):
                                lines.append(f"{prefix}field {fnum}: str({len(s)})={s!r}")
                            else:
                                lines.append(f"{prefix}field {fnum}: bytes({len(val)})")
                                sub = CursorBackend._dump_fields(val, prefix + "  ")
                                if sub:
                                    lines.append(sub)
                        except UnicodeDecodeError:
                            lines.append(f"{prefix}field {fnum}: bytes({len(val)})")
                            sub = CursorBackend._dump_fields(val, prefix + "  ")
                            if sub:
                                lines.append(sub)
                    else:
                        lines.append(f"{prefix}field {fnum}: wt={wt} val={val!r}")
        except Exception as e:
            lines.append(f"{prefix}(decode error: {e})")
        return "\n".join(lines)

    def _extract_chunk(self, data: bytes) -> Optional[Tuple[str, str]]:
        """Parse protobuf response and return a typed chunk.

        StreamUnifiedChatResponseWithTools layout (oneof):
          field 1 = ClientSideToolV2Call  (tool call)
          field 2 = StreamUnifiedChatResponse
                      field 1  = text delta (string)
                      field 22 = message id
                      field 25 = ThinkingBlock (thinking boundary marker)
                      field 27 = conversation id
                      field 30 = usage stats
          field 3 = ConversationSummary
          field 4 = UserRules
          field 5 = StreamStart

        Returns:
          ("text", content)     – a text delta
          ("separator", "")     – thinking→text phase boundary (field 25)
          None                  – metadata / stats / unrecognised frame
        """
        try:
            outer = ProtobufDecoder.decode_message(data)

            if log.isEnabledFor(logging.DEBUG):
                log.debug("Protobuf structure:\n%s", self._dump_fields(data, "  "))

            resp_data = ProtobufDecoder.get_bytes(outer, 2)
            if not resp_data:
                return None

            inner = ProtobufDecoder.decode_message(resp_data)

            # field 1 = text delta
            text = ProtobufDecoder.get_string(inner, 1)
            if text:
                return ("text", text)

            # field 25 = ThinkingBlock – marks the boundary between
            # thinking output and the actual response text.
            if 25 in inner:
                return ("separator", "")

            return None
        except Exception as e:
            log.warning("Protobuf parse error (%d bytes): %s", len(data), e)
        return None


# ---------------------------------------------------------------------------
# Anthropic SSE response formatting
# ---------------------------------------------------------------------------

def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def make_message_start(model: str, msg_id: str) -> str:
    return sse_event("message_start", {
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": model,
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
    })


def make_content_block_start(index: int = 0, block_type: str = "text") -> str:
    if block_type == "thinking":
        return sse_event("content_block_start", {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "thinking", "thinking": ""},
        })
    return sse_event("content_block_start", {
        "type": "content_block_start",
        "index": index,
        "content_block": {"type": "text", "text": ""},
    })


def make_content_block_delta(text: str, index: int = 0, block_type: str = "text") -> str:
    if block_type == "thinking":
        return sse_event("content_block_delta", {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "thinking_delta", "thinking": text},
        })
    return sse_event("content_block_delta", {
        "type": "content_block_delta",
        "index": index,
        "delta": {"type": "text_delta", "text": text},
    })


def make_content_block_stop(index: int = 0) -> str:
    return sse_event("content_block_stop", {
        "type": "content_block_stop",
        "index": index,
    })


def make_message_delta(stop_reason: str = "end_turn") -> str:
    return sse_event("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": 0},
    })


def make_message_stop() -> str:
    return sse_event("message_stop", {"type": "message_stop"})


# ---------------------------------------------------------------------------
# HTTP server handlers
# ---------------------------------------------------------------------------

async def handle_messages(request: web.Request) -> web.StreamResponse:
    """Handle POST /v1/messages (Anthropic Messages API)."""
    backend: CursorBackend = request.app["backend"]

    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    anthropic_model = body.get("model", "claude-opus-4-6")
    cursor_model = map_model(anthropic_model)
    messages = body.get("messages", [])
    stream = body.get("stream", False)
    system_prompt = body.get("system")

    # Prepend system message if present
    cursor_messages = []
    if system_prompt:
        if isinstance(system_prompt, list):
            parts = []
            for block in system_prompt:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block["text"])
                elif isinstance(block, str):
                    parts.append(block)
            system_prompt = "\n".join(parts)
        cursor_messages.append({"role": "user", "content": f"[System Instructions]\n{system_prompt}"})
        cursor_messages.append({"role": "assistant", "content": "Understood. I will follow these instructions."})

    for m in messages:
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(block["text"])
                    elif block.get("type") == "tool_result":
                        parts.append(json.dumps(block))
                elif isinstance(block, str):
                    parts.append(block)
            content = "\n".join(parts)
        cursor_messages.append({"role": m.get("role", "user"), "content": content})

    log.info("Request: model=%s->%s messages=%d stream=%s",
             anthropic_model, cursor_model, len(cursor_messages), stream)

    if not stream:
        return await _handle_non_stream(backend, cursor_messages, cursor_model, anthropic_model)

    # Streaming response
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    await resp.prepare(request)
    await resp.write(make_message_start(anthropic_model, msg_id).encode())

    block_index = 0
    current_block: Optional[str] = None  # "thinking" | "text" | None

    try:
        async for chunk_type, chunk_text in backend.stream_chat(cursor_messages, cursor_model):
            if chunk_type != current_block:
                # Close the previous block
                if current_block is not None:
                    await resp.write(make_content_block_stop(block_index).encode())
                    block_index += 1
                # Open a new block
                await resp.write(
                    make_content_block_start(block_index, block_type=chunk_type).encode()
                )
                current_block = chunk_type

            await resp.write(
                make_content_block_delta(chunk_text, block_index, block_type=chunk_type).encode()
            )
    except Exception as e:
        log.error("Stream error: %s", e, exc_info=True)
        if current_block is None:
            await resp.write(make_content_block_start(block_index, block_type="text").encode())
            current_block = "text"
        await resp.write(
            make_content_block_delta(f"\n[Error: {e}]", block_index, block_type="text").encode()
        )

    # Close the last open block (or create an empty text block if nothing was streamed)
    if current_block is not None:
        await resp.write(make_content_block_stop(block_index).encode())
    else:
        await resp.write(make_content_block_start(0, block_type="text").encode())
        await resp.write(make_content_block_stop(0).encode())

    await resp.write(make_message_delta().encode())
    await resp.write(make_message_stop().encode())
    await resp.write_eof()
    return resp


async def _handle_non_stream(backend: CursorBackend, messages: List[Dict],
                              cursor_model: str, anthropic_model: str) -> web.Response:
    """Non-streaming response."""
    thinking_parts: List[str] = []
    text_parts: List[str] = []
    try:
        async for chunk_type, chunk_text in backend.stream_chat(messages, cursor_model):
            if chunk_type == CHUNK_THINKING:
                thinking_parts.append(chunk_text)
            else:
                text_parts.append(chunk_text)
    except Exception as e:
        log.error("Non-stream error for model %s: %s", cursor_model, e, exc_info=True)
        return web.json_response({
            "type": "error",
            "error": {"type": "api_error", "message": str(e)},
        }, status=502)

    content_blocks: List[Dict] = []
    if thinking_parts:
        content_blocks.append({"type": "thinking", "thinking": "".join(thinking_parts)})
    content_blocks.append({"type": "text", "text": "".join(text_parts)})

    return web.json_response({
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "content": content_blocks,
        "model": anthropic_model,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    })


async def handle_count_tokens(request: web.Request) -> web.Response:
    """Handle POST /v1/messages/count_tokens — return a rough estimate.

    Claude CLI calls this to check context window usage.  We don't have a real
    tokenizer here, so we return a character-based approximation (÷4).
    """
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    total_chars = 0
    for m in body.get("messages", []):
        content = m.get("content", "")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    total_chars += len(block.get("text", ""))
                elif isinstance(block, str):
                    total_chars += len(block)
        elif isinstance(content, str):
            total_chars += len(content)

    system = body.get("system")
    if system:
        if isinstance(system, list):
            for block in system:
                if isinstance(block, dict) and block.get("type") == "text":
                    total_chars += len(block.get("text", ""))
                elif isinstance(block, str):
                    total_chars += len(block)
        elif isinstance(system, str):
            total_chars += len(system)

    estimated_tokens = max(1, total_chars // 4)
    return web.json_response({"input_tokens": estimated_tokens})


async def handle_models(request: web.Request) -> web.Response:
    """Handle GET /v1/models - return available models."""
    models = [
        {"id": k, "object": "model", "created": 0, "owned_by": "cursor-proxy"}
        for k in MODEL_MAP.keys()
    ]
    return web.json_response({"object": "list", "data": models})


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok"})


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app(backend: CursorBackend) -> web.Application:
    app = web.Application()
    app["backend"] = backend

    app.router.add_post("/v1/messages", handle_messages)
    app.router.add_post("/v1/messages/count_tokens", handle_count_tokens)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/health", handle_health)

    # Catch-all for unsupported routes
    async def fallback(request: web.Request):
        log.warning("Unhandled: %s %s", request.method, request.path)
        return web.json_response(
            {"error": f"Not found: {request.method} {request.path}"}, status=404
        )

    app.router.add_route("*", "/{path:.*}", fallback)
    return app


def main():
    parser = argparse.ArgumentParser(description="Anthropic API proxy for Cursor")
    parser.add_argument("--host", default="127.0.0.1", help="Listen host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8082, help="Listen port (default: 8082)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    backend = CursorBackend()
    app = create_app(backend)

    log.info("=" * 60)
    log.info("Cursor -> Anthropic API Proxy")
    log.info("=" * 60)
    log.info("Listening on http://%s:%d", args.host, args.port)
    log.info("Default Cursor model : %s", DEFAULT_CURSOR_MODEL)
    log.info("")
    log.info("Configure Claude Code:")
    log.info("  export ANTHROPIC_BASE_URL=http://%s:%d", args.host, args.port)
    log.info("  export ANTHROPIC_API_KEY=dummy")
    log.info("  claude")
    log.info("=" * 60)

    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
