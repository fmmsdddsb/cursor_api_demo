#!/usr/bin/env python3
"""
Anthropic Messages API proxy using HTTP/2 bidirectional streaming to Cursor.

Allows Claude Code (and any Anthropic-compatible client) to use Cursor's backend
with full agent tool support. Tools that Claude Code can handle natively (Read,
Write, Bash, etc.) are forwarded; tools that require IDE capabilities (ReadLints,
SearchSymbols, etc.) are executed locally by the proxy and their results are sent
back to Cursor on the same h2 bidi stream.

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
import re
import ssl
import struct
import gzip
import hashlib
import platform
import subprocess
from typing import Optional, Dict, List, Any, Tuple, Set
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from datetime import datetime

import h2.connection
import h2.config
import h2.events
from aiohttp import web
from duckduckgo_search import DDGS

from cursor_auth_reader import CursorAuthReader
from cursor_chat_proto import ProtobufEncoder, ProtobufDecoder

CHUNK_TEXT = "text"
CHUNK_THINKING = "thinking"
CHUNK_TOOL_CALL = "tool_call"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("proxy")

# ---------------------------------------------------------------------------
# Model mapping
# ---------------------------------------------------------------------------
MODEL_MAP = {
    "claude-3-5-sonnet-20241022": "claude-3.5-sonnet",
    "claude-3.5-sonnet": "claude-3.5-sonnet",
    "claude-3-5-haiku-20241022": "claude-3.5-haiku",
    "claude-3.5-haiku": "claude-3.5-haiku",
    "claude-sonnet-4-20250514": "claude-4-sonnet",
    "claude-4-sonnet": "claude-4-sonnet",
    "claude-opus-4-20250514": "claude-4-opus",
    "claude-4-opus": "claude-4-opus",
    "claude-haiku-4-5-20251001": "claude-4.5-haiku",
    "claude-4.5-haiku": "claude-4.5-haiku",
    "claude-4.5-sonnet": "claude-4.5-sonnet-thinking",
    "claude-4.5-opus": "claude-4.5-opus-high-thinking",
    "claude-sonnet-4-6-20250620": "claude-4.6-sonnet-medium-thinking",
    "claude-sonnet-4-6": "claude-4.6-sonnet-medium-thinking",
    "claude-4.6-sonnet": "claude-4.6-sonnet-medium-thinking",
    "claude-opus-4-6": "claude-4.6-opus-high-thinking",
    "claude-4.6-opus": "claude-4.6-opus-high-thinking",
}
DEFAULT_CURSOR_MODEL = "claude-4.6-opus-high-thinking"


def map_model(anthropic_model: str) -> str:
    return MODEL_MAP.get(anthropic_model, DEFAULT_CURSOR_MODEL)


# ---------------------------------------------------------------------------
# Tool classification
# ---------------------------------------------------------------------------
ANTHROPIC_TOOL_TO_CURSOR = {
    "Read": 40, "Write": 38, "Edit": 38, "StrReplace": 38,
    "Bash": 15, "Glob": 42, "Grep": 41, "WebSearch": 18, "WebFetch": 18,
    "Task": 48, "TodoWrite": 35, "TodoRead": 34, "NotebookEdit": 38,
    "ListDir": 39, "ReadLints": 30, "SemanticSearch": 9, "Delete": 11,
    "AskQuestion": 51, "SwitchMode": 52, "GenerateImage": 53,
}

DEFAULT_SUPPORTED_TOOLS = sorted({
    5, 6, 7, 8, 9, 11, 15, 16, 18, 23, 29, 30, 31, 32, 34, 35,
    38, 39, 40, 41, 42, 43, 48, 49, 50, 51, 52, 53,
})

CC_FORWARDABLE_ENUMS: Set[int] = {
    40, 38, 39, 11, 15, 41, 42, 9, 34, 35, 48, 51, 52, 53,
}

CURSOR_NAME_TO_CC: Dict[str, str] = {
    "run_terminal_cmd": "Bash",
    "web_search": "WebSearch",
    "read_file": "Read",
    "grep": "Grep",
    "search_replace": "Edit",
    "write": "Write",
    "glob_file_search": "Glob",
    "list_dir": "ListDir",
    "delete_file": "Delete",
    "codebase_search": "Grep",
    "file_search": "Glob",
    "web_fetch": "WebFetch",
}

_PARAM_SYNONYMS: Dict[str, str] = {
    "search_term": "query", "query": "search_term",
    "relative_workspace_path": "file_path", "file_path": "relative_workspace_path",
    "target_file": "file_path", "directory_path": "path", "path": "directory_path",
    "contents_after_edit": "content", "content": "contents_after_edit",
    "regex": "pattern", "pattern": "regex",
}

RESULT_FIELD_MAP: Dict[int, int] = {
    1: 2, 3: 4, 5: 6, 6: 9, 7: 10, 8: 11, 9: 18, 11: 20, 12: 21,
    15: 24, 16: 25, 18: 27, 19: 28, 23: 32, 24: 33, 25: 34, 26: 36,
    27: 37, 28: 38, 29: 39, 30: 40, 31: 41, 32: 42, 33: 43, 34: 44,
    35: 45, 38: 51, 39: 52, 40: 53, 41: 54, 42: 55, 43: 56, 44: 57,
    45: 58, 46: 59, 47: 60, 48: 61, 49: 62, 50: 63, 51: 64, 52: 65,
    53: 67, 54: 66, 55: 68,
}


def _build_cc_tool_schemas(tools: List[Dict]) -> Dict[str, set]:
    schemas: Dict[str, set] = {}
    for t in tools:
        name = t.get("name", "")
        props = (t.get("input_schema") or {}).get("properties", {})
        if name and props:
            schemas[name] = set(props.keys())
    return schemas


def _translate_cursor_tool_to_cc(
    call: Dict, cc_schemas: Optional[Dict[str, set]] = None,
) -> Dict:
    cursor_name = call.get("name", "")
    cc_name = CURSOR_NAME_TO_CC.get(cursor_name, cursor_name)
    raw_input = dict(call.get("input", {}))

    if cursor_name == "run_terminal_cmd":
        cc_input: Dict[str, Any] = {"command": raw_input.get("command", "")}
        if raw_input.get("timeout"):
            cc_input["timeout"] = raw_input["timeout"]
    elif cursor_name == "web_search":
        term = raw_input.get("search_term", raw_input.get("query", ""))
        cc_input = {"query": term, "search_term": term}
    elif cursor_name == "read_file":
        target = (raw_input.get("target_file")
                  or raw_input.get("relative_workspace_path")
                  or raw_input.get("file_path", ""))
        cc_input = {"file_path": target}
        if raw_input.get("start_line_one_indexed") is not None:
            cc_input["offset"] = raw_input["start_line_one_indexed"]
        elif raw_input.get("offset") is not None:
            cc_input["offset"] = raw_input["offset"]
        if raw_input.get("end_line_one_indexed_inclusive") is not None:
            cc_input["limit"] = raw_input["end_line_one_indexed_inclusive"]
        elif raw_input.get("limit") is not None:
            cc_input["limit"] = raw_input["limit"]
    elif cursor_name in ("grep", "codebase_search"):
        cc_input = {"pattern": raw_input.get("pattern", raw_input.get("regex", ""))}
        if raw_input.get("path"):
            cc_input["path"] = raw_input["path"]
        if raw_input.get("include"):
            cc_input["include"] = raw_input["include"]
    elif cursor_name == "search_replace":
        cc_input = {
            "file_path": raw_input.get("relative_workspace_path", raw_input.get("file_path", "")),
            "old_string": raw_input.get("old_string", ""),
            "new_string": raw_input.get("new_string", ""),
        }
    elif cursor_name == "write":
        cc_input = {
            "file_path": raw_input.get("relative_workspace_path", raw_input.get("file_path", "")),
            "content": raw_input.get("content", raw_input.get("contents_after_edit", "")),
        }
    elif cursor_name in ("glob_file_search", "file_search"):
        cc_input = {"pattern": raw_input.get("pattern", raw_input.get("query", ""))}
    elif cursor_name == "list_dir":
        cc_input = {"path": raw_input.get("directory_path", raw_input.get("path", "."))}
    elif cursor_name == "web_fetch":
        cc_input = {"url": raw_input.get("url", "")}
    elif cursor_name == "delete_file":
        cc_input = {
            "file_path": raw_input.get("relative_workspace_path", raw_input.get("file_path", "")),
        }
    else:
        cc_input = raw_input

    if cc_schemas and cc_name in cc_schemas:
        accepted = cc_schemas[cc_name]
        validated: Dict[str, Any] = {}
        for k, v in cc_input.items():
            if k in accepted:
                validated[k] = v
            elif _PARAM_SYNONYMS.get(k) in accepted:
                validated[_PARAM_SYNONYMS[k]] = v
        for expected in accepted:
            if expected not in validated:
                for rk, rv in raw_input.items():
                    if _PARAM_SYNONYMS.get(rk) == expected:
                        validated[expected] = rv
                        break
        cc_input = validated

    return {"id": call["id"], "name": cc_name, "input": cc_input}


def map_anthropic_tools(tools: List[Dict]) -> List[int]:
    enums = set()
    for tool in tools:
        name = tool.get("name", "")
        if name in ANTHROPIC_TOOL_TO_CURSOR:
            enums.add(ANTHROPIC_TOOL_TO_CURSOR[name])
    return sorted(enums) if enums else DEFAULT_SUPPORTED_TOOLS


def build_tool_instruction(tools: List[Dict], tool_choice: Any = None) -> str:
    if not tools:
        return ""
    parts = ["\n\n[Available Tools]"]
    for t in tools:
        name = t.get("name", "")
        desc = t.get("description", "")
        schema = t.get("input_schema")
        line = f"- {name}"
        if desc:
            line += f": {desc}"
        parts.append(line)
        if schema and schema.get("properties"):
            props = schema["properties"]
            required = set(schema.get("required", []))
            param_parts = []
            for pname, pdef in props.items():
                req_marker = "" if pname in required else "?"
                ptype = pdef.get("type", "any")
                param_parts.append(f"{pname}{req_marker}: {ptype}")
            parts.append(f"  params: ({', '.join(param_parts)})")
    choice_text = ""
    if isinstance(tool_choice, dict):
        tc_type = tool_choice.get("type", "auto")
        if tc_type == "tool":
            choice_text = f"\nYou MUST use the tool: {tool_choice.get('name', '')}"
        elif tc_type == "any":
            choice_text = "\nYou MUST use at least one tool."
    elif tool_choice == "none":
        choice_text = "\nDo NOT use any tools. Respond with text only."
    if choice_text:
        parts.append(choice_text)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Async HTTP/2 bidirectional connection to Cursor
# ---------------------------------------------------------------------------

class AsyncH2CursorConnection:
    """Async HTTP/2 bidirectional streaming connection to Cursor's API."""

    BASE_HOST = "api2.cursor.sh"
    BASE_PORT = 443
    ENDPOINT = "/aiserver.v1.ChatService/StreamUnifiedChatWithTools"

    def __init__(self, auth_token: str, machine_id: Optional[str] = None):
        self.auth_token = auth_token
        if "::" in self.auth_token:
            self.auth_token = self.auth_token.split("::")[1]
        self.machine_id = machine_id
        self.session_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, self.auth_token))
        self.client_key = hashlib.sha256(self.auth_token.encode()).hexdigest()

        self.h2_conn: Optional[h2.connection.H2Connection] = None
        self.reader: Optional[asyncio.StreamReader] = None
        self.writer: Optional[asyncio.StreamWriter] = None
        self.stream_id: Optional[int] = None
        self._buf = bytearray()
        self._stream_ended = False
        self._lock = asyncio.Lock()

    def _checksum(self) -> str:
        mid = self.machine_id or hashlib.sha256(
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
        return f"{enc}{mid}"

    def _h2_headers(self) -> List[Tuple[str, str]]:
        return [
            (":method", "POST"),
            (":path", self.ENDPOINT),
            (":authority", self.BASE_HOST),
            (":scheme", "https"),
            ("authorization", f"Bearer {self.auth_token}"),
            ("connect-accept-encoding", "gzip"),
            ("connect-content-encoding", "gzip"),
            ("connect-protocol-version", "1"),
            ("content-type", "application/connect+proto"),
            ("user-agent", "connect-es/1.6.1"),
            ("x-amzn-trace-id", f"Root={uuid.uuid4()}"),
            ("x-client-key", self.client_key),
            ("x-cursor-checksum", self._checksum()),
            ("x-cursor-client-version", "2.6.22"),
            ("x-cursor-client-type", "ide"),
            ("x-cursor-client-os", sys.platform),
            ("x-cursor-client-arch", platform.machine()),
            ("x-cursor-client-device-type", "desktop"),
            ("x-cursor-timezone", "Asia/Shanghai"),
            ("x-ghost-mode", "true"),
            ("x-request-id", str(uuid.uuid4())),
            ("x-session-id", self.session_id),
        ]

    # -- connection lifecycle --

    async def connect(self):
        ctx = ssl.create_default_context()
        ctx.set_alpn_protocols(["h2"])
        self.reader, self.writer = await asyncio.open_connection(
            self.BASE_HOST, self.BASE_PORT, ssl=ctx,
        )
        negotiated = self.writer.get_extra_info("ssl_object").selected_alpn_protocol()
        if negotiated != "h2":
            raise RuntimeError(f"ALPN negotiation failed: {negotiated}")
        config = h2.config.H2Configuration(client_side=True)
        self.h2_conn = h2.connection.H2Connection(config=config)
        self.h2_conn.initiate_connection()
        await self._flush()
        log.info("h2 connection established to %s", self.BASE_HOST)

    async def open_stream(self) -> int:
        self.stream_id = self.h2_conn.get_next_available_stream_id()
        self.h2_conn.send_headers(self.stream_id, self._h2_headers())
        await self._flush()
        self._buf.clear()
        self._stream_ended = False
        return self.stream_id

    async def close(self):
        if self.h2_conn and self.writer:
            try:
                if self.stream_id is not None:
                    self.h2_conn.reset_stream(self.stream_id)
                self.h2_conn.close_connection()
                await self._flush()
            except Exception:
                pass
        if self.writer:
            try:
                self.writer.close()
                await self.writer.wait_closed()
            except Exception:
                pass
        self.h2_conn = None
        self.writer = None
        self.reader = None
        self.stream_id = None

    # -- data transfer --

    async def send_data(self, data: bytes, end_stream: bool = False):
        async with self._lock:
            remaining = data
            while remaining:
                window = self.h2_conn.local_flow_control_window(self.stream_id)
                max_frame = self.h2_conn.max_outbound_frame_size
                chunk_size = min(len(remaining), window, max_frame)
                if chunk_size == 0:
                    await self._pump(timeout=1.0)
                    continue
                is_last = end_stream and chunk_size >= len(remaining)
                self.h2_conn.send_data(
                    self.stream_id, remaining[:chunk_size], end_stream=is_last,
                )
                await self._flush()
                remaining = remaining[chunk_size:]

    async def send_framed(self, payload: bytes, compress: bool = False):
        if compress:
            payload = gzip.compress(payload)
        magic = 0x01 if compress else 0x00
        frame = bytes([magic]) + struct.pack(">I", len(payload)) + payload
        await self.send_data(frame)

    async def receive_frame(self, timeout: float = 30.0) -> Tuple[Optional[int], Optional[bytes]]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self._buf) >= 5:
                msg_type = self._buf[0]
                msg_len = struct.unpack(">I", bytes(self._buf[1:5]))[0]
                if len(self._buf) >= 5 + msg_len:
                    payload = bytes(self._buf[5:5 + msg_len])
                    self._buf = self._buf[5 + msg_len:]
                    return msg_type, payload
            if self._stream_ended:
                return None, None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                await self._pump(timeout=min(remaining, 0.5))
            except asyncio.TimeoutError:
                continue
        return None, None

    # -- internals --

    async def _flush(self):
        data = self.h2_conn.data_to_send()
        if data and self.writer:
            self.writer.write(data)
            await self.writer.drain()

    async def _pump(self, timeout: float = 1.0):
        data = await asyncio.wait_for(self.reader.read(65535), timeout=timeout)
        if not data:
            self._stream_ended = True
            return
        events = self.h2_conn.receive_data(data)
        for ev in events:
            if isinstance(ev, h2.events.DataReceived):
                self._buf.extend(ev.data)
                self.h2_conn.acknowledge_received_data(len(ev.data), ev.stream_id)
            elif isinstance(ev, h2.events.StreamEnded):
                self._stream_ended = True
            elif isinstance(ev, h2.events.ResponseReceived):
                status = dict(ev.headers).get(b":status", b"0")
                log.info("h2 response status: %s", status)
            elif isinstance(ev, h2.events.StreamReset):
                log.warning("h2 stream reset: error_code=%s", ev.error_code)
                self._stream_ended = True
        await self._flush()


# ---------------------------------------------------------------------------
# Request / response protobuf encoding (reused from original CursorBackend)
# ---------------------------------------------------------------------------

def encode_message(content: str, role: int, msg_id: str,
                   chat_mode_enum: Optional[int] = None) -> bytes:
    msg = b""
    msg += ProtobufEncoder.encode_field(1, 2, content)
    msg += ProtobufEncoder.encode_field(2, 0, role)
    msg += ProtobufEncoder.encode_field(13, 2, msg_id)
    if chat_mode_enum is not None:
        msg += ProtobufEncoder.encode_field(47, 0, chat_mode_enum)
    return msg


def encode_request(messages: List[Dict], model_name: str,
                   instruction: str = "",
                   supported_tools: Optional[List[int]] = None) -> bytes:
    msg = b""
    msg_ids = []
    for m in messages:
        role_str = m.get("role", "user")
        role_int = 2 if role_str == "assistant" else 1
        mid = str(uuid.uuid4())
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block["text"])
                elif isinstance(block, str):
                    parts.append(block)
            content = "\n".join(parts)
        mb = encode_message(content, role_int, mid, 2 if role_int == 1 else None)
        msg += ProtobufEncoder.encode_field(1, 2, mb)
        msg_ids.append({"messageId": mid, "role": role_int})

    msg += ProtobufEncoder.encode_field(2, 0, 1)
    inst = ProtobufEncoder.encode_field(1, 2, instruction)
    msg += ProtobufEncoder.encode_field(3, 2, inst)
    msg += ProtobufEncoder.encode_field(4, 0, 1)

    model_msg = ProtobufEncoder.encode_field(1, 2, model_name)
    model_msg += ProtobufEncoder.encode_field(4, 2, b"")
    msg += ProtobufEncoder.encode_field(5, 2, model_msg)

    msg += ProtobufEncoder.encode_field(8, 2, "")
    msg += ProtobufEncoder.encode_field(13, 0, 1)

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

    meta = b""
    meta += ProtobufEncoder.encode_field(1, 2, sys.platform)
    meta += ProtobufEncoder.encode_field(2, 2, platform.machine())
    meta += ProtobufEncoder.encode_field(3, 2, "6.13.0")
    meta += ProtobufEncoder.encode_field(4, 2, sys.executable or "/usr/bin/python3")
    meta += ProtobufEncoder.encode_field(5, 2, datetime.now().isoformat())
    msg += ProtobufEncoder.encode_field(26, 2, meta)

    msg += ProtobufEncoder.encode_field(27, 0, 1)
    if supported_tools:
        for tool_enum in supported_tools:
            msg += ProtobufEncoder.encode_field(29, 0, tool_enum)

    for mid in msg_ids:
        mi = ProtobufEncoder.encode_field(1, 2, mid["messageId"])
        mi += ProtobufEncoder.encode_field(3, 0, mid["role"])
        msg += ProtobufEncoder.encode_field(30, 2, mi)

    msg += ProtobufEncoder.encode_field(35, 0, 0)
    msg += ProtobufEncoder.encode_field(38, 0, 0)
    msg += ProtobufEncoder.encode_field(46, 0, 2)
    msg += ProtobufEncoder.encode_field(47, 2, "")
    msg += ProtobufEncoder.encode_field(48, 0, 0)
    msg += ProtobufEncoder.encode_field(49, 0, 0)
    msg += ProtobufEncoder.encode_field(51, 0, 0)
    msg += ProtobufEncoder.encode_field(53, 0, 1)
    msg += ProtobufEncoder.encode_field(54, 2, "agent")
    return msg


def build_request_body(messages: List[Dict], model: str,
                       instruction: str = "",
                       supported_tools: Optional[List[int]] = None) -> bytes:
    req = ProtobufEncoder.encode_field(
        1, 2, encode_request(messages, model, instruction, supported_tools)
    )
    compressed = len(messages) >= 3
    if compressed:
        req = gzip.compress(req)
    magic = 0x01 if compressed else 0x00
    return bytes([magic]) + struct.pack(">I", len(req)) + req


# ---------------------------------------------------------------------------
# Response protobuf parsing
# ---------------------------------------------------------------------------

def decode_tool_call(data: bytes) -> Optional[Dict]:
    try:
        fields = ProtobufDecoder.decode_message(data)
        tool_call_id = ProtobufDecoder.get_string(fields, 3)
        if not tool_call_id:
            return None
        tool_enum = ProtobufDecoder.get_int(fields, 1) or 0
        name = ProtobufDecoder.get_string(fields, 9) or "unknown"
        raw_args = ProtobufDecoder.get_string(fields, 10) or ""
        params: Dict[str, Any] = {}
        if raw_args:
            try:
                params = json.loads(raw_args)
            except (json.JSONDecodeError, TypeError):
                pass
        if not params:
            params = _extract_typed_params(fields, name)
        return {"id": tool_call_id, "name": name, "input": params,
                "cursor_tool_enum": tool_enum}
    except Exception:
        return None


def _extract_typed_params(fields: Dict, name: str) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    try:
        for fnum, param_extract in _TYPED_PARAM_EXTRACTORS:
            sub = ProtobufDecoder.get_bytes(fields, fnum)
            if sub:
                return param_extract(sub)
    except Exception:
        pass
    return params


def _extract_terminal_params(sub: bytes) -> Dict[str, Any]:
    sf = ProtobufDecoder.decode_message(sub)
    p: Dict[str, Any] = {}
    cmd = ProtobufDecoder.get_string(sf, 1)
    if cmd:
        p["command"] = cmd
    cwd = ProtobufDecoder.get_string(sf, 2)
    if cwd:
        p["cwd"] = cwd
    return p


def _extract_web_search_params(sub: bytes) -> Dict[str, Any]:
    sf = ProtobufDecoder.decode_message(sub)
    term = ProtobufDecoder.get_string(sf, 1)
    return {"search_term": term} if term else {}


def _extract_file_path_params(sub: bytes) -> Dict[str, Any]:
    sf = ProtobufDecoder.decode_message(sub)
    path = ProtobufDecoder.get_string(sf, 1)
    return {"relative_workspace_path": path} if path else {}


def _extract_dir_params(sub: bytes) -> Dict[str, Any]:
    sf = ProtobufDecoder.decode_message(sub)
    d = ProtobufDecoder.get_string(sf, 1)
    return {"directory_path": d} if d else {}


def _extract_edit_params(sub: bytes) -> Dict[str, Any]:
    sf = ProtobufDecoder.decode_message(sub)
    p: Dict[str, Any] = {}
    path = ProtobufDecoder.get_string(sf, 1)
    if path:
        p["relative_workspace_path"] = path
    contents = ProtobufDecoder.get_string(sf, 2) or ProtobufDecoder.get_string(sf, 3)
    if contents:
        p["contents_after_edit"] = contents
    return p


def _extract_pattern_params(sub: bytes) -> Dict[str, Any]:
    sf = ProtobufDecoder.decode_message(sub)
    q = ProtobufDecoder.get_string(sf, 1)
    return {"pattern": q} if q else {}


_TYPED_PARAM_EXTRACTORS: List[Tuple[int, Any]] = [
    (23, _extract_terminal_params),
    (26, _extract_web_search_params),
    (53, _extract_file_path_params),
    (8, _extract_file_path_params),
    (52, _extract_dir_params),
    (12, _extract_dir_params),
    (50, _extract_edit_params),
    (13, _extract_edit_params),
    (19, _extract_file_path_params),
    (55, _extract_pattern_params),
    (54, _extract_pattern_params),
]


def extract_chunk(msg_type: int, payload: bytes) -> Optional[Tuple[str, str]]:
    try:
        if msg_type == 1:
            payload = gzip.decompress(payload)
            msg_type = 0
        if msg_type == 3:
            payload = gzip.decompress(payload)
            msg_type = 2
        if msg_type == 0:
            return _parse_response_chunk(payload)
        if msg_type == 2:
            if len(payload) <= 2:
                return None
            try:
                trailer = json.loads(payload)
                if "error" in trailer:
                    err = trailer["error"]
                    details = err.get("details", [])
                    is_tool_abort = any(
                        d.get("debug", {}).get("error") == "ERROR_USER_ABORTED_REQUEST"
                        and "Tool call ended" in d.get("debug", {}).get("details", {}).get("detail", "")
                        for d in details if isinstance(d, dict)
                    )
                    if is_tool_abort:
                        return None
                    log.error("Cursor backend error: %s", trailer)
                    raise RuntimeError(err)
            except (json.JSONDecodeError, TypeError):
                pass
            return None
    except RuntimeError:
        raise
    except Exception as e:
        log.warning("extract_chunk failed: type=%d len=%d err=%s", msg_type, len(payload), e)
    return None


def _parse_response_chunk(data: bytes) -> Optional[Tuple[str, str]]:
    outer = ProtobufDecoder.decode_message(data)

    tool_data = ProtobufDecoder.get_bytes(outer, 1)
    if tool_data:
        tc = decode_tool_call(tool_data)
        if tc:
            return ("tool_call", json.dumps(tc, ensure_ascii=False))

    resp_data = ProtobufDecoder.get_bytes(outer, 2)
    if not resp_data:
        return None

    inner = ProtobufDecoder.decode_message(resp_data)
    text = ProtobufDecoder.get_string(inner, 1)
    if text:
        return ("text", text)
    if 25 in inner:
        return ("separator", "")
    return None


# ---------------------------------------------------------------------------
# Tool result encoding: CC result → Cursor ClientSideToolV2Result protobuf
# ---------------------------------------------------------------------------

def encode_tool_result_proto(tool_enum: int, tool_call_id: str,
                             content: str, is_error: bool = False) -> bytes:
    """Encode a ClientSideToolV2Result protobuf message."""
    msg = b""
    msg += ProtobufEncoder.encode_field(1, 0, tool_enum)
    msg += ProtobufEncoder.encode_field(35, 2, tool_call_id)

    if is_error:
        err = ProtobufEncoder.encode_field(1, 2, content)
        err += ProtobufEncoder.encode_field(2, 2, content)
        msg += ProtobufEncoder.encode_field(8, 2, err)
    else:
        result_field = RESULT_FIELD_MAP.get(tool_enum, 2)
        result_bytes = _encode_result_for_tool(tool_enum, content)
        msg += ProtobufEncoder.encode_field(result_field, 2, result_bytes)

    return msg


def _encode_result_for_tool(tool_enum: int, content: str) -> bytes:
    """Encode tool-specific result protobuf inner message."""
    if tool_enum == 40:  # READ_FILE_V2
        return ProtobufEncoder.encode_field(1, 2, content)
    elif tool_enum == 15:  # RUN_TERMINAL_COMMAND_V2
        msg = ProtobufEncoder.encode_field(1, 2, content)
        msg += ProtobufEncoder.encode_field(2, 0, 0)
        return msg
    elif tool_enum in (38, 7):  # EDIT_FILE_V2 / EDIT_FILE
        return ProtobufEncoder.encode_field(2, 0, 1)
    elif tool_enum in (39, 6):  # LIST_DIR_V2 / LIST_DIR
        return ProtobufEncoder.encode_field(1, 2, content)
    elif tool_enum in (41, 3):  # RIPGREP_RAW_SEARCH / RIPGREP_SEARCH
        return ProtobufEncoder.encode_field(1, 2, content)
    elif tool_enum == 42:  # GLOB_FILE_SEARCH
        return ProtobufEncoder.encode_field(1, 2, content)
    elif tool_enum == 11:  # DELETE_FILE
        return ProtobufEncoder.encode_field(2, 0, 1)
    elif tool_enum == 9:  # SEMANTIC_SEARCH_FULL
        return ProtobufEncoder.encode_field(1, 2, content)
    elif tool_enum in (34, 35):  # TODO_READ / TODO_WRITE
        return ProtobufEncoder.encode_field(1, 2, content)
    elif tool_enum == 48:  # TASK_V2
        return ProtobufEncoder.encode_field(1, 2, content)
    elif tool_enum == 18:  # WEB_SEARCH
        inner = ProtobufEncoder.encode_field(1, 2, content)
        return ProtobufEncoder.encode_field(1, 2, inner)
    else:
        return ProtobufEncoder.encode_field(1, 2, content)


def encode_tool_result_frame(tool_enum: int, tool_call_id: str,
                             content: str, is_error: bool = False) -> bytes:
    """Wrap a tool result in a StreamUnifiedChatRequestWithTools field-2 frame."""
    result_msg = encode_tool_result_proto(tool_enum, tool_call_id, content, is_error)
    wrapper = ProtobufEncoder.encode_field(2, 2, result_msg)
    magic = 0x00
    return bytes([magic]) + struct.pack(">I", len(wrapper)) + wrapper


# ---------------------------------------------------------------------------
# Proxy-side tool helpers
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r'https?://[^\s<>"\']+')


def _extract_url(text: str) -> Optional[str]:
    m = _URL_RE.search(text)
    return m.group(0) if m else None


def _extract_urls_from_messages(messages: List[Dict]) -> List[str]:
    """Extract all http(s) URLs from conversation messages."""
    urls = []
    seen = set()
    for m in messages:
        content = m.get("content", "")
        texts = []
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    texts.append(block.get("text", ""))
                elif isinstance(block, str):
                    texts.append(block)
        for t in texts:
            for url in _URL_RE.findall(t):
                if url not in seen:
                    seen.add(url)
                    urls.append(url)
    return urls


def _iter_ddgs(query: str, max_results: int = 5, proxy: str = "") -> list:
    """Run DDGS search, compatible with both old `duckduckgo_search` and new `ddgs`."""
    log.debug("_iter_ddgs: query=%r max_results=%d proxy=%r", query, max_results, proxy)
    for kw_name in ("proxy", "proxies"):
        try:
            kwargs = {kw_name: proxy} if proxy else {}
            log.debug("_iter_ddgs: trying DDGS(%s=%r)", kw_name, proxy)
            with DDGS(**kwargs) as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
            log.debug("_iter_ddgs: got %d results with %s", len(results), kw_name)
            return results
        except TypeError as e:
            log.debug("_iter_ddgs: DDGS(%s=...) TypeError: %s, trying next", kw_name, e)
            continue
    log.debug("_iter_ddgs: falling back to DDGS() without proxy")
    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


# ---------------------------------------------------------------------------
# Proxy-side tool executor
# ---------------------------------------------------------------------------

class ProxyToolExecutor:
    """Executes tools that Claude Code cannot handle natively."""

    def __init__(self, workspace_root: str = ".", proxy: str = ""):
        self.workspace_root = Path(workspace_root).resolve()
        self.proxy = proxy
        self.context_urls: List[str] = []

    def can_handle(self, tool_enum: int) -> bool:
        return tool_enum not in CC_FORWARDABLE_ENUMS

    def execute(self, tool_call: Dict) -> Tuple[str, bool]:
        """Execute a tool, return (result_content, is_error)."""
        tool_enum = tool_call.get("cursor_tool_enum", 0)
        params = tool_call.get("input", {})
        name = tool_call.get("name", "")
        log.info("ProxyToolExecutor.execute: enum=%d name=%r params_keys=%r",
                 tool_enum, name, list(params.keys()))

        try:
            if name == "web_fetch":
                return self._web_fetch(params)
            handler = self._HANDLERS.get(tool_enum)
            if handler:
                result, is_err = handler(self, params)
                log.info("ProxyToolExecutor.execute: handler returned %d bytes, is_err=%s",
                         len(result), is_err)
                return result, is_err
            return self._stub_result(name, params), False
        except Exception as e:
            log.error("ProxyToolExecutor.execute: exception in %s: %s", name, e, exc_info=True)
            return f"Error executing {name}: {e}", True

    def _read_lints(self, params: Dict) -> Tuple[str, bool]:
        paths = params.get("paths", [])
        if isinstance(paths, str):
            paths = [paths]
        results = []
        for p in paths[:10]:
            full = self.workspace_root / p
            if not full.exists():
                continue
            for cmd in (["ruff", "check", "--output-format=text", str(full)],
                        ["pylint", "--output-format=text", str(full)]):
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                                       cwd=str(self.workspace_root))
                    if r.stdout.strip():
                        results.append(f"# {p}\n{r.stdout.strip()}")
                    break
                except FileNotFoundError:
                    continue
                except subprocess.TimeoutExpired:
                    results.append(f"# {p}\nLinter timed out")
                    break
        return "\n\n".join(results) if results else "No lint errors found.", False

    def _fix_lints(self, params: Dict) -> Tuple[str, bool]:
        paths = params.get("paths", [])
        if isinstance(paths, str):
            paths = [paths]
        fixed = []
        for p in paths[:10]:
            full = self.workspace_root / p
            if not full.exists():
                continue
            try:
                subprocess.run(["ruff", "check", "--fix", str(full)],
                               capture_output=True, timeout=30,
                               cwd=str(self.workspace_root))
                fixed.append(p)
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
        return f"Fixed lints in: {', '.join(fixed)}" if fixed else "No fixes applied.", False

    def _search_symbols(self, params: Dict) -> Tuple[str, bool]:
        query = params.get("query", "")
        if not query:
            return "No query provided.", True
        pattern = rf"(def |class |function |const |let |var |interface |type ){re.escape(query)}"
        try:
            r = subprocess.run(
                ["rg", "-n", "-m", "30", pattern, str(self.workspace_root)],
                capture_output=True, text=True, timeout=30,
            )
            return r.stdout.strip() or "No symbols found.", False
        except FileNotFoundError:
            return "ripgrep not available.", True
        except subprocess.TimeoutExpired:
            return "Search timed out.", True

    def _go_to_definition(self, params: Dict) -> Tuple[str, bool]:
        symbol = params.get("symbolName", params.get("query", ""))
        if not symbol:
            return "No symbol provided.", True
        try:
            r = subprocess.run(
                ["rg", "-n", "-m", "10", rf"\b(def|class|function|interface|type)\s+{re.escape(symbol)}\b",
                 str(self.workspace_root)],
                capture_output=True, text=True, timeout=30,
            )
            return r.stdout.strip() or f"Definition for '{symbol}' not found.", False
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return f"Could not locate definition for '{symbol}'.", False

    def _fetch_rules(self, params: Dict) -> Tuple[str, bool]:
        rules = []
        for name in (".cursorrules", ".cursor/rules", "cursor.rules"):
            path = self.workspace_root / name
            if path.is_file():
                try:
                    rules.append(path.read_text(encoding="utf-8", errors="replace")[:4000])
                except Exception:
                    pass
            elif path.is_dir():
                for f in sorted(path.iterdir())[:20]:
                    if f.is_file():
                        try:
                            rules.append(f.read_text(encoding="utf-8", errors="replace")[:2000])
                        except Exception:
                            pass
        return "\n---\n".join(rules) if rules else "No cursor rules found.", False

    def _fetch_pull_request(self, params: Dict) -> Tuple[str, bool]:
        pr_url = params.get("pr_url", params.get("url", ""))
        try:
            if pr_url:
                r = subprocess.run(["gh", "pr", "view", pr_url, "--json",
                                    "title,body,state,author,files"],
                                   capture_output=True, text=True, timeout=30,
                                   cwd=str(self.workspace_root))
            else:
                r = subprocess.run(["gh", "pr", "view", "--json",
                                    "title,body,state,author,files"],
                                   capture_output=True, text=True, timeout=30,
                                   cwd=str(self.workspace_root))
            return r.stdout.strip() or "No PR information found.", False
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return "gh CLI not available or timed out.", True

    def _web_search(self, params: Dict) -> Tuple[str, bool]:
        query = params.get("search_term", params.get("query", ""))
        log.info("_web_search: query=%r, context_urls=%r", query, self.context_urls)
        if not query:
            return "No search query.", True

        url_in_query = _extract_url(query)
        log.info("_web_search: url_in_query=%r", url_in_query)

        try:
            results = list(_iter_ddgs(query, max_results=5, proxy=self.proxy))
        except Exception as e:
            results = []
            log.warning("DDG search failed for %r: %s", query, e)

        log.info("_web_search: ddgs returned %d results", len(results))

        if results:
            parts = [f'Search results for: "{query}"']
            for i, r in enumerate(results, 1):
                parts.append(f"[{i}] {r.get('title', '')}\n{r.get('href', '')}\n{r.get('body', '')}")
            return "\n\n".join(parts), False

        fallback_urls = []
        if url_in_query:
            fallback_urls.append(url_in_query)
        for u in self.context_urls:
            if u not in fallback_urls:
                fallback_urls.append(u)

        log.info("_web_search: no results, fallback_urls=%r", fallback_urls)

        for url in fallback_urls[:3]:
            log.info("web_search fallback: fetching URL: %s", url)
            content, is_err = self._web_fetch({"url": url})
            log.info("web_search fallback: is_err=%s content_len=%d", is_err, len(content))
            if not is_err and content.strip():
                return f'Fetched content from {url}:\n\n{content}', False

        return f'No results for "{query}".', False

    @staticmethod
    def _normalize_fetch_url(url: str) -> str:
        """Convert GitHub blob URLs to raw URLs for direct content access."""
        import re as _re
        m = _re.match(
            r'https://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.*)', url,
        )
        if m:
            owner, repo, branch, path = m.groups()
            return f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}"
        return url

    def _web_fetch(self, params: Dict) -> Tuple[str, bool]:
        url = params.get("url", "")
        if not url:
            return "No URL provided.", True
        url = self._normalize_fetch_url(url)
        log.info("_web_fetch: url=%r proxy=%r", url, self.proxy)
        try:
            import urllib.request
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0 (compatible; ClaudeProxy/1.0)",
            })
            if self.proxy:
                handler = urllib.request.ProxyHandler({
                    "http": self.proxy, "https": self.proxy,
                })
                opener = urllib.request.build_opener(handler)
            else:
                opener = urllib.request.build_opener()
            with opener.open(req, timeout=30) as resp:
                content = resp.read().decode("utf-8", errors="replace")
            log.info("_web_fetch: success, content_len=%d", len(content))
            return content[:80000], False
        except Exception as e:
            log.warning("_web_fetch: failed for %s: %s", url, e)
            return f"Fetch failed: {e}", True

    def _read_project(self, params: Dict) -> Tuple[str, bool]:
        info = {}
        for name in ("package.json", "pyproject.toml", "Cargo.toml", "go.mod"):
            path = self.workspace_root / name
            if path.exists():
                try:
                    info[name] = path.read_text(encoding="utf-8", errors="replace")[:2000]
                except Exception:
                    pass
        return json.dumps(info, indent=2) if info else "No project files found.", False

    def _create_plan(self, params: Dict) -> Tuple[str, bool]:
        return json.dumps({"status": "plan_created", "params": params}), False

    def _create_diagram(self, params: Dict) -> Tuple[str, bool]:
        return json.dumps({"status": "diagram_created", "params": params}), False

    def _stub_result(self, name: str, params: Dict) -> str:
        return json.dumps({"status": "ok", "tool": name,
                           "message": "Tool executed (stub)."})

    _HANDLERS: Dict[int, Any] = {
        30: _read_lints,
        29: _fix_lints,
        23: _search_symbols,
        31: _go_to_definition,
        16: _fetch_rules,
        26: _fetch_pull_request,
        18: _web_search,
        46: _read_project,
        43: _create_plan,
        28: _create_diagram,
    }


# ---------------------------------------------------------------------------
# Bidi session — persistent h2 stream across CC request cycles
# ---------------------------------------------------------------------------

@dataclass
class BidiSession:
    conn: AsyncH2CursorConnection
    proxy_executor: ProxyToolExecutor
    cc_tool_schemas: Dict[str, set] = dataclass_field(default_factory=dict)
    tool_call_map: Dict[str, Dict] = dataclass_field(default_factory=dict)
    created_at: float = dataclass_field(default_factory=time.time)
    _closed: bool = False

    async def send_initial_request(self, messages: List[Dict], model: str,
                                   instruction: str,
                                   supported_tools: Optional[List[int]]):
        await self.conn.connect()
        await self.conn.open_stream()
        body = build_request_body(messages, model, instruction, supported_tools)
        await self.conn.send_data(body)
        log.info("Sent initial request (%d bytes) on stream %d", len(body), self.conn.stream_id)

    async def send_cc_tool_results(self, results: List[Dict]):
        sent = 0
        for r in results:
            tid = r.get("tool_use_id", "")
            mapping = self.tool_call_map.get(tid)
            if not mapping:
                log.debug("No mapping for tool_result id=%s (CC-native or stale), skipping", tid)
                continue
            content = r.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    b["text"] if isinstance(b, dict) and b.get("type") == "text"
                    else str(b) for b in content
                )
            is_error = bool(r.get("is_error"))
            frame = encode_tool_result_frame(
                mapping["cursor_tool_enum"], mapping["cursor_tool_call_id"],
                content, is_error,
            )
            await self.conn.send_data(frame)
            self.tool_call_map.pop(tid, None)
            sent += 1
            log.info("Sent CC tool result: cc_id=%s cursor_id=%s enum=%d",
                     tid, mapping["cursor_tool_call_id"], mapping["cursor_tool_enum"])
        if sent < len(results):
            log.info("Tool results: %d/%d sent (%d skipped — CC-native or from prior session)",
                     sent, len(results), len(results) - sent)

    async def run_bidi_loop(self, resp: web.StreamResponse,
                            anthropic_model: str,
                            is_thinking_model: bool):
        """Receive from Cursor, handle proxy tools, yield CC tools to SSE.

        Returns (stop_reason, received_content) where stop_reason is
        'tool_use' | 'end_turn' and received_content indicates whether any
        meaningful text, thinking, or tool-call data was received.
        """
        phase = CHUNK_THINKING if is_thinking_model else CHUNK_TEXT
        block_index = 0
        current_block: Optional[str] = None
        cc_tool_calls: List[Dict] = []
        has_tool_calls = False
        received_content = False

        TOOL_IDLE_TIMEOUT = 5.0

        async def open_block(btype: str):
            nonlocal block_index, current_block
            if current_block is not None:
                await resp.write(make_content_block_stop(block_index).encode())
                block_index += 1
            await resp.write(make_content_block_start(block_index, block_type=btype).encode())
            current_block = btype

        async def emit_tool_use(call: Dict):
            nonlocal block_index, current_block
            if current_block is not None:
                await resp.write(make_content_block_stop(block_index).encode())
                block_index += 1
                current_block = None
            await resp.write(make_tool_use_block_start(block_index, call["id"], call["name"]).encode())
            await resp.write(make_tool_use_block_delta(
                block_index, json.dumps(call["input"], ensure_ascii=False)
            ).encode())
            await resp.write(make_content_block_stop(block_index).encode())
            block_index += 1

        while True:
            timeout = TOOL_IDLE_TIMEOUT if has_tool_calls else 180.0
            msg_type, payload = await self.conn.receive_frame(timeout=timeout)

            if msg_type is None:
                if has_tool_calls and cc_tool_calls:
                    break
                if has_tool_calls:
                    break
                break

            if payload is not None and len(payload) == 0:
                continue

            try:
                result = extract_chunk(msg_type, payload)
            except RuntimeError as e:
                log.error("Cursor error: %s", e)
                err_dict = e.args[0] if e.args and isinstance(e.args[0], dict) else {}
                details = err_dict.get("details", [{}])
                debug = details[0].get("debug", {}) if details else {}
                detail_info = debug.get("details", {})
                err_title = detail_info.get("title", "Cursor API Error")
                err_detail = detail_info.get("detail", str(e))
                err_msg = f"[{err_title}] {err_detail}"
                if current_block is None:
                    await open_block("text")
                await resp.write(
                    make_content_block_delta(err_msg, block_index, block_type="text").encode()
                )
                break

            if result is None:
                continue

            rtype, rcontent = result

            if rtype == "separator":
                if phase == CHUNK_THINKING:
                    phase = CHUNK_TEXT
                continue

            if rtype == "tool_call":
                has_tool_calls = True
                received_content = True
                tc = json.loads(rcontent)
                tool_enum = tc.get("cursor_tool_enum", 0)
                log.info("Tool call: enum=%d name=%s id=%s", tool_enum, tc.get("name"), tc.get("id"))

                if self.proxy_executor.can_handle(tool_enum):
                    content, is_error = await asyncio.get_event_loop().run_in_executor(
                        None, self.proxy_executor.execute, tc,
                    )
                    frame = encode_tool_result_frame(tool_enum, tc["id"], content, is_error)
                    await self.conn.send_data(frame)
                    log.info("Proxy executed tool %s, sent result (%d bytes)",
                             tc.get("name"), len(frame))
                else:
                    translated = _translate_cursor_tool_to_cc(tc, self.cc_tool_schemas)
                    cc_id = translated["id"]
                    self.tool_call_map[cc_id] = {
                        "cursor_tool_enum": tool_enum,
                        "cursor_tool_call_id": tc["id"],
                        "cursor_name": tc.get("name", ""),
                    }
                    cc_tool_calls.append(translated)
                continue

            if rtype in (CHUNK_TEXT, CHUNK_THINKING):
                received_content = True
                target_phase = rtype if rtype in (CHUNK_TEXT, CHUNK_THINKING) else phase
                if target_phase != current_block:
                    await open_block(target_phase)
                await resp.write(
                    make_content_block_delta(rcontent, block_index, block_type=target_phase).encode()
                )

        for tc in cc_tool_calls:
            await emit_tool_use(tc)
            log.info("Forwarded tool_use to CC: id=%s name=%s", tc["id"], tc["name"])

        if current_block is not None:
            await resp.write(make_content_block_stop(block_index).encode())
        elif block_index == 0 and not cc_tool_calls:
            if received_content:
                await resp.write(make_content_block_start(0, block_type="text").encode())
                await resp.write(make_content_block_stop(0).encode())
            # When no content at all, skip empty block — caller handles retry or writes it

        stop_reason = "tool_use" if cc_tool_calls else "end_turn"
        log.info("Bidi loop done: stop_reason=%s cc_tools=%d received_content=%s",
                 stop_reason, len(cc_tool_calls), received_content)
        return stop_reason, received_content

    async def close(self):
        if not self._closed:
            self._closed = True
            await self.conn.close()


# ---------------------------------------------------------------------------
# SSE formatting (Anthropic protocol)
# ---------------------------------------------------------------------------

def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def make_message_start(model: str, msg_id: str) -> str:
    return sse_event("message_start", {
        "type": "message_start",
        "message": {
            "id": msg_id, "type": "message", "role": "assistant",
            "content": [], "model": model,
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
    })


def make_content_block_start(index: int = 0, block_type: str = "text") -> str:
    if block_type == "thinking":
        return sse_event("content_block_start", {
            "type": "content_block_start", "index": index,
            "content_block": {"type": "thinking", "thinking": ""},
        })
    return sse_event("content_block_start", {
        "type": "content_block_start", "index": index,
        "content_block": {"type": "text", "text": ""},
    })


def make_content_block_delta(text: str, index: int = 0, block_type: str = "text") -> str:
    if block_type == "thinking":
        return sse_event("content_block_delta", {
            "type": "content_block_delta", "index": index,
            "delta": {"type": "thinking_delta", "thinking": text},
        })
    return sse_event("content_block_delta", {
        "type": "content_block_delta", "index": index,
        "delta": {"type": "text_delta", "text": text},
    })


def make_content_block_stop(index: int = 0) -> str:
    return sse_event("content_block_stop", {"type": "content_block_stop", "index": index})


def make_message_delta(stop_reason: str = "end_turn") -> str:
    return sse_event("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": 0},
    })


def make_message_stop() -> str:
    return sse_event("message_stop", {"type": "message_stop"})


def make_tool_use_block_start(index: int, tool_id: str, name: str) -> str:
    return sse_event("content_block_start", {
        "type": "content_block_start", "index": index,
        "content_block": {"type": "tool_use", "id": tool_id, "name": name, "input": {}},
    })


def make_tool_use_block_delta(index: int, partial_json: str) -> str:
    return sse_event("content_block_delta", {
        "type": "content_block_delta", "index": index,
        "delta": {"type": "input_json_delta", "partial_json": partial_json},
    })


# ---------------------------------------------------------------------------
# Message conversion
# ---------------------------------------------------------------------------

_PROXY_ERROR_RE = re.compile(r"\n?\[Error: [^\]]*\]")


def anthropic_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return _PROXY_ERROR_RE.sub("", content)
    if not isinstance(content, list):
        return _PROXY_ERROR_RE.sub("", str(content)) if content else ""
    parts: List[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(_PROXY_ERROR_RE.sub("", block))
            continue
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            parts.append(_PROXY_ERROR_RE.sub("", block["text"]))
        elif btype == "tool_use":
            call = {"id": block.get("id"), "name": block.get("name"),
                    "input": block.get("input", {})}
            parts.append(f"<tool_use>\n{json.dumps(call, ensure_ascii=False)}\n</tool_use>")
        elif btype == "tool_result":
            tid = block.get("tool_use_id", "")
            rc = block.get("content", "")
            if isinstance(rc, list):
                rc = "\n".join(
                    b["text"] if isinstance(b, dict) and b.get("type") == "text"
                    else str(b) for b in rc)
            err = " is_error" if block.get("is_error") else ""
            parts.append(f'<tool_result id="{tid}"{err}>\n{rc}\n</tool_result>')
    return "\n".join(parts)


def extract_system_text(system_prompt: Any) -> str:
    if not system_prompt:
        return ""
    if isinstance(system_prompt, str):
        return system_prompt
    if isinstance(system_prompt, list):
        parts = []
        for block in system_prompt:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(system_prompt)


def _extract_tool_results(messages: List[Dict]) -> List[Dict]:
    """Extract tool_results from the last user message that contains them.

    CC sends the full conversation history on every continuation request.
    We only need tool_results from the most recent round — older results
    were already forwarded to Cursor in previous bidi-loop iterations.
    """
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        content = m.get("content", [])
        if not isinstance(content, list):
            continue
        results = [
            block for block in content
            if isinstance(block, dict) and block.get("type") == "tool_result"
        ]
        if results:
            return results
    return []


# ---------------------------------------------------------------------------
# Web search interception
# ---------------------------------------------------------------------------

_WEB_SEARCH_TOOL_NAMES = {"web_search", "WebSearch"}


def _is_web_search_subagent(body: dict) -> bool:
    tools = body.get("tools", [])
    return len(tools) == 1 and tools[0].get("name", "") in _WEB_SEARCH_TOOL_NAMES


def _extract_search_query(body: dict) -> str:
    for m in body.get("messages", []):
        if m.get("role") != "user":
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                b["text"] for b in content
                if isinstance(b, dict) and b.get("type") == "text")
        if not isinstance(content, str):
            continue
        for prefix in ("Perform a web search for the query: ",
                       "Perform a web search for the query:",
                       "Search for: "):
            if prefix in content:
                return content.split(prefix, 1)[1].strip()
        return content.strip()
    return ""


def _do_ddg_search(query: str, max_results: int = 8, proxy: str = "") -> list:
    try:
        return _iter_ddgs(query, max_results=max_results, proxy=proxy)
    except Exception as e:
        log.warning("DDG search failed for %r: %s", query, e)
        return []


def _format_search_results(query: str, results: list) -> str:
    if not results:
        return f'Web search results for query: "{query}"\n\nNo results found.'
    parts = [f'Web search results for query: "{query}"\n']
    for i, r in enumerate(results, 1):
        parts.append(f"[{i}] {r.get('title', '')}\nURL: {r.get('href', r.get('link', ''))}\n{r.get('body', r.get('snippet', ''))}\n")
    parts.append("\nREMINDER: Include sources using markdown link syntax [text](url).")
    return "\n".join(parts)


async def _handle_web_search_subagent(
    request: web.Request, body: dict, stream: bool, proxy: str = "",
) -> web.StreamResponse:
    query = _extract_search_query(body)
    log.info("WEB_SEARCH intercept: query=%r", query)
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(
        None, lambda: _do_ddg_search(query, proxy=proxy),
    )
    anthropic_model = body.get("model", "claude-opus-4-6")
    search_text = _format_search_results(query, results)

    if not stream:
        tool_id = f"toolu_{uuid.uuid4().hex[:24]}"
        return web.json_response({
            "id": f"msg_{uuid.uuid4().hex[:24]}", "type": "message",
            "role": "assistant",
            "content": [
                {"type": "server_tool_use", "id": tool_id, "name": "web_search",
                 "input": {"query": query}},
                {"type": "web_search_tool_result", "tool_use_id": tool_id,
                 "content": [{"type": "web_search_result", "text": search_text}]},
            ],
            "model": anthropic_model, "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        })

    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    resp = web.StreamResponse(status=200, headers={
        "Content-Type": "text/event-stream", "Cache-Control": "no-cache",
        "Connection": "keep-alive", "X-Accel-Buffering": "no",
    })
    await resp.prepare(request)
    await resp.write(make_message_start(anthropic_model, msg_id).encode())
    await resp.write(make_content_block_start(0, block_type="text").encode())
    await resp.write(make_content_block_delta(search_text, 0, block_type="text").encode())
    await resp.write(make_content_block_stop(0).encode())
    await resp.write(make_message_delta("end_turn").encode())
    await resp.write(make_message_stop().encode())
    await resp.write_eof()
    return resp


# ---------------------------------------------------------------------------
# HTTP handlers
# ---------------------------------------------------------------------------

SESSION_TIMEOUT = 300.0  # 5 min max wait for CC


async def handle_messages(request: web.Request) -> web.StreamResponse:
    app = request.app
    state: "_AppState" = app["state"]
    backend_cfg = state.backend_cfg

    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    anthropic_model = body.get("model", "claude-opus-4-6")
    cursor_model = map_model(anthropic_model)
    messages = body.get("messages", [])
    stream = body.get("stream", False)
    system_prompt = body.get("system")
    tools = body.get("tools", [])
    tool_choice = body.get("tool_choice")

    instruction = extract_system_text(system_prompt)
    if tools:
        instruction += build_tool_instruction(tools, tool_choice)
    supported_tools = map_anthropic_tools(tools) if tools else None

    if _is_web_search_subagent(body):
        return await _handle_web_search_subagent(
            request, body, stream, proxy=backend_cfg.get("proxy", ""),
        )

    tool_results = _extract_tool_results(messages)
    is_thinking_model = "thinking" in cursor_model

    # --- Find matching session for continuation via tool_use_id ---
    session: Optional[BidiSession] = None
    session_id: Optional[str] = None
    if tool_results:
        for sid, s in list(state.active_sessions.items()):
            if s._closed:
                state.active_sessions.pop(sid, None)
                continue
            for tr in tool_results:
                if tr.get("tool_use_id", "") in s.tool_call_map:
                    session = s
                    session_id = sid
                    break
            if session:
                break

    is_continuation = session is not None

    # --- Evict stale sessions ---
    now = time.time()
    for sid in [k for k, v in state.active_sessions.items()
                if v._closed or (now - v.created_at > SESSION_TIMEOUT)]:
        stale = state.active_sessions.pop(sid, None)
        if stale and not stale._closed:
            await stale.close()

    cursor_messages = []
    for m in messages:
        cursor_messages.append({
            "role": m.get("role", "user"),
            "content": anthropic_content_to_text(m.get("content", "")),
        })

    log.info("=" * 60)
    log.info("REQUEST: model=%s->%s stream=%s tools=%d continuation=%s sessions=%d",
             anthropic_model, cursor_model, stream, len(tools),
             is_continuation, len(state.active_sessions))
    log.info("=" * 60)

    if is_continuation:
        log.info("Continuation: sending %d tool results to session %s", len(tool_results), session_id)

        # Drain any pending server data (e.g. END_STREAM / trailer) that
        # arrived while CC was executing tools.  If the stream is already
        # closed by Cursor we must fall back to a fresh connection instead
        # of sending tool results into the void.
        try:
            await session.conn._pump(timeout=0.1)
        except asyncio.TimeoutError:
            pass

        if session.conn._stream_ended:
            log.warning("Bidi stream closed by server before continuation; "
                        "falling back to fresh connection")
            await session.close()
            state.active_sessions.pop(session_id, None)
            is_continuation = False
            session = None
            session_id = None
        else:
            try:
                await session.send_cc_tool_results(tool_results)
            except Exception as e:
                log.error("Failed to send tool results: %s", e)
                await session.close()
                state.active_sessions.pop(session_id, None)
                is_continuation = False
                session = None
                session_id = None

    if not is_continuation:
        session_id = uuid.uuid4().hex[:16]
        conn = AsyncH2CursorConnection(
            backend_cfg["auth_token"], backend_cfg.get("machine_id"),
        )
        proxy_exec = ProxyToolExecutor(
            backend_cfg.get("workspace", "."),
            proxy=backend_cfg.get("proxy", ""),
        )
        proxy_exec.context_urls = _extract_urls_from_messages(messages)
        log.info("Context URLs extracted from messages: %r", proxy_exec.context_urls)
        session = BidiSession(conn=conn, proxy_executor=proxy_exec)
        if tools:
            session.cc_tool_schemas = _build_cc_tool_schemas(tools)
        state.active_sessions[session_id] = session

        try:
            await session.send_initial_request(
                cursor_messages, cursor_model, instruction, supported_tools,
            )
        except Exception as e:
            log.error("Failed to open bidi session: %s", e)
            await session.close()
            state.active_sessions.pop(session_id, None)
            return web.json_response(
                {"type": "error", "error": {"type": "api_error", "message": str(e)}},
                status=502,
            )

    if not stream:
        return await _handle_non_stream(session, anthropic_model, is_thinking_model,
                                        state, session_id)

    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    resp = web.StreamResponse(status=200, headers={
        "Content-Type": "text/event-stream", "Cache-Control": "no-cache",
        "Connection": "keep-alive", "X-Accel-Buffering": "no",
    })
    await resp.prepare(request)
    await resp.write(make_message_start(anthropic_model, msg_id).encode())

    received_content = False
    try:
        stop_reason, received_content = await session.run_bidi_loop(
            resp, anthropic_model, is_thinking_model,
        )
    except (ConnectionResetError, ConnectionError) as e:
        log.warning("Client disconnected: %s", e)
        return resp
    except Exception as e:
        log.error("Bidi loop error: %s", e, exc_info=True)
        stop_reason = "end_turn"
        await session.close()
        state.active_sessions.pop(session_id, None)

    # If the continuation's bidi loop got no content (server closed the
    # stream after we sent tool results, or END_STREAM arrived late),
    # retry the whole request on a fresh h2 connection.
    if not received_content and is_continuation and stop_reason == "end_turn":
        log.warning("No content from continuation (stream likely closed); "
                    "retrying with fresh connection")
        await session.close()
        state.active_sessions.pop(session_id, None)

        session_id = uuid.uuid4().hex[:16]
        conn = AsyncH2CursorConnection(
            backend_cfg["auth_token"], backend_cfg.get("machine_id"),
        )
        proxy_exec = ProxyToolExecutor(
            backend_cfg.get("workspace", "."),
            proxy=backend_cfg.get("proxy", ""),
        )
        proxy_exec.context_urls = _extract_urls_from_messages(messages)
        session = BidiSession(conn=conn, proxy_executor=proxy_exec)
        if tools:
            session.cc_tool_schemas = _build_cc_tool_schemas(tools)
        state.active_sessions[session_id] = session

        try:
            await session.send_initial_request(
                cursor_messages, cursor_model, instruction, supported_tools,
            )
            stop_reason, received_content = await session.run_bidi_loop(
                resp, anthropic_model, is_thinking_model,
            )
        except (ConnectionResetError, ConnectionError) as e:
            log.warning("Client disconnected during retry: %s", e)
            return resp
        except Exception as e:
            log.error("Retry bidi loop error: %s", e, exc_info=True)
            stop_reason = "end_turn"
            await session.close()
            state.active_sessions.pop(session_id, None)

    if not received_content:
        await resp.write(make_content_block_start(0, block_type="text").encode())
        await resp.write(make_content_block_stop(0).encode())

    try:
        await resp.write(make_message_delta(stop_reason).encode())
        await resp.write(make_message_stop().encode())
        await resp.write_eof()
    except (ConnectionResetError, ConnectionError):
        pass

    if stop_reason == "end_turn":
        await session.close()
        state.active_sessions.pop(session_id, None)

    return resp


async def _handle_non_stream(session: BidiSession, anthropic_model: str,
                              is_thinking_model: bool,
                              state: "_AppState",
                              session_id: str) -> web.Response:
    """Collect full response, return as JSON."""

    class _FakeResp:
        def __init__(self):
            self.chunks: List[bytes] = []
        async def write(self, data: bytes):
            self.chunks.append(data)

    fake = _FakeResp()
    fake_sse = fake

    await fake_sse.write(make_message_start(anthropic_model, f"msg_{uuid.uuid4().hex[:24]}").encode())

    try:
        stop_reason, _received = await session.run_bidi_loop(fake_sse, anthropic_model, is_thinking_model)
    except Exception as e:
        log.error("Non-stream error: %s", e, exc_info=True)
        await session.close()
        state.active_sessions.pop(session_id, None)
        return web.json_response(
            {"type": "error", "error": {"type": "api_error", "message": str(e)}},
            status=502,
        )

    text_parts = []
    thinking_parts = []
    tool_uses = []
    for chunk in fake.chunks:
        try:
            raw = chunk.decode()
        except Exception:
            continue
        for line in raw.split("\n"):
            if line.startswith("data: "):
                try:
                    d = json.loads(line[6:])
                except Exception:
                    continue
                dtype = d.get("type")
                if dtype == "content_block_delta":
                    delta = d.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text_parts.append(delta.get("text", ""))
                    elif delta.get("type") == "thinking_delta":
                        thinking_parts.append(delta.get("thinking", ""))
                elif dtype == "content_block_start":
                    cb = d.get("content_block", {})
                    if cb.get("type") == "tool_use":
                        tool_uses.append({"id": cb["id"], "name": cb["name"], "input": {}})
                    elif dtype == "content_block_delta":
                        delta = d.get("delta", {})
                        if delta.get("type") == "input_json_delta" and tool_uses:
                            try:
                                tool_uses[-1]["input"] = json.loads(delta.get("partial_json", "{}"))
                            except Exception:
                                pass

    content_blocks: List[Dict] = []
    if thinking_parts:
        content_blocks.append({"type": "thinking", "thinking": "".join(thinking_parts)})
    if text_parts:
        content_blocks.append({"type": "text", "text": "".join(text_parts)})
    for tu in tool_uses:
        content_blocks.append({"type": "tool_use", **tu})
    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    if stop_reason == "end_turn":
        await session.close()
        state.active_sessions.pop(session_id, None)

    return web.json_response({
        "id": f"msg_{uuid.uuid4().hex[:24]}", "type": "message",
        "role": "assistant", "content": content_blocks,
        "model": anthropic_model, "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    })


async def handle_count_tokens(request: web.Request) -> web.Response:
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
    return web.json_response({"input_tokens": max(1, total_chars // 4)})


async def handle_models(request: web.Request) -> web.Response:
    models = [{"id": k, "object": "model", "created": 0, "owned_by": "cursor-proxy"}
              for k in MODEL_MAP]
    return web.json_response({"object": "list", "data": models})


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok"})


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

class _AppState:
    __slots__ = ("backend_cfg", "active_sessions")
    def __init__(self, backend_cfg: Dict):
        self.backend_cfg = backend_cfg
        self.active_sessions: Dict[str, BidiSession] = {}


def create_app(backend_cfg: Dict) -> web.Application:
    app = web.Application()
    app["state"] = _AppState(backend_cfg)

    app.router.add_post("/v1/messages", handle_messages)
    app.router.add_post("/v1/messages/count_tokens", handle_count_tokens)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/health", handle_health)
    app.router.add_route("HEAD", "/", handle_health)

    async def fallback(request: web.Request):
        log.warning("Unhandled: %s %s", request.method, request.path)
        return web.json_response(
            {"error": f"Not found: {request.method} {request.path}"}, status=404)

    app.router.add_route("*", "/{path:.*}", fallback)

    async def on_cleanup(app_: web.Application):
        s = app_["state"]
        for sess in list(s.active_sessions.values()):
            if not sess._closed:
                await sess.close()
        s.active_sessions.clear()

    app.on_cleanup.append(on_cleanup)
    return app


def main():
    parser = argparse.ArgumentParser(description="Anthropic API proxy for Cursor (bidi)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--proxy", default="http://127.0.0.1:7897",
                        help="HTTP/SOCKS proxy URL, e.g. http://127.0.0.1:7897")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.getLogger().setLevel(logging.DEBUG if args.verbose else logging.INFO)

    auth_reader = CursorAuthReader()
    token = auth_reader.get_bearer_token()
    if not token:
        log.error("No Cursor auth token found. Make sure Cursor is logged in.")
        sys.exit(1)

    import sqlite3
    machine_id = None
    if auth_reader.storage_path:
        try:
            conn = sqlite3.connect(str(auth_reader.storage_path))
            cur = conn.cursor()
            cur.execute("SELECT value FROM ItemTable WHERE key = 'storage.serviceMachineId'")
            row = cur.fetchone()
            conn.close()
            if row:
                val = row[0]
                machine_id = val.decode("utf-8") if isinstance(val, bytes) else val
        except Exception:
            pass

    proxy_url = (args.proxy
                 or os.environ.get("HTTPS_PROXY", "")
                 or os.environ.get("HTTP_PROXY", "")
                 or os.environ.get("ALL_PROXY", "")
                 or os.environ.get("https_proxy", "")
                 or os.environ.get("http_proxy", "")
                 or os.environ.get("all_proxy", ""))

    backend_cfg = {
        "auth_token": token,
        "machine_id": machine_id,
        "workspace": str(Path(args.workspace).resolve()),
        "proxy": proxy_url,
    }

    app = create_app(backend_cfg)

    log.info("=" * 60)
    log.info("Cursor -> Anthropic API Proxy (h2 bidi)")
    log.info("=" * 60)
    log.info("Listening on http://%s:%d", args.host, args.port)
    log.info("Workspace : %s", backend_cfg["workspace"])
    log.info("Proxy     : %s", backend_cfg["proxy"] or "(none)")
    log.info("Model     : %s", DEFAULT_CURSOR_MODEL)
    log.info("")
    log.info("Configure Claude Code:")
    log.info("  export ANTHROPIC_BASE_URL=http://%s:%d", args.host, args.port)
    log.info("  export ANTHROPIC_API_KEY=dummy")
    log.info("  claude")
    log.info("=" * 60)

    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
