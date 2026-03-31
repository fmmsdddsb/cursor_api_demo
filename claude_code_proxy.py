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
import shutil
from typing import Optional, Dict, List, Any, Tuple, Set
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path, PureWindowsPath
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
    "claude-opus-4-6-20260301": "claude-4.6-opus-high",
    "claude-opus-4-6": "claude-4.6-opus-high",
    "claude-4.6-opus": "claude-4.6-opus-high",
    "claude-opus-4-6-20260301-thinking": "claude-4.6-opus-high-thinking",
    "claude-opus-4-6-thinking": "claude-4.6-opus-high-thinking",
    "claude-4.6-opus-thinking": "claude-4.6-opus-high-thinking",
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

_CC_NAME_LOWER: Dict[str, str] = {v.lower(): v for v in CURSOR_NAME_TO_CC.values()}

_PARAM_SYNONYMS: Dict[str, str] = {
    "search_term": "query", "query": "search_term",
    "relative_workspace_path": "path",
    "file_path": "path",
    "target_file": "path",
    "directory_path": "path", "path": "file_path",
    "contents_after_edit": "contents", "content": "contents", "contents": "content",
    "regex": "pattern", "pattern": "glob_pattern", "glob_pattern": "pattern",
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


def _resolve_cursor_path_for_cc(path_value: Any, workspace_root: Optional[Path]) -> Any:
    """Convert Cursor workspace-relative paths to absolute paths for CC tools."""
    if not isinstance(path_value, str) or not path_value:
        return path_value
    if path_value.startswith(("http://", "https://")):
        return path_value
    p = Path(path_value)
    if p.is_absolute() or workspace_root is None:
        return str(p)
    return str((workspace_root / p).resolve())


def _windows_path_to_posix(path_value: str) -> str:
    """Convert a Windows path to Git Bash/MSYS style."""
    if not path_value:
        return path_value
    if path_value.startswith(("//", "/")):
        return path_value.replace("\\", "/")
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", path_value)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/{drive}/{rest}"
    return path_value.replace("\\", "/")


def _bash_single_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _looks_like_real_windows_bash(path_value: str) -> bool:
    norm = path_value.replace("/", "\\").lower()
    if not norm.endswith("bash.exe"):
        return False
    # Exclude the WSL launcher and WindowsApps shim.
    if norm.endswith(r"\windows\system32\bash.exe"):
        return False
    if "\\windowsapps\\" in norm:
        return False
    return os.path.exists(path_value)


def _candidate_git_bash_paths_from_git(git_path: str) -> List[str]:
    git_path_obj = Path(git_path)
    return [
        str((git_path_obj.parent.parent / "bin" / "bash.exe")),
        str((git_path_obj.parent.parent / "usr" / "bin" / "bash.exe")),
    ]


def _discover_windows_git_path() -> str:
    candidates: List[str] = []

    git_from_path = shutil.which("git")
    if git_from_path:
        candidates.append(git_from_path)

    try:
        res = subprocess.run(
            ["where.exe", "git"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.stdout:
            candidates.extend([line.strip() for line in res.stdout.splitlines() if line.strip()])
    except Exception:
        pass

    for candidate in candidates:
        if candidate.lower().endswith("git.exe") and os.path.exists(candidate):
            return candidate
    return ""


def _find_windows_bash_path() -> str:
    """Best-effort Git Bash lookup for prompt metadata and nested `claude` runs."""
    explicit = os.environ.get("CLAUDE_CODE_GIT_BASH_PATH", "")
    if explicit and _looks_like_real_windows_bash(explicit):
        return explicit

    candidates: List[str] = []
    git_path = _discover_windows_git_path()
    if git_path:
        candidates.extend(_candidate_git_bash_paths_from_git(git_path))

    shell_env = os.environ.get("SHELL", "")
    if shell_env:
        candidates.append(shell_env)

    candidates.extend([
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
        r"C:\Program Files (x86)\Git\usr\bin\bash.exe",
    ])

    for candidate in candidates:
        if candidate and _looks_like_real_windows_bash(candidate):
            return candidate

    return "bash"


def _unwrap_cmd_exe_command(command: str) -> str:
    m = re.match(
        r'^\s*cmd(?:\.exe)?\s+/c\s+(".*"|\'.*\'|.+?)\s*$',
        command,
        flags=re.IGNORECASE,
    )
    if not m:
        return command
    inner = m.group(1).strip()
    if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in "\"'":
        inner = inner[1:-1]
    # CMD commonly chains commands with single '&'; normalize them for Bash.
    inner = re.sub(r'(?<!&)&(?!&)', ' && ', inner)
    return inner.strip()


def _rewrite_cmd_set_to_export(command: str) -> str:
    pattern = re.compile(
        r'(^|&&\s*|;\s*)(set)\s+([A-Za-z_][A-Za-z0-9_]*)=(?:"([^"]*)"|\'([^\']*)\'|([^\s;&|]+))',
        flags=re.IGNORECASE,
    )

    def repl(m: re.Match) -> str:
        prefix = m.group(1)
        key = m.group(3)
        value = m.group(4) or m.group(5) or m.group(6) or ""
        return f"{prefix}export {key}={_bash_single_quote(value)}"

    return pattern.sub(repl, command)


def _inject_windows_claude_env(command: str) -> str:
    if re.search(r'(^|[\s;&|])(?:export\s+)?CLAUDE_CODE_GIT_BASH_PATH=', command):
        return command
    if not re.search(r'(^|[\s;&|()])claude(?:\.cmd|\.exe)?\b', command, flags=re.IGNORECASE):
        return command

    bash_path = _find_windows_bash_path()
    if not bash_path or bash_path == "bash":
        return command

    injected = False

    def repl(m: re.Match) -> str:
        nonlocal injected
        if injected:
            return m.group(0)
        injected = True
        prefix = m.group(1)
        cmd = m.group(2)
        return f"{prefix}CLAUDE_CODE_GIT_BASH_PATH={_bash_single_quote(bash_path)} {cmd}"

    return re.sub(
        r'(^|&&\s*|;\s*|\|\|\s*)(claude(?:\.cmd|\.exe)?\b)',
        repl,
        command,
        count=1,
        flags=re.IGNORECASE,
    )


def _normalize_cmd_style_dir(command: str) -> Optional[str]:
    """
    Convert a common CMD-style `dir /s /b <pattern>` command into a Bash `find`.
    """
    m = re.match(r'^\s*dir\s+/s\s+/b\s+(.+?)\s*$', command, flags=re.IGNORECASE)
    if not m:
        return None

    raw_target = m.group(1).strip()
    if len(raw_target) >= 2 and raw_target[0] == raw_target[-1] and raw_target[0] in "\"'":
        raw_target = raw_target[1:-1]

    target_path = PureWindowsPath(raw_target)
    wildcard_name = None
    if any(ch in target_path.name for ch in "*?"):
        wildcard_name = target_path.name
        search_root = str(target_path.parent)
    else:
        search_root = raw_target

    search_root = _windows_path_to_posix(search_root)
    if wildcard_name:
        return f"find {_bash_single_quote(search_root)} -type f -name {_bash_single_quote(wildcard_name)}"
    return f"find {_bash_single_quote(search_root)} -type f"


def _normalize_windowsish_bash_command(
    command: str,
    cwd: Optional[str] = None,
) -> str:
    """
    Normalize the most common CMD-style commands/paths before forwarding to Bash.
    """
    normalized = command.strip()
    if not normalized:
        return normalized

    normalized = _unwrap_cmd_exe_command(normalized)
    normalized = _rewrite_cmd_set_to_export(normalized)

    cd_match = re.match(
        r'^\s*cd\s+/d\s+(".*?"|\'.*?\'|\S+)(?:\s*&&\s*(.*))?\s*$',
        normalized,
        flags=re.IGNORECASE,
    )
    if cd_match:
        raw_path = cd_match.group(1).strip().strip("\"'")
        tail = (cd_match.group(2) or "").strip()
        normalized = f"cd {_bash_single_quote(_windows_path_to_posix(raw_path))}"
        if tail:
            normalized += f" && {tail}"

    dir_rewritten = _normalize_cmd_style_dir(normalized)
    if dir_rewritten:
        normalized = dir_rewritten

    # Rewrite obvious Windows path tokens that Bash would misread due to backslashes.
    normalized = re.sub(
        r'(?<![\w/.-])([A-Za-z]:\\[^\s"\'|&;<>]*)',
        lambda m: _windows_path_to_posix(m.group(1)),
        normalized,
    )
    normalized = re.sub(
        r'(?<![\w/.-])([^\s"\'|&;<>]*\\[^\s"\'|&;<>]*\.[A-Za-z0-9_*?]+)',
        lambda m: m.group(1).replace("\\", "/"),
        normalized,
    )

    normalized = _inject_windows_claude_env(normalized)

    if cwd:
        cwd_posix = _windows_path_to_posix(cwd) if re.match(r'^[A-Za-z]:[\\/]', cwd) else cwd.replace("\\", "/")
        if not re.match(r"^\s*(cd|pushd)\b", normalized, flags=re.IGNORECASE):
            normalized = f"cd {_bash_single_quote(cwd_posix)} && {normalized}"

    return normalized


def _translate_cursor_tool_to_cc(
    call: Dict, cc_schemas: Optional[Dict[str, set]] = None,
    workspace_root: Optional[Path] = None,
) -> Dict:
    cursor_name = call.get("name", "")
    cc_name = CURSOR_NAME_TO_CC.get(cursor_name, cursor_name)
    raw_input = dict(call.get("input", {}))

    if cursor_name == "run_terminal_cmd":
        command = raw_input.get("command", "")
        cwd = raw_input.get("cwd")
        if sys.platform == "win32":
            command = _normalize_windowsish_bash_command(command, cwd=cwd)
        cc_input: Dict[str, Any] = {"command": command}
        if raw_input.get("timeout"):
            cc_input["timeout"] = raw_input["timeout"]
    elif cursor_name == "web_search":
        term = raw_input.get("search_term", raw_input.get("query", ""))
        cc_input = {"query": term, "search_term": term}
    elif cursor_name == "read_file":
        target = (raw_input.get("target_file")
                  or raw_input.get("relative_workspace_path")
                  or raw_input.get("file_path", ""))
        target = _resolve_cursor_path_for_cc(target, workspace_root)
        cc_input = {"path": target, "target_file": target, "file_path": target}
        start = raw_input.get("start_line_one_indexed")
        if start is not None:
            cc_input["offset"] = start
        elif raw_input.get("offset") is not None:
            cc_input["offset"] = raw_input["offset"]
            start = raw_input["offset"]
        end = raw_input.get("end_line_one_indexed_inclusive")
        if end is not None:
            if start is not None:
                cc_input["limit"] = end - start + 1
            else:
                cc_input["limit"] = end
        elif raw_input.get("limit") is not None:
            cc_input["limit"] = raw_input["limit"]
    elif cursor_name in ("grep", "codebase_search"):
        cc_input = {"pattern": raw_input.get("pattern", raw_input.get("regex", ""))}
        if raw_input.get("path"):
            cc_input["path"] = raw_input["path"]
        if raw_input.get("include"):
            cc_input["include"] = raw_input["include"]
    elif cursor_name == "search_replace":
        file_path = raw_input.get("relative_workspace_path", raw_input.get("file_path", ""))
        file_path = _resolve_cursor_path_for_cc(file_path, workspace_root)
        old_string = raw_input.get("old_string", "")
        new_string = raw_input.get("new_string", "")
        contents = raw_input.get("contents_after_edit", raw_input.get("contents", raw_input.get("content", "")))

        if not old_string and contents:
            cc_name = "Write"
            cc_input = {"path": file_path, "file_path": file_path, "content": contents}
            log.info("_translate search_replace -> Write (create): file=%s content_len=%d",
                     file_path, len(contents))
        else:
            cc_input = {
                "path": file_path, "file_path": file_path,
                "old_string": old_string,
                "new_string": new_string,
            }
    elif cursor_name == "write":
        file_path = raw_input.get("relative_workspace_path", raw_input.get("file_path", ""))
        file_path = _resolve_cursor_path_for_cc(file_path, workspace_root)
        contents = (raw_input.get("contents_after_edit")
                    or raw_input.get("content")
                    or raw_input.get("contents")
                    or raw_input.get("new_string", ""))
        cc_name = "Write"
        cc_input = {"path": file_path, "file_path": file_path, "content": contents, "contents": contents}
        log.info("_translate write: raw_keys=%s file_path=%s contents_len=%d",
                 list(raw_input.keys()), cc_input.get("file_path", ""),
                 len(cc_input.get("content", "")))
    elif cursor_name in ("glob_file_search", "file_search"):
        cc_input = {"glob_pattern": raw_input.get("pattern", raw_input.get("query", raw_input.get("glob_pattern", "")))}
        if raw_input.get("path"):
            cc_input["path"] = _resolve_cursor_path_for_cc(raw_input["path"], workspace_root)
    elif cursor_name == "list_dir":
        dir_path = raw_input.get("directory_path", raw_input.get("path", "."))
        cc_input = {"path": _resolve_cursor_path_for_cc(dir_path, workspace_root)}
    elif cursor_name == "web_fetch":
        cc_input = {"url": raw_input.get("url", "")}
    elif cursor_name == "delete_file":
        fp = raw_input.get("relative_workspace_path", raw_input.get("file_path", ""))
        fp = _resolve_cursor_path_for_cc(fp, workspace_root)
        cc_input = {"path": fp, "file_path": fp}
    else:
        cc_input = raw_input

    schema_key = cc_name if cc_name in cc_schemas else None if not cc_schemas else None
    if not schema_key and cc_schemas:
        for sk in cc_schemas:
            if sk.lower() == cc_name.lower():
                schema_key = sk
                break
    if schema_key:
        accepted = cc_schemas[schema_key]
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
        remapped_keys = {k for k in cc_input if _PARAM_SYNONYMS.get(k) in validated}
        dropped = set(cc_input.keys()) - set(validated.keys()) - remapped_keys
        if dropped:
            log.warning("_translate %s->%s: schema validation dropped keys: %s (accepted=%s)",
                        cursor_name, cc_name, dropped, accepted)
        cc_input = validated

    translated = {"id": call["id"], "name": cc_name, "input": cc_input}
    if cc_name in {"Read", "Write", "Edit", "Delete", "ListDir", "Glob"}:
        log.info("Translated %s->%s: input_keys=%s path=%s",
                 cursor_name, cc_name, list(cc_input.keys()),
                 cc_input.get("file_path", cc_input.get("path", "")))
    return translated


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
                    try:
                        await self._pump(timeout=1.0)
                    except asyncio.TimeoutError:
                        pass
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
        if self.reader is None:
            self._stream_ended = True
            return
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
            elif isinstance(ev, h2.events.PingReceived):
                pass  # h2 library auto-responds to pings
        await self._flush()

    async def ping(self):
        """Send an h2 PING frame to keep the connection alive."""
        if self.h2_conn and self.writer and not self._stream_ended:
            try:
                self.h2_conn.ping(b"\x00" * 8)
                await self._flush()
            except Exception:
                pass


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
    if sys.platform == "win32":
        shell_path = _find_windows_bash_path()
    else:
        shell_path = os.environ.get("SHELL", "/bin/bash")
    meta += ProtobufEncoder.encode_field(4, 2, shell_path)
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
            log.info("decode_tool_call: no tool_call_id (field 3), fields=%s",
                     sorted(fields.keys()))
            return None
        tool_enum = ProtobufDecoder.get_int(fields, 1) or 0
        name = ProtobufDecoder.get_string(fields, 9) or "unknown"
        raw_args = ProtobufDecoder.get_string(fields, 10) or ""
        is_streaming = bool(ProtobufDecoder.get_int(fields, 14) or 0)
        is_last_message = bool(ProtobufDecoder.get_int(fields, 15) or 0)
        params, json_complete = _decode_json_args(raw_args)
        typed_params = _extract_typed_params(fields, name, source="client_side_tool_call")
        if typed_params:
            params = typed_params if not params else {**typed_params, **params}
        log.info("decode_tool_call: enum=%d name=%s id=%s params_keys=%s raw_args_len=%d "
                 "json_complete=%s streaming=%s last=%s typed_keys=%s",
                 tool_enum, name, tool_call_id, list(params.keys()), len(raw_args),
                 json_complete, is_streaming, is_last_message, list(typed_params.keys()))
        return {"id": tool_call_id, "name": name, "input": params,
                "cursor_tool_enum": tool_enum, "json_complete": json_complete,
                "raw_args": raw_args, "is_streaming": is_streaming,
                "is_last_message": is_last_message,
                "stream_source": "client_side_tool_call"}
    except Exception as e:
        log.info("decode_tool_call: exception: %s (data_len=%d)", e, len(data))
        return None


def _decode_json_args(raw_args: str) -> Tuple[Dict[str, Any], bool]:
    if not raw_args:
        return {}, True
    try:
        decoded = json.loads(raw_args)
        if isinstance(decoded, dict):
            return decoded, True
        return {"value": decoded}, True
    except (json.JSONDecodeError, TypeError):
        log.info("decode_tool_call: raw_args JSON incomplete (%d bytes): %s",
                 len(raw_args), raw_args[:200])
        return {}, False


def decode_partial_tool_call(data: bytes) -> Optional[Dict]:
    try:
        fields = ProtobufDecoder.decode_message(data)
        tool_call_id = ProtobufDecoder.get_string(fields, 2)
        if not tool_call_id:
            return None
        return {
            "id": tool_call_id,
            "name": ProtobufDecoder.get_string(fields, 3) or "unknown",
            "input": {},
            "cursor_tool_enum": ProtobufDecoder.get_int(fields, 1) or 0,
            "json_complete": False,
            "raw_args": "",
            "is_streaming": True,
            "is_last_message": False,
            "stream_source": "partial_tool_call",
            "saw_partial_start": True,
        }
    except Exception as e:
        log.debug("decode_partial_tool_call: exception: %s (data_len=%d)", e, len(data))
        return None


def decode_streamed_tool_call(data: bytes, *, version: int) -> Optional[Dict]:
    try:
        fields = ProtobufDecoder.decode_message(data)
        tool_call_id = ProtobufDecoder.get_string(fields, 2)
        if not tool_call_id:
            return None
        raw_args_field = 10 if version == 2 else 9
        raw_args = ProtobufDecoder.get_string(fields, raw_args_field) or ""
        params, json_complete = _decode_json_args(raw_args)
        typed_params = _extract_typed_params(fields, "", source=f"streamed_tool_call_v{version}")
        if typed_params:
            params = typed_params if not params else {**typed_params, **params}
        return {
            "id": tool_call_id,
            "name": ProtobufDecoder.get_string(fields, 8 if version == 2 else 8) or "unknown",
            "input": params,
            "cursor_tool_enum": ProtobufDecoder.get_int(fields, 1) or 0,
            "json_complete": json_complete,
            "raw_args": raw_args,
            "is_streaming": True,
            "is_last_message": False,
            "stream_source": f"streamed_tool_call_v{version}",
        }
    except Exception as e:
        log.debug("decode_streamed_tool_call(v%s): exception: %s (data_len=%d)",
                  version, e, len(data))
        return None


def _merge_raw_args(existing: str, new: str) -> str:
    if not existing:
        return new
    if not new:
        return existing
    if new.startswith(existing):
        return new
    if existing.startswith(new):
        return existing
    max_overlap = min(len(existing), len(new))
    for overlap in range(max_overlap, 0, -1):
        if existing[-overlap:] == new[:overlap]:
            return existing + new[overlap:]
    return existing + new


def _merge_tool_call_chunk(existing: Optional[Dict], incoming: Dict) -> Dict:
    merged = dict(existing or {})
    merged["id"] = incoming.get("id") or merged.get("id", "")
    merged["name"] = incoming.get("name") or merged.get("name", "unknown")
    merged["cursor_tool_enum"] = incoming.get("cursor_tool_enum") or merged.get("cursor_tool_enum", 0)
    merged["stream_source"] = incoming.get("stream_source") or merged.get("stream_source", "")
    merged["is_streaming"] = bool(merged.get("is_streaming") or incoming.get("is_streaming"))
    merged["is_last_message"] = bool(merged.get("is_last_message") or incoming.get("is_last_message"))
    merged["saw_partial_start"] = bool(merged.get("saw_partial_start") or incoming.get("saw_partial_start"))

    raw_args = _merge_raw_args(merged.get("raw_args", ""), incoming.get("raw_args", ""))
    merged["raw_args"] = raw_args

    existing_input = merged.get("input")
    if not isinstance(existing_input, dict):
        existing_input = {}
    incoming_input = incoming.get("input")
    if not isinstance(incoming_input, dict):
        incoming_input = {}
    combined_input = dict(existing_input)
    if incoming_input:
        combined_input.update(incoming_input)

    if raw_args:
        params, json_complete = _decode_json_args(raw_args)
        merged["json_complete"] = json_complete
        if params:
            merged["input"] = {**combined_input, **params}
        else:
            merged["input"] = combined_input
    else:
        merged["input"] = combined_input
        merged["json_complete"] = bool(merged.get("input"))

    return merged


def _tool_call_is_ready(tc: Dict) -> bool:
    if not tc.get("id"):
        return False
    if tc.get("input") and tc.get("stream_source") == "client_side_tool_call":
        if not _tool_call_has_required_input(tc):
            return False
        return True
    if tc.get("saw_partial_start") and not tc.get("raw_args") and not tc.get("input"):
        return False
    if tc.get("is_last_message"):
        return bool(tc.get("json_complete") or tc.get("input"))
    if str(tc.get("stream_source", "")).startswith("streamed_tool_call_v"):
        return bool(tc.get("json_complete") or tc.get("input"))
    if tc.get("is_streaming"):
        return False
    return bool(tc.get("json_complete") or tc.get("input"))


def _tool_call_has_required_input(tc: Dict) -> bool:
    tool_enum = tc.get("cursor_tool_enum", 0)
    tool_name = str(tc.get("name", ""))
    tool_input = tc.get("input") or {}
    if not isinstance(tool_input, dict):
        return False

    if tool_enum == 38 or tool_name in {"write", "search_replace"}:
        if tool_input.get("waiting_for_file_contents"):
            return False
        return any(
            tool_input.get(k)
            for k in ("contents_after_edit", "content", "contents", "new_string", "old_string")
        )

    if tool_enum == 15 or tool_name == "run_terminal_cmd":
        return bool(tool_input.get("command"))

    if tool_enum == 40 or tool_name == "read_file":
        return bool(
            tool_input.get("relative_workspace_path")
            or tool_input.get("target_file")
            or tool_input.get("file_path")
        )

    if tool_enum in (41, 42) or tool_name in {"grep", "ripgrep_raw_search", "glob_file_search"}:
        return bool(tool_input.get("pattern") or tool_input.get("glob_pattern") or tool_input.get("query"))

    return bool(tool_input)


def _extract_typed_params(fields: Dict, name: str, source: str = "client_side_tool_call") -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    if source == "streamed_tool_call_v1":
        extractors = _STREAMED_V1_TYPED_PARAM_EXTRACTORS
    elif source == "streamed_tool_call_v2":
        extractors = _CLIENT_SIDE_TYPED_PARAM_EXTRACTORS
    else:
        extractors = _CLIENT_SIDE_TYPED_PARAM_EXTRACTORS
    try:
        for fnum, param_extract in extractors:
            sub = ProtobufDecoder.get_bytes(fields, fnum)
            if sub:
                extracted = param_extract(sub)
                if extracted:
                    params.update(extracted)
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
    # Try multiple fields for content: field 2, 3, 4, 5
    contents = (ProtobufDecoder.get_string(sf, 2)
                or ProtobufDecoder.get_string(sf, 3)
                or ProtobufDecoder.get_string(sf, 4)
                or ProtobufDecoder.get_string(sf, 5))
    if contents:
        p["contents_after_edit"] = contents
    old_str = ProtobufDecoder.get_string(sf, 6) or ProtobufDecoder.get_string(sf, 3)
    new_str = ProtobufDecoder.get_string(sf, 7) or ProtobufDecoder.get_string(sf, 4)
    if old_str and "relative_workspace_path" in p:
        p["old_string"] = old_str
    if new_str and "relative_workspace_path" in p:
        p["new_string"] = new_str
    log.debug("_extract_edit_params: fields=%s result_keys=%s", sorted(sf.keys()), list(p.keys()))
    return p


def _extract_edit_v2_params(sub: bytes) -> Dict[str, Any]:
    sf = ProtobufDecoder.decode_message(sub)
    p: Dict[str, Any] = {}
    path = ProtobufDecoder.get_string(sf, 1)
    if path:
        p["relative_workspace_path"] = path

    contents = (
        ProtobufDecoder.get_string(sf, 2)
        or ProtobufDecoder.get_string(sf, 9)
    )
    if not contents:
        text_block = ProtobufDecoder.get_bytes(sf, 4)
        if text_block:
            text_fields = ProtobufDecoder.decode_message(text_block)
            contents = ProtobufDecoder.get_string(text_fields, 1) or contents
    if not contents:
        code_block = ProtobufDecoder.get_bytes(sf, 5)
        if code_block:
            code_fields = ProtobufDecoder.decode_message(code_block)
            contents = ProtobufDecoder.get_string(code_fields, 1) or contents
    if contents:
        p["contents_after_edit"] = contents

    waiting = ProtobufDecoder.get_int(sf, 3)
    if waiting is not None:
        p["waiting_for_file_contents"] = bool(waiting)

    result_for_model = ProtobufDecoder.get_string(sf, 8) or ProtobufDecoder.get_string(sf, 7)
    if result_for_model:
        p["result_for_model"] = result_for_model

    log.debug("_extract_edit_v2_params: fields=%s result_keys=%s",
              sorted(sf.keys()), list(p.keys()))
    return p


def _extract_pattern_params(sub: bytes) -> Dict[str, Any]:
    sf = ProtobufDecoder.decode_message(sub)
    q = ProtobufDecoder.get_string(sf, 1)
    return {"pattern": q} if q else {}


_CLIENT_SIDE_TYPED_PARAM_EXTRACTORS: List[Tuple[int, Any]] = [
    (23, _extract_terminal_params),
    (26, _extract_web_search_params),
    (8, _extract_file_path_params),
    (12, _extract_dir_params),
    (13, _extract_edit_params),
    (50, _extract_edit_v2_params),
    (52, _extract_dir_params),
    (53, _extract_file_path_params),
    (19, _extract_file_path_params),
    (54, _extract_pattern_params),
    (55, _extract_pattern_params),
]

_STREAMED_V1_TYPED_PARAM_EXTRACTORS: List[Tuple[int, Any]] = [
    (25, _extract_terminal_params),
    (28, _extract_web_search_params),
    (7, _extract_file_path_params),
    (12, _extract_dir_params),
    (13, _extract_edit_params),
    (19, _extract_file_path_params),
    (52, _extract_edit_v2_params),
    (53, _extract_dir_params),
    (54, _extract_file_path_params),
    (55, _extract_pattern_params),
    (56, _extract_pattern_params),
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

    if 1 in outer:
        for wire_type, value in outer[1]:
            if wire_type == 2 and isinstance(value, bytes) and len(value) > 5:
                tc = decode_tool_call(value)
                if tc:
                    return ("tool_call", json.dumps(tc, ensure_ascii=False))
        entries = outer[1]
        entry_info = [(wt, len(v) if isinstance(v, bytes) else v) for wt, v in entries]
        log.info("_parse_response_chunk: field 1 present (%d entries) but no valid tool_call: %s",
                 len(entries), entry_info)

    resp_data = ProtobufDecoder.get_bytes(outer, 2)
    if not resp_data:
        if 1 not in outer:
            field_nums = sorted(outer.keys())
            log.debug("_parse_response_chunk: no field 1 or 2, fields present: %s", field_nums)
        return None

    inner = ProtobufDecoder.decode_message(resp_data)
    for field_num, version in ((13, 1), (36, 2)):
        if field_num in inner:
            for wire_type, value in inner[field_num]:
                if wire_type == 2 and isinstance(value, bytes) and len(value) > 2:
                    tc = decode_streamed_tool_call(value, version=version)
                    if tc:
                        return ("tool_call", json.dumps(tc, ensure_ascii=False))
    if 15 in inner:
        for wire_type, value in inner[15]:
            if wire_type == 2 and isinstance(value, bytes) and len(value) > 2:
                tc = decode_partial_tool_call(value)
                if tc:
                    return ("tool_call", json.dumps(tc, ensure_ascii=False))
    text = ProtobufDecoder.get_string(inner, 1)
    if text:
        return ("text", text)
    if 25 in inner:
        return ("separator", "")
    inner_fields = sorted(inner.keys())
    if inner_fields and inner_fields != [1]:
        log.debug("_parse_response_chunk: inner fields=%s (no text in f1, no separator in f25)",
                  inner_fields)
    return None


# ---------------------------------------------------------------------------
# Embedded tool call parsing (model outputs tool calls as XML text)
# ---------------------------------------------------------------------------

_EMBEDDED_TOOL_USE_RE = re.compile(
    r'<tool_use\b[^>]*>(.*?)</tool_use>',
    re.DOTALL,
)
_RAW_TOOL_CALL_START_RE = re.compile(
    r'\{\s*"id"\s*:\s*"toolu_[^"]+"',
    re.DOTALL,
)


def _normalize_embedded_tool_call(tc: Dict[str, Any]) -> Optional[Dict]:
    name = tc.get("name")
    if not isinstance(name, str) or not name:
        return None
    tool_input = tc.get("input", {})
    if not isinstance(tool_input, dict):
        tool_input = {}
    tool_id = tc.get("id")
    if not isinstance(tool_id, str) or not tool_id:
        tool_id = f"toolu_{uuid.uuid4().hex[:24]}"
    return {"id": tool_id, "name": name, "input": tool_input}


def _parse_raw_json_tool_calls(text: str) -> List[Dict]:
    tool_calls: List[Dict] = []
    decoder = json.JSONDecoder()
    for match in _RAW_TOOL_CALL_START_RE.finditer(text):
        try:
            obj, _end = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            normalized = _normalize_embedded_tool_call(obj)
            if normalized:
                tool_calls.append(normalized)
    return tool_calls


def _looks_like_embedded_tool_fragment(text: str) -> bool:
    if "<tool" in text or "</tool" in text:
        return True
    return (
        "toolu_" in text
        and '"name"' in text
        and ('"input"' in text or '"file_path"' in text or '"command"' in text)
    )


def _parse_embedded_tool_calls(text: str) -> List[Dict]:
    """Parse <tool_use>JSON</tool_use> blocks from model text output.

    Some models (especially thinking variants) emit tool calls as XML text
    instead of using the native protobuf tool-call mechanism.  This extracts
    those embedded calls so they can be forwarded as proper tool_use blocks.
    """
    tool_calls: List[Dict] = []
    for match in _EMBEDDED_TOOL_USE_RE.finditer(text):
        content = match.group(1).strip()
        try:
            tc = json.loads(content)
            if isinstance(tc, dict):
                normalized = _normalize_embedded_tool_call(tc)
                if normalized:
                    tool_calls.append(normalized)
        except (json.JSONDecodeError, TypeError):
            pass
    if tool_calls:
        return tool_calls
    return _parse_raw_json_tool_calls(text)


# ---------------------------------------------------------------------------
# Tool result encoding: CC result → Cursor ClientSideToolV2Result protobuf
# ---------------------------------------------------------------------------

def encode_tool_result_proto(tool_enum: int, tool_call_id: str,
                             content: str, is_error: bool = False,
                             cc_name: str = "") -> bytes:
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
        result_bytes = _encode_result_for_tool(tool_enum, content, cc_name=cc_name)
        msg += ProtobufEncoder.encode_field(result_field, 2, result_bytes)

    return msg


def _encode_result_for_tool(tool_enum: int, content: str,
                            cc_name: str = "") -> bytes:
    """Encode tool-specific result protobuf inner message."""
    if tool_enum == 40:  # READ_FILE_V2
        return ProtobufEncoder.encode_field(1, 2, content)
    elif tool_enum == 15:  # RUN_TERMINAL_COMMAND_V2
        msg = ProtobufEncoder.encode_field(1, 2, content)
        msg += ProtobufEncoder.encode_field(2, 0, 0)
        return msg
    elif tool_enum in (38, 7):  # EDIT_FILE_V2 / EDIT_FILE
        if cc_name == "Write":
            msg = ProtobufEncoder.encode_field(1, 2, content or "")
            msg += ProtobufEncoder.encode_field(2, 0, 1)
            return msg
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
                             content: str, is_error: bool = False,
                             cc_name: str = "") -> bytes:
    """Wrap a tool result in a StreamUnifiedChatRequestWithTools field-2 frame."""
    result_msg = encode_tool_result_proto(tool_enum, tool_call_id, content, is_error,
                                          cc_name=cc_name)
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
    seen_tool_ids: Set[str] = dataclass_field(default_factory=set)
    pending_tool_calls: Dict[str, Dict] = dataclass_field(default_factory=dict)
    _closed: bool = False
    _keepalive_task: Optional[asyncio.Task] = dataclass_field(default=None, repr=False)
    _sse_keepalive_task: Optional[asyncio.Task] = dataclass_field(default=None, repr=False)

    def start_keepalive(self, interval: float = 15.0):
        """Start periodic h2 PING to prevent idle timeout on the bidi stream."""
        if self._keepalive_task and not self._keepalive_task.done():
            return

        async def _loop():
            try:
                while not self._closed and not self.conn._stream_ended:
                    await asyncio.sleep(interval)
                    if self._closed or self.conn._stream_ended:
                        break
                    await self.conn.ping()
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        self._keepalive_task = asyncio.ensure_future(_loop())

    def stop_keepalive(self):
        if self._keepalive_task and not self._keepalive_task.done():
            self._keepalive_task.cancel()
            self._keepalive_task = None

    async def send_initial_request(self, messages: List[Dict], model: str,
                                   instruction: str,
                                   supported_tools: Optional[List[int]]):
        await self.conn.connect()
        await self.conn.open_stream()
        body = build_request_body(messages, model, instruction, supported_tools)
        await self.conn.send_data(body)
        log.info("Sent initial request (%d bytes) on stream %d", len(body), self.conn.stream_id)

    async def send_cc_tool_results(self, results: List[Dict]):
        self.stop_keepalive()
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
                content, is_error, cc_name=mapping.get("cc_name", ""),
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
        has_text_block = False

        TOOL_IDLE_TIMEOUT = 120.0
        SSE_KEEPALIVE_INTERVAL = 10.0

        async def _sse_keepalive_loop():
            """Send SSE comments periodically to prevent client-side idle timeout."""
            try:
                while True:
                    await asyncio.sleep(SSE_KEEPALIVE_INTERVAL)
                    try:
                        await resp.write(b": keepalive\n\n")
                    except (ConnectionResetError, ConnectionError, OSError):
                        break
            except asyncio.CancelledError:
                pass

        if self._sse_keepalive_task and not self._sse_keepalive_task.done():
            self._sse_keepalive_task.cancel()
        self._sse_keepalive_task = asyncio.ensure_future(_sse_keepalive_loop())

        async def close_current_block():
            nonlocal block_index, current_block
            if current_block is None:
                return
            if current_block == CHUNK_THINKING:
                await resp.write(make_signature_delta(block_index, "").encode())
            await resp.write(make_content_block_stop(block_index).encode())
            block_index += 1
            current_block = None

        async def open_block(btype: str):
            nonlocal current_block, has_text_block
            await close_current_block()
            await resp.write(make_content_block_start(block_index, block_type=btype).encode())
            current_block = btype
            if btype == CHUNK_TEXT:
                has_text_block = True

        async def emit_tool_use(call: Dict):
            nonlocal block_index, current_block
            await close_current_block()
            await resp.write(make_tool_use_block_start(block_index, call["id"], call["name"]).encode())
            await resp.write(make_tool_use_block_delta(
                block_index, json.dumps(call["input"], ensure_ascii=False)
            ).encode())
            await resp.write(make_content_block_stop(block_index).encode())
            block_index += 1

        def finalize_tool_call_chunk(tc_chunk: Dict, *, log_prefix: str = "") -> Optional[Dict]:
            tc_id = tc_chunk.get("id", "")
            if not tc_id:
                return None
            if tc_id in seen_tool_ids:
                log.debug("%sDuplicate tool_call id=%s, skipping", log_prefix, tc_id)
                return None
            merged = _merge_tool_call_chunk(self.pending_tool_calls.get(tc_id), tc_chunk)
            if not _tool_call_is_ready(merged):
                self.pending_tool_calls[tc_id] = merged
                log.info("%sBuffering tool_call id=%s source=%s raw_args_len=%d json_complete=%s "
                         "streaming=%s last=%s partial=%s",
                         log_prefix, tc_id, merged.get("stream_source"),
                         len(merged.get("raw_args", "")), merged.get("json_complete"),
                         merged.get("is_streaming"), merged.get("is_last_message"),
                         merged.get("saw_partial_start"))
                return None
            self.pending_tool_calls.pop(tc_id, None)
            seen_tool_ids.add(tc_id)
            log.info("%sTool call finalized: enum=%d name=%s id=%s raw_args_len=%d source=%s",
                     log_prefix, merged.get("cursor_tool_enum", 0), merged.get("name"),
                     tc_id, len(merged.get("raw_args", "")), merged.get("stream_source"))
            return merged

        pending_proxy_tools = 0
        seen_tool_ids = self.seen_tool_ids
        INITIAL_TIMEOUT = 600.0 if is_thinking_model else 300.0
        chunk_count = 0
        text_chunks = 0
        separator_seen = False
        first_text_logged = False
        thinking_text_buffer: List[str] = []
        thinking_flushed = False
        text_phase_buffer: List[str] = []
        buffering_tool_thinking = False
        buffering_tool_text = False

        while True:
            if pending_proxy_tools > 0:
                timeout = 300.0
            elif has_tool_calls and cc_tool_calls:
                timeout = TOOL_IDLE_TIMEOUT
            elif not received_content:
                timeout = INITIAL_TIMEOUT
            else:
                timeout = 180.0
            msg_type, payload = await self.conn.receive_frame(timeout=timeout)

            if msg_type is None:
                if pending_proxy_tools > 0:
                    log.warning("Bidi receive timeout while %d proxy tools pending — stream may be closed",
                                pending_proxy_tools)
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
                if current_block != CHUNK_TEXT:
                    await open_block(CHUNK_TEXT)
                await resp.write(
                    make_content_block_delta(err_msg, block_index, block_type=CHUNK_TEXT).encode()
                )
                break

            if result is None:
                continue

            rtype, rcontent = result
            chunk_count += 1

            if rtype == "separator":
                separator_seen = True
                if phase == CHUNK_THINKING:
                    log.info("Separator received — switching from thinking to text phase")
                    if thinking_text_buffer:
                        await open_block(CHUNK_THINKING)
                        await resp.write(
                            make_content_block_delta(
                                "".join(thinking_text_buffer), block_index,
                                block_type=CHUNK_THINKING).encode()
                        )
                        thinking_flushed = True
                    phase = CHUNK_TEXT
                continue

            if rtype == "tool_call":
                has_tool_calls = True
                tc = json.loads(rcontent)
                tc_id = tc.get("id", "")
                log.info("Tool call chunk: enum=%d name=%s id=%s json_complete=%s source=%s",
                         tc.get("cursor_tool_enum", 0), tc.get("name"), tc_id,
                         tc.get("json_complete", True), tc.get("stream_source"))

                if thinking_text_buffer and not thinking_flushed:
                    await open_block(CHUNK_THINKING)
                    await resp.write(
                        make_content_block_delta(
                            "".join(thinking_text_buffer), block_index,
                            block_type=CHUNK_THINKING).encode()
                    )
                    thinking_flushed = True

                tc = finalize_tool_call_chunk(tc)
                if not tc:
                    continue

                received_content = True
                tool_enum = tc.get("cursor_tool_enum", 0)

                if self.proxy_executor.can_handle(tool_enum):
                    pending_proxy_tools += 1

                    async def _exec_proxy_tool(tc_inner=tc, enum_inner=tool_enum):
                        nonlocal pending_proxy_tools
                        try:
                            content, is_error = await asyncio.get_event_loop().run_in_executor(
                                None, self.proxy_executor.execute, tc_inner,
                            )
                            frame = encode_tool_result_frame(enum_inner, tc_inner["id"], content, is_error)
                            await self.conn.send_data(frame)
                            log.info("Proxy executed tool %s, sent result (%d bytes)",
                                     tc_inner.get("name"), len(frame))
                        except Exception as e:
                            log.error("Proxy tool %s failed: %s", tc_inner.get("name"), e)
                            try:
                                err_frame = encode_tool_result_frame(
                                    enum_inner, tc_inner["id"],
                                    f"Proxy tool error: {e}", True)
                                await self.conn.send_data(err_frame)
                            except Exception:
                                pass
                        finally:
                            pending_proxy_tools -= 1

                    asyncio.ensure_future(_exec_proxy_tool())
                else:
                    translated = _translate_cursor_tool_to_cc(
                        tc, self.cc_tool_schemas, self.proxy_executor.workspace_root
                    )
                    cc_id = translated["id"]
                    self.tool_call_map[cc_id] = {
                        "cursor_tool_enum": tool_enum,
                        "cursor_tool_call_id": tc["id"],
                        "cursor_name": tc.get("name", ""),
                        "cc_name": translated["name"],
                    }
                    cc_tool_calls.append(translated)
                    drain_deadline = time.monotonic() + 2.0
                    while time.monotonic() < drain_deadline:
                        dt, dp = await self.conn.receive_frame(timeout=0.5)
                        if dt is None:
                            break
                        if dp and len(dp) > 0:
                            try:
                                dr = extract_chunk(dt, dp)
                            except RuntimeError:
                                break
                            if dr and dr[0] == "tool_call":
                                extra_tc = json.loads(dr[1])
                                extra_tc = finalize_tool_call_chunk(extra_tc, log_prefix="drain: ")
                                if not extra_tc:
                                    continue
                                extra_enum = extra_tc.get("cursor_tool_enum", 0)
                                if self.proxy_executor.can_handle(extra_enum):
                                    pending_proxy_tools += 1
                                    async def _drain_exec(tc_i=extra_tc, e_i=extra_enum):
                                        nonlocal pending_proxy_tools
                                        try:
                                            c, ie = await asyncio.get_event_loop().run_in_executor(
                                                None, self.proxy_executor.execute, tc_i)
                                            f = encode_tool_result_frame(e_i, tc_i["id"], c, ie)
                                            await self.conn.send_data(f)
                                        except Exception as e:
                                            log.error("Drain proxy tool %s failed: %s",
                                                      tc_i.get("name"), e)
                                            try:
                                                err_f = encode_tool_result_frame(
                                                    e_i, tc_i["id"],
                                                    f"Proxy tool error: {e}", True)
                                                await self.conn.send_data(err_f)
                                            except Exception:
                                                pass
                                        finally:
                                            pending_proxy_tools -= 1
                                    asyncio.ensure_future(_drain_exec())
                                else:
                                    extra_tr = _translate_cursor_tool_to_cc(
                                        extra_tc, self.cc_tool_schemas,
                                        self.proxy_executor.workspace_root,
                                    )
                                    self.tool_call_map[extra_tr["id"]] = {
                                        "cursor_tool_enum": extra_enum,
                                        "cursor_tool_call_id": extra_tc["id"],
                                        "cursor_name": extra_tc.get("name", ""),
                                        "cc_name": extra_tr["name"],
                                    }
                                    cc_tool_calls.append(extra_tr)
                    break

            if rtype in (CHUNK_TEXT, CHUNK_THINKING):
                received_content = True
                text_chunks += 1
                if not first_text_logged:
                    first_text_logged = True
                    log.info("First text chunk (phase=%s): %.200s", phase, rcontent)
                if "tool_use" in rcontent or '"name":' in rcontent:
                    log.warning("Text chunk (phase=%s) may contain embedded tool call: %.300s",
                                phase, rcontent)
                target_phase = phase
                if target_phase == CHUNK_THINKING:
                    thinking_text_buffer.append(rcontent)
                    recent_thinking = "".join(thinking_text_buffer)[-512:]
                    if not buffering_tool_thinking and _looks_like_embedded_tool_fragment(recent_thinking):
                        buffering_tool_thinking = True
                        log.info("Buffering thinking text (embedded tool call detected)")
                else:
                    text_phase_buffer.append(rcontent)
                    recent_text = "".join(text_phase_buffer)[-512:]
                    if not buffering_tool_text and _looks_like_embedded_tool_fragment(recent_text):
                        buffering_tool_text = True
                        log.info("Buffering text output (embedded tool call detected)")
                    if not buffering_tool_text:
                        if target_phase != current_block:
                            await open_block(target_phase)
                        await resp.write(
                            make_content_block_delta(rcontent, block_index,
                                                     block_type=target_phase).encode()
                        )

        if self._sse_keepalive_task and not self._sse_keepalive_task.done():
            self._sse_keepalive_task.cancel()
            self._sse_keepalive_task = None

        if self.pending_tool_calls:
            pending_summary = []
            ready_pending = []
            for pending_id, pending_tc in list(self.pending_tool_calls.items()):
                if _tool_call_is_ready(pending_tc):
                    ready_pending.append(pending_tc)
                    self.pending_tool_calls.pop(pending_id, None)
                    seen_tool_ids.add(pending_id)
                else:
                    pending_summary.append({
                        "id": pending_id,
                        "name": pending_tc.get("name", ""),
                        "source": pending_tc.get("stream_source", ""),
                        "json_complete": pending_tc.get("json_complete"),
                        "input_keys": sorted((pending_tc.get("input") or {}).keys()),
                        "raw_args_len": len(pending_tc.get("raw_args", "")),
                    })
            for pending_tc in ready_pending:
                tool_enum = pending_tc.get("cursor_tool_enum", 0)
                if self.proxy_executor.can_handle(tool_enum):
                    pending_proxy_tools += 1

                    async def _late_exec(tc_inner=pending_tc, enum_inner=tool_enum):
                        nonlocal pending_proxy_tools
                        try:
                            content, is_error = await asyncio.get_event_loop().run_in_executor(
                                None, self.proxy_executor.execute, tc_inner,
                            )
                            frame = encode_tool_result_frame(enum_inner, tc_inner["id"], content, is_error)
                            await self.conn.send_data(frame)
                            log.info("Late proxy tool %s executed after stream close", tc_inner.get("name"))
                        except Exception as e:
                            log.error("Late proxy tool %s failed: %s", tc_inner.get("name"), e)
                        finally:
                            pending_proxy_tools -= 1

                    asyncio.ensure_future(_late_exec())
                else:
                    translated = _translate_cursor_tool_to_cc(
                        pending_tc, self.cc_tool_schemas, self.proxy_executor.workspace_root
                    )
                    self.tool_call_map[translated["id"]] = {
                        "cursor_tool_enum": tool_enum,
                        "cursor_tool_call_id": pending_tc["id"],
                        "cursor_name": pending_tc.get("name", ""),
                        "cc_name": translated["name"],
                    }
                    cc_tool_calls.append(translated)
            if ready_pending:
                log.warning("Recovered %d buffered tool calls at stream end", len(ready_pending))
        if self.pending_tool_calls:
            log.warning("Stream ended with %d incomplete tool calls still pending: %s",
                        len(self.pending_tool_calls), pending_summary)
            self.pending_tool_calls.clear()

        if pending_proxy_tools > 0:
            log.info("Waiting for %d pending proxy tools to complete...", pending_proxy_tools)
            wait_start = time.monotonic()
            while pending_proxy_tools > 0 and (time.monotonic() - wait_start) < 120.0:
                await asyncio.sleep(0.2)
            if pending_proxy_tools > 0:
                log.warning("Timed out waiting for %d proxy tools", pending_proxy_tools)

        # --- Flush unflushed thinking buffer ---
        # If separator was never received, thinking text was never sent.
        # Treat it as visible text output (the backend skipped the separator).
        thinking_reclassified = False
        if thinking_text_buffer and not thinking_flushed:
            if not separator_seen:
                log.warning("No separator received — reclassifying %d thinking chunks as text",
                            len(thinking_text_buffer))
                text_phase_buffer = thinking_text_buffer + text_phase_buffer
                thinking_text_buffer = []
                thinking_reclassified = True
            else:
                await open_block(CHUNK_THINKING)
                await resp.write(
                    make_content_block_delta(
                        "".join(thinking_text_buffer), block_index,
                        block_type=CHUNK_THINKING).encode()
                )

        # --- Flush buffered content / parse embedded tool calls ---
        if not cc_tool_calls:
            for buf_type, buf_data, was_buffered in [
                (CHUNK_TEXT, text_phase_buffer, buffering_tool_text or thinking_reclassified),
                (CHUNK_THINKING, thinking_text_buffer, buffering_tool_thinking),
            ]:
                if not buf_data:
                    continue
                accumulated = "".join(buf_data)
                embedded = _parse_embedded_tool_calls(accumulated)
                if embedded:
                    log.info("Parsed %d embedded tool calls from %s buffer (%d chars, buffered=%s)",
                             len(embedded), buf_type, len(accumulated), was_buffered)
                    cc_tool_calls.extend(embedded)
                    break
                elif was_buffered and accumulated.strip():
                    await open_block(buf_type)
                    await resp.write(
                        make_content_block_delta(accumulated, block_index,
                                                 block_type=buf_type).encode()
                    )
        else:
            if buffering_tool_text and text_phase_buffer:
                accumulated = "".join(text_phase_buffer)
                if accumulated.strip():
                    await open_block(CHUNK_TEXT)
                    await resp.write(
                        make_content_block_delta(accumulated, block_index,
                                                 block_type=CHUNK_TEXT).encode()
                    )

        for tc in cc_tool_calls:
            await emit_tool_use(tc)
            log.info("Forwarded tool_use to CC: id=%s name=%s", tc["id"], tc["name"])

        await close_current_block()
        if not has_text_block and not cc_tool_calls and received_content:
            await resp.write(make_content_block_start(block_index, block_type="text").encode())
            await resp.write(make_content_block_stop(block_index).encode())

        stop_reason = "tool_use" if cc_tool_calls else "end_turn"
        log.info("Bidi loop done: stop_reason=%s cc_tools=%d received_content=%s "
                 "chunks=%d text_chunks=%d separator=%s phase=%s",
                 stop_reason, len(cc_tool_calls), received_content,
                 chunk_count, text_chunks, separator_seen, phase)

        if stop_reason == "tool_use":
            self.start_keepalive()
        else:
            self.stop_keepalive()

        return stop_reason, received_content

    async def close(self):
        if not self._closed:
            self._closed = True
            self.stop_keepalive()
            if self._sse_keepalive_task and not self._sse_keepalive_task.done():
                self._sse_keepalive_task.cancel()
                self._sse_keepalive_task = None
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
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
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


def make_signature_delta(index: int = 0, signature: str = "") -> str:
    return sse_event("content_block_delta", {
        "type": "content_block_delta", "index": index,
        "delta": {"type": "signature_delta", "signature": signature},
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
            if s._closed or s.conn.reader is None:
                state.active_sessions.pop(sid, None)
                if not s._closed:
                    await s.close()
                continue
            for tr in tool_results:
                if tr.get("tool_use_id", "") in s.tool_call_map:
                    session = s
                    session_id = sid
                    break
            if session:
                break

    is_continuation = session is not None

    # --- Evict stale sessions (skip the one we're about to use) ---
    now = time.time()
    for sid in [k for k, v in state.active_sessions.items()
                if k != session_id and (v._closed or (now - v.created_at > SESSION_TIMEOUT))]:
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

    old_tool_call_map: Optional[Dict] = None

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
        except Exception as e:
            log.warning("Pump drain failed before continuation: %s", e)
            session.conn._stream_ended = True

        if session.conn._stream_ended:
            log.warning("Bidi stream closed by server before continuation; "
                        "falling back to fresh connection")
            old_tool_call_map = dict(session.tool_call_map)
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
                old_tool_call_map = dict(session.tool_call_map)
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
        if old_tool_call_map:
            session.tool_call_map = old_tool_call_map
            log.info("Transferred %d tool_call mappings to new session", len(old_tool_call_map))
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
    except (ConnectionResetError, ConnectionError, OSError) as e:
        log.warning("Client disconnected: %s", e)
        await session.close()
        state.active_sessions.pop(session_id, None)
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
        retry_tool_map = dict(session.tool_call_map)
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
        if retry_tool_map:
            session.tool_call_map = retry_tool_map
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
        except (ConnectionResetError, ConnectionError, OSError) as e:
            log.warning("Client disconnected during retry: %s", e)
            await session.close()
            state.active_sessions.pop(session_id, None)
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
    except (ConnectionResetError, ConnectionError, OSError):
        pass

    if stop_reason == "end_turn" or (stop_reason == "tool_use" and not session.tool_call_map):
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
    signature_parts = []
    tool_uses = []
    tool_input_buffers: Dict[int, List[str]] = {}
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
                if dtype == "content_block_start":
                    cb = d.get("content_block", {})
                    if cb.get("type") == "tool_use":
                        idx = len(tool_uses)
                        tool_uses.append({"id": cb["id"], "name": cb["name"], "input": {}})
                        tool_input_buffers[idx] = []
                elif dtype == "content_block_delta":
                    delta = d.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text_parts.append(delta.get("text", ""))
                    elif delta.get("type") == "thinking_delta":
                        thinking_parts.append(delta.get("thinking", ""))
                    elif delta.get("type") == "signature_delta":
                        signature_parts.append(delta.get("signature", ""))
                    elif delta.get("type") == "input_json_delta" and tool_uses:
                        idx = len(tool_uses) - 1
                        tool_input_buffers.setdefault(idx, []).append(
                            delta.get("partial_json", ""))
                elif dtype == "content_block_stop":
                    idx = len(tool_uses) - 1
                    if idx >= 0 and idx in tool_input_buffers:
                        combined = "".join(tool_input_buffers[idx])
                        if combined:
                            try:
                                tool_uses[idx]["input"] = json.loads(combined)
                            except (json.JSONDecodeError, TypeError):
                                log.warning("Non-stream: failed to parse tool input: %.200s",
                                            combined)
                        del tool_input_buffers[idx]

    content_blocks: List[Dict] = []
    if thinking_parts:
        content_blocks.append({
            "type": "thinking",
            "thinking": "".join(thinking_parts),
            "signature": "".join(signature_parts),
        })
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
