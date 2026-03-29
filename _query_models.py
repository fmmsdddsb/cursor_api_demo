#!/usr/bin/env python3
"""Quick script to query Cursor backend for available model names."""
import asyncio, httpx, uuid, sys, time, hashlib, re, platform
from cursor_auth_reader import CursorAuthReader

auth = CursorAuthReader()
token = auth.get_bearer_token()
if '::' in token:
    token = token.split('::')[1]

session_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, token))
client_key = hashlib.sha256(token.encode()).hexdigest()

import sqlite3
db_path = auth.storage_path
machine_id = None
try:
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("SELECT value FROM ItemTable WHERE key = 'storage.serviceMachineId'")
    row = cur.fetchone()
    conn.close()
    if row:
        val = row[0]
        machine_id = val.decode('utf-8') if isinstance(val, bytes) else val
except Exception:
    pass

ts = int(time.time() * 1000 // 1_000_000)
ba = bytearray([(ts >> 40) & 255, (ts >> 32) & 255, (ts >> 24) & 255,
                (ts >> 16) & 255, (ts >> 8) & 255, ts & 255])
t = 165
for i in range(len(ba)):
    ba[i] = ((ba[i] ^ t) + (i % 256)) & 255
    t = ba[i]
alpha = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_'
enc = ''
for i in range(0, len(ba), 3):
    a = ba[i]; b = ba[i+1] if i+1 < len(ba) else 0; c = ba[i+2] if i+2 < len(ba) else 0
    enc += alpha[a >> 2]
    enc += alpha[((a & 3) << 4) | (b >> 4)]
    if i+1 < len(ba): enc += alpha[((b & 15) << 2) | (c >> 6)]
    if i+2 < len(ba): enc += alpha[c & 63]
checksum = f'{enc}{machine_id}'

headers = {
    'authorization': f'Bearer {token}',
    'connect-protocol-version': '1',
    'content-type': 'application/proto',
    'user-agent': 'connect-es/1.6.1',
    'x-amzn-trace-id': f'Root={uuid.uuid4()}',
    'x-client-key': client_key,
    'x-cursor-checksum': checksum,
    'x-cursor-client-version': '2.3.41',
    'x-cursor-client-type': 'ide',
    'x-cursor-client-os': sys.platform,
    'x-cursor-client-arch': platform.machine(),
    'x-cursor-client-device-type': 'desktop',
    'x-cursor-timezone': 'Asia/Shanghai',
    'x-ghost-mode': 'true',
    'x-request-id': str(uuid.uuid4()),
    'x-session-id': session_id,
    'Host': 'api2.cursor.sh',
}

async def main():
    url = 'https://api2.cursor.sh/aiserver.v1.AiService/AvailableModels'
    async with httpx.AsyncClient(http2=False, timeout=15.0) as client:
        resp = await client.post(url, headers=headers, content=b'')
        print(f'Status: {resp.status_code}')
        data = resp.content
        print(f'Response length: {len(data)} bytes')
        text = data.decode('latin-1')
        # Extract all model-like strings
        found = re.findall(r'[a-z][\w.-]{4,50}', text)
        models = sorted(set(
            s for s in found
            if any(k in s.lower() for k in [
                'claude', 'gpt', 'gemini', 'grok', 'composer',
                'codex', 'sonnet', 'opus', 'haiku', 'kimi'
            ])
        ))
        # Filter to only clean model names (no garbage bytes)
        clean = [m for m in models if all(c.isascii() for c in m)]
        print(f'\nFound {len(clean)} model-like strings:')
        for m in clean:
            sys.stdout.buffer.write(f'  {m}\n'.encode('utf-8'))

asyncio.run(main())
