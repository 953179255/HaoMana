#!/usr/bin/env python3
"""CPU-only acceptance test for the Rust haomana-server.

Uses the mock engine (no GPU, no model): exercises /health, /v1/models,
non-stream and SSE chat, client-disconnect cancel, and engine crash recovery.
Mirrors the checks the three real acceptance scripts perform.

Run: python engine/scripts/cpu_smoke.py [--port 8899]
"""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_ROOT = HERE.parent
TARGET = ENGINE_ROOT / "target" / "debug"
SERVER = TARGET / "haomana-server.exe"
MOCK = TARGET / "examples" / "mock_engine.exe"


def wait_health(port: int, timeout: float = 15.0) -> dict:
    t0 = time.perf_counter()
    last = None
    while time.perf_counter() - t0 < timeout:
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            c.request("GET", "/health")
            r = c.getresponse()
            body = r.read()
            c.close()
            if r.status == 200:
                return json.loads(body)
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(0.2)
    raise SystemExit(f"server not healthy: {last}")


def wait_until(port: int, pred, timeout: float = 15.0) -> dict:
    t0 = time.perf_counter()
    last = {}
    while time.perf_counter() - t0 < timeout:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        c.request("GET", "/health")
        r = c.getresponse()
        last = json.loads(r.read())
        c.close()
        if pred(last):
            return last
        time.sleep(0.1)
    raise SystemExit(f"condition not met; last health={last}")


def post_json(port: int, body: dict) -> tuple[int, dict]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, json.loads(raw)


def post_stream(port: int, body: dict, timeout: float = 30.0) -> dict:
    payload = json.dumps({**body, "stream": True}).encode()
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
        + payload
    )
    buf = b""
    chunks: list[tuple[float, str]] = []
    seen_done = False
    error = None
    finish = None
    content_type = ""
    t0 = time.perf_counter()
    while True:
        try:
            data = sock.recv(4096)
        except socket.timeout:
            break
        if not data:
            break
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if line.lower().startswith(b"content-type:"):
                content_type = line.decode(errors="replace")
            if not line.startswith(b"data:"):
                continue
            body_s = line[5:].strip().decode("utf-8", errors="replace")
            if body_s == "[DONE]":
                seen_done = True
                continue
            try:
                obj = json.loads(body_s)
            except ValueError:
                continue
            if "error" in obj:
                error = obj["error"]
                continue
            ch = obj["choices"][0]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                chunks.append((time.perf_counter() - t0, delta["content"]))
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    sock.close()
    return {
        "chunks": chunks, "seen_done": seen_done, "error": error, "finish": finish,
        "content_type": content_type,
        "text": "".join(c[1] for c in chunks),
        "spread": (chunks[-1][0] - chunks[0][0]) if len(chunks) > 1 else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8899)
    args = ap.parse_args()
    port = args.port
    failures: list[str] = []
    if not SERVER.exists() or not MOCK.exists():
        raise SystemExit(f"build first (engine/build.bat build): missing {SERVER if not SERVER.exists() else MOCK}")

    srv = subprocess.Popen(
        [str(SERVER), "--port", str(port), "--exe", str(MOCK), "--model", "mock-model",
         "--backend", "worker", "--preload"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    try:
        h = wait_health(port)
        print(f"[ok] server healthy: {h['status']} backend={h['backend']}")
        if "model_resident" not in h or "engine_restarts" not in h:
            failures.append("health fields")
        h = wait_until(port, lambda x: x.get("model_resident"))
        print(f"[ok] model resident, restarts={h['engine_restarts']}")

        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/v1/models")
        r = c.getresponse()
        models = json.loads(r.read())
        c.close()
        ids = [m.get("id") for m in models.get("data", [])]
        print(f"[{'ok' if r.status == 200 and ids == ['mock-model'] else 'FAIL'}] /v1/models -> {ids}")
        if ids != ["mock-model"]:
            failures.append("/v1/models")

        body = {"model": "mock-model", "messages": [{"role": "user", "content": "讲个笑话"}],
                "max_tokens": 8, "temperature": 0.0, "stream": False}
        t0 = time.perf_counter()
        code, obj = post_json(port, body)
        msg = obj["choices"][0]["message"]["content"]
        print(f"[{'ok' if code == 200 and msg else 'FAIL'}] non-stream -> {code}, {(time.perf_counter()-t0)*1000:.0f} ms, {msg!r}")
        if not (code == 200 and msg):
            failures.append("non-stream")
        if obj["choices"][0]["finish_reason"] != "stop":
            failures.append("non-stream finish")

        s = post_stream(port, body)
        print(f"[{'ok' if s['seen_done'] and len(s['chunks']) >= 2 and s['spread'] > 0.05 else 'FAIL'}] "
              f"stream: {len(s['chunks'])} chunks, spread {s['spread']*1000:.0f} ms, done={s['seen_done']}, finish={s['finish']}, ct={s['content_type']!r}")
        if not s["seen_done"] or len(s["chunks"]) < 2 or s["spread"] < 0.05:
            failures.append("stream")

        # Cancel: read a few chunks, close the socket, the engine should abort at a token boundary.
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        payload = json.dumps({**body, "max_tokens": 48, "stream": True}).encode()
        sock.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode() + payload
        )
        got = 0
        buf = b""
        t0 = time.perf_counter()
        while got < 3 and time.perf_counter() - t0 < 5:
            data = sock.recv(4096)
            if not data:
                break
            buf += data
            got = buf.count(b"content")
        sock.close()
        time.sleep(0.3)
        h = wait_health(port)
        body2 = {**body, "max_tokens": 4}
        code, obj2 = post_json(port, body2)
        ok = code == 200 and bool(obj2["choices"][0]["message"]["content"]) and h.get("model_resident")
        print(f"[{'ok' if ok else 'FAIL'}] after cancel: resident={h.get('model_resident')}, next req -> {code}")
        if not ok:
            failures.append("cancel")

        # Crash recovery: kill the engine process while a request is in flight.
        payload = json.dumps({**body, "max_tokens": 48, "stream": True}).encode()
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        sock.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode() + payload
        )
        t_c = time.perf_counter()
        buf = b""
        while buf.count(b"content") < 2 and time.perf_counter() - t_c < 5:
            data = sock.recv(4096)
            if not data:
                break
            buf += data
        subprocess.run(["taskkill", "/F", "/IM", "mock_engine.exe"], capture_output=True)
        deadline = time.time() + 5
        tail = b""
        while time.time() < deadline and b"[DONE]" not in tail:
            try:
                data = sock.recv(4096)
            except socket.timeout:
                break
            if not data:
                break
            tail += data
        sock.close()
        err_pos = tail.find(b'"error"')
        done_pos = tail.find(b"[DONE]")
        crash_s = time.perf_counter() - t_c
        h1 = wait_until(port, lambda x: not x.get("model_resident"), 5)
        r1 = h1.get("engine_restarts")
        ok = err_pos >= 0 and done_pos >= 0 and err_pos < done_pos
        print(f"[{'ok' if ok else 'FAIL'}] crash: error_frame={err_pos >= 0} done={done_pos >= 0} "
              f"error_before_done={ok} (~{crash_s:.1f}s) | resident={h1.get('model_resident')} restarts={r1}")
        if not ok:
            failures.append("crash frame")

        code, obj3 = post_json(port, {**body, "max_tokens": 4})
        h2 = wait_until(port, lambda x: x.get("model_resident"), 10)
        ok = code == 200 and bool(obj3["choices"][0]["message"]["content"]) and h2["engine_restarts"] > r1
        print(f"[{'ok' if ok else 'FAIL'}] after crash: next req -> {code}, restarts <{r1} -> {h2['engine_restarts']}>")
        if not ok:
            failures.append("crash restart")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
        subprocess.run(["taskkill", "/F", "/IM", "mock_engine.exe"], capture_output=True)

    if failures:
        print("FAIL:", failures)
        return 1
    print("ALL CPU SMOKE CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
