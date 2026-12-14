#!/usr/bin/env python3
"""P3: engine crash handling and automatic restart.

The failure that matters is not "the engine eventually dies" - it is what the
caller sees while it dies, and whether the next caller is served at all. So this
test kills the engine in the middle of a stream and checks four things:

  1. The in-flight client gets a clear error, fast. Not a hang, not a truncated
     answer that looks complete.
  2. /health stops claiming the model is resident (otherwise a product layer
     would route work to a dead engine).
  3. The very next request brings the engine back and is answered correctly.
  4. The restart is observable (engine_restarts counter), so this is not silent.

Preflight refuses to run if an Aila.exe is already alive, because the kill step
addresses the image by name and must not touch somebody else's engine.

Usage
  python scripts/test_crash_recovery.py
"""

from __future__ import annotations

import argparse
import http.client
import os
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = sys.executable or "python"
ENGINE_IMAGE = os.environ.get("HAOMANA_ENGINE_IMAGE", "Aila.exe")


def get_json(host: str, port: int, path: str) -> dict:
    conn = http.client.HTTPConnection(host, port, timeout=30)
    conn.request("GET", path)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return json.loads(raw or b"{}")


def wait_for(host: str, port: int, predicate, timeout_s: float, label: str,
             keep_checking=lambda h: False) -> tuple[float, dict]:
    t0 = time.perf_counter()
    last: dict = {}
    while time.perf_counter() - t0 < timeout_s:
        try:
            last = get_json(host, port, "/health")
            if predicate(last):
                return (time.perf_counter() - t0) * 1000.0, last
        except (ConnectionError, OSError, ValueError):
            pass
        time.sleep(0.4)
    raise SystemExit(f"timed out waiting for {label}; last health = {last}")


def engine_pids() -> list[int]:
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {ENGINE_IMAGE}", "/FO", "CSV", "/NH"],
                         capture_output=True, errors="replace")
    raw = out.stdout or ""
    # Passing errors= (without text=) still puts subprocess in text mode, so this
    # is normally a str; accept bytes too rather than depend on that detail.
    text = raw if isinstance(raw, str) else raw.decode("utf-8", errors="replace")
    pids = []
    for line in text.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) >= 2 and parts[0].lower() == ENGINE_IMAGE.lower():
            try:
                pids.append(int(parts[1]))
            except ValueError:
                pass
    return pids


def kill_engine() -> int:
    before = engine_pids()
    if not before:
        return 0
    subprocess.run(["taskkill", "/F", "/T", "/PID", *[str(p) for p in before]],
                   capture_output=True, errors="replace")
    return len(before)


def chat(host: str, port: int, messages: list[dict], max_tokens: int) -> dict:
    body = json.dumps({"model": "qwen4", "messages": messages, "max_tokens": max_tokens,
                       "temperature": 0.0, "stream": True}, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=300)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=body,
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    text, first = [], None
    while True:
        line = resp.readline()
        if not line:
            break
        raw = line.decode("utf-8", errors="replace").strip()
        if not raw.startswith("data:"):
            continue
        data = raw[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        delta = ((obj.get("choices") or [{}])[0].get("delta") or {})
        if delta.get("content"):
            if first is None:
                first = (time.perf_counter() - t0) * 1000.0
            text.append(delta["content"])
    conn.close()
    return {"text": "".join(text), "ttft_ms": first or 0.0,
            "total_ms": (time.perf_counter() - t0) * 1000.0}


def stream_until_killed(host: str, port: int, messages: list[dict], max_tokens: int,
                        chunks_before_kill: int = 3) -> dict:
    """Open a stream, read a few chunks, kill the engine, then watch how it ends."""
    body = json.dumps({"model": "qwen4", "messages": messages, "max_tokens": max_tokens,
                       "temperature": 0.0, "stream": True}, ensure_ascii=False).encode("utf-8")
    head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n").encode("utf-8")
    sock = socket.create_connection((host, port), timeout=60)
    sock.sendall(head + body)

    buf = b""
    while buf.count(b"data:") < chunks_before_kill:
        piece = sock.recv(8192)
        if not piece:
            break
        buf += piece
    chunks_before = buf.count(b"data:")
    killed = kill_engine()
    t_kill = time.perf_counter()

    # Everything after the kill: how long until the server wraps this request up,
    # and what does it say? Stop at the terminating frame rather than waiting for
    # EOF - an HTTP/1.1 connection may stay open, which would make a prompt answer
    # look like a 30 s hang.
    sock.settimeout(30)
    ended_after_ms = None
    while True:
        if b"[DONE]" in buf or b'"error"' in buf:
            ended_after_ms = (time.perf_counter() - t_kill) * 1000.0
            break
        try:
            piece = sock.recv(8192)
        except socket.timeout:
            ended_after_ms = (time.perf_counter() - t_kill) * 1000.0
            break
        if not piece:
            ended_after_ms = (time.perf_counter() - t_kill) * 1000.0
            break
        buf += piece
    sock.close()

    tail = buf[buf.rfind(b"data:"):] if b"data:" in buf else b""
    err_pos = buf.find(b'"error"')
    done_pos = buf.find(b"[DONE]")
    return {
        "chunks_before": chunks_before,
        "killed": killed,
        "ended_after_ms": ended_after_ms or 0.0,
        "error_frame": err_pos >= 0,
        "done_frame": done_pos >= 0,
        "error_before_done": 0 <= err_pos < done_pos if done_pos >= 0 else err_pos >= 0,
        "tail": tail[:200].decode("utf-8", errors="replace"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8803)
    ap.add_argument("--boot-timeout", type=float, default=240.0)
    args = ap.parse_args()

    preexisting = engine_pids()
    if preexisting:
        print(f"REFUSING: {ENGINE_IMAGE} already running (pids {preexisting}). "
              f"Close it first - this test kills the engine by image name.")
        return 2

    log_dir = Path(tempfile.mkdtemp(prefix="haomana-crash-"))
    log_path = log_dir / "server.log"
    log = log_path.open("w", encoding="utf-8", errors="replace")
    srv = subprocess.Popen(
        [PY, str(HERE / "api_server.py"), "--host", args.host, "--port", str(args.port),
         "--backend", "worker", "--preload"],
        cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, text=True,
    )
    failures: list[str] = []
    try:
        _, h0 = wait_for(args.host, args.port, lambda h: h.get("model_resident"),
                         args.boot_timeout, "first load")
        print(f"[ok] engine up, resident=True, restarts={h0.get('engine_restarts')}")
        # Aila.exe spawns an --ffi-worker child of itself; knowing how many
        # processes exist makes the kill count below interpretable.
        live = engine_pids()
        print(f"     engine processes alive: {len(live)} {live}")

        print("\n[..] opening a long stream and killing the engine mid-answer")
        r = stream_until_killed(args.host, args.port,
                                [{"role": "user",
                                  "content": "请详细解释推理引擎的工作原理，写满一千字不要停。"}],
                                max_tokens=600)
        print(f"     {r['chunks_before']} chunks received, then killed {r['killed']} process(es)")
        print(f"     server terminated the stream {r['ended_after_ms']:.0f} ms after the kill")
        print(f"     error frame: {r['error_frame']}  [DONE]: {r['done_frame']}  "
              f"error before done: {r['error_before_done']}")
        print(f"     tail: {r['tail'][:120]!r}")

        if r["ended_after_ms"] > 8000:
            failures.append(f"stream took {r['ended_after_ms']:.0f} ms to terminate after the kill")
        if not r["error_frame"]:
            failures.append("client got no error frame - a truncated answer looks like a normal one")
        if not r["error_before_done"]:
            failures.append("error frame arrived after [DONE]")

        time.sleep(0.5)
        h1 = get_json(args.host, args.port, "/health")
        print(f"\n[{'ok' if not h1.get('model_resident') else 'FAIL'}] health after crash: "
              f"resident={h1.get('model_resident')} restarts={h1.get('engine_restarts')}")
        if h1.get("model_resident"):
            failures.append("health still reports resident after the engine died")

        print("\n[..] next request must bring the engine back")
        t0 = time.perf_counter()
        probe = chat(args.host, args.port,
                     [{"role": "user", "content": "只回答两个字：收到"}], 16)
        wall = (time.perf_counter() - t0) * 1000.0
        print(f"     answered in {wall:.0f} ms (reload included), "
              f"first chunk {probe['ttft_ms']:.0f} ms, text={probe['text'][:20]!r}")
        if not probe["text"].strip():
            failures.append("post-crash request returned nothing")

        h2 = get_json(args.host, args.port, "/health")
        print(f"[{'ok' if h2.get('model_resident') else 'FAIL'}] health after restart: "
              f"resident={h2.get('model_resident')} restarts={h2.get('engine_restarts')}")
        if not h2.get("model_resident"):
            failures.append("engine did not come back after the crash")
        if h2.get("engine_restarts") == h1.get("engine_restarts"):
            failures.append("restart counter did not move - restart was not observed")

        print("\nRESULT:", "PASS" if not failures else "FAIL -> " + "; ".join(failures))
        return 0 if not failures else 1
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
        text = log_path.read_text(encoding="utf-8", errors="replace")
        marks = [ln for ln in text.splitlines() if "[cancel" in ln or "Traceback" in ln]
        print(f"\nserver log: {log_path}")
        print(f"  notable lines: {len(marks)}")
        for ln in marks[:5]:
            print("   ", ln[:140])
        leftover = engine_pids()
        if leftover:
            print(f"  cleaning up engine pids {leftover}")
            subprocess.run(["taskkill", "/F", "/T", "/PID", *[str(p) for p in leftover]],
                           capture_output=True, errors="replace")


if __name__ == "__main__":
    sys.exit(main())
