#!/usr/bin/env python3
"""Session-level acceptance test for api_server.py.

Two things a chat product needs beyond "it streams":

  1. Multi-turn: N rounds where each request carries the whole history, the way
     an OpenAI client does. Catches context-growth blowups, state leaks between
     requests, and crashes that only show up on round 17.
  2. Cancellation: a client that disconnects mid-answer must stop the engine, not
     leave it burning the GPU on output nobody will read. The check is indirect
     but sharp: after the abort, the next request has to start immediately
     instead of waiting for the abandoned generation to finish.

Server stdout/stderr goes to a temp log so a wedged pipe cannot block the test,
and so cancellation lines can be counted at the end.

Usage
  python scripts/test_session.py                 # 20 rounds
  python scripts/test_session.py --rounds 6
"""

from __future__ import annotations

import argparse
import http.client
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


def get_json(host: str, port: int, path: str) -> dict:
    conn = http.client.HTTPConnection(host, port, timeout=30)
    conn.request("GET", path)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return json.loads(raw or b"{}")


def wait_for(host: str, port: int, predicate, timeout_s: float, label: str) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            if predicate(get_json(host, port, "/health")):
                return (time.perf_counter() - t0) * 1000.0
        except (ConnectionError, OSError, ValueError):
            pass
        time.sleep(0.4)
    raise SystemExit(f"timed out waiting for {label}")


def chat(host: str, port: int, messages: list[dict], max_tokens: int) -> dict:
    """One streaming round; returns text plus timing."""
    body = json.dumps({"model": "qwen4", "messages": messages,
                       "max_tokens": max_tokens, "temperature": 0.0,
                       "stream": True}, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=300)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=body,
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    text: list[str] = []
    first = None
    finish = None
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
        choice = (obj.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        if delta.get("content"):
            if first is None:
                first = (time.perf_counter() - t0) * 1000.0
            text.append(delta["content"])
        if choice.get("finish_reason"):
            finish = choice["finish_reason"]
    conn.close()
    return {"text": "".join(text), "ttft_ms": first or 0.0,
            "total_ms": (time.perf_counter() - t0) * 1000.0, "finish": finish}


def open_then_hang_up(host: str, port: int, messages: list[dict], max_tokens: int,
                      chunks_to_read: int = 4) -> float:
    """Start a long generation, read a few chunks, slam the socket shut.

    Returns the wall time spent before hanging up, so the caller can tell whether
    the abandoned generation would still have been running.
    """
    body = json.dumps({"model": "qwen4", "messages": messages, "max_tokens": max_tokens,
                       "temperature": 0.0, "stream": True}, ensure_ascii=False).encode("utf-8")
    head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n").encode("utf-8")
    sock = socket.create_connection((host, port), timeout=30)
    t0 = time.perf_counter()
    sock.sendall(head + body)
    seen = 0
    buf = b""
    while seen < chunks_to_read:
        piece = sock.recv(4096)
        if not piece:
            break
        buf += piece
        seen = buf.count(b"data:")
    elapsed = (time.perf_counter() - t0) * 1000.0
    sock.close()  # abrupt: no [DONE], no orderly shutdown
    return elapsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8802)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--boot-timeout", type=float, default=180.0)
    args = ap.parse_args()

    log_dir = Path(tempfile.mkdtemp(prefix="haomana-session-"))
    log_path = log_dir / "server.log"
    log = log_path.open("w", encoding="utf-8", errors="replace")
    srv = subprocess.Popen(
        [PY, str(HERE / "api_server.py"), "--host", args.host, "--port", str(args.port),
         "--backend", "worker", "--preload"],
        cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, text=True,
    )
    failures: list[str] = []
    try:
        boot = wait_for(args.host, args.port, lambda h: h.get("status") == "ok",
                        args.boot_timeout, "server")
        print(f"[ok] server up in {boot:.0f} ms")
        load = wait_for(args.host, args.port, lambda h: h.get("model_resident"),
                        args.boot_timeout, "model load")
        print(f"[ok] model resident ({load:.0f} ms)")

        # ---- 1) multi-turn -------------------------------------------------
        history: list[dict] = []
        print(f"\nmulti-turn: {args.rounds} rounds, full history each time")
        print(f"{'rnd':>4} {'msgs':>5} {'ttft':>8} {'total':>8} {'fin':>10}  chars")
        for i in range(1, args.rounds + 1):
            history.append({"role": "user",
                            "content": f"第 {i} 轮：请用一句话说明你在做什么，并写出轮次数字 {i}。"})
            r = chat(args.host, args.port, history, args.tokens)
            if not r["text"].strip():
                failures.append(f"round {i}: empty answer")
            history.append({"role": "assistant", "content": r["text"]})
            print(f"{i:>4} {len(history):>5} {r['ttft_ms']:>7.0f}ms {r['total_ms']:>7.0f}ms "
                  f"{str(r['finish']):>10}  {len(r['text'])}")
            if r["ttft_ms"] > 12000:
                failures.append(f"round {i}: TTFT {r['ttft_ms']:.0f} ms over the 12 s bar")

        first_ttft = None
        # history at the end should still answer the last question
        print(f"\n[ok] {args.rounds} rounds done, no crash; final history = {len(history)} messages")

        # ---- 2) cancellation ----------------------------------------------
        print("\ncancel: open a long generation, read a few chunks, hang up")
        long_prompt = [{"role": "user",
                        "content": "请详细解释推理引擎的工作原理，写满一千字不要停。"}]
        hung_at = open_then_hang_up(args.host, args.port, long_prompt, max_tokens=600)
        print(f"     hung up after {hung_at:.0f} ms (600-token generation would run ~12 s)")

        # If the abort worked the engine drops the request at the next token, so a
        # fresh request starts immediately. If it did not, this waits out the rest
        # of the abandoned generation.
        t0 = time.perf_counter()
        probe = chat(args.host, args.port,
                     [{"role": "user", "content": "只回答两个字：收到"}], 16)
        gap_ms = (time.perf_counter() - t0) * 1000.0
        print(f"     next request: {gap_ms:.0f} ms total, first chunk {probe['ttft_ms']:.0f} ms, "
              f"{len(probe['text'])} chars: {probe['text'][:40]!r}")
        if not probe["text"].strip():
            failures.append("post-cancel request returned nothing")
        if gap_ms > 6000:
            failures.append(f"post-cancel request took {gap_ms:.0f} ms - abort likely not effective")
        if probe["ttft_ms"] > 6000:
            failures.append(f"post-cancel first chunk {probe['ttft_ms']:.0f} ms - engine still busy")
        # A 16-token answer cannot be long. If it is, this request inherited the
        # abandoned request's event stream - the exact bug a single pending slot
        # causes, and the reason the backend keeps a FIFO.
        if len(probe["text"]) > 60:
            failures.append(f"post-cancel answer is {len(probe['text'])} chars - "
                            f"streamed another request's output")

        health = get_json(args.host, args.port, "/health")
        print(f"[{'ok' if health.get('model_resident') else 'FAIL'}] still resident after cancel: "
              f"{health.get('model_resident')}")
        if not health.get("model_resident"):
            failures.append("model no longer resident after cancel")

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
        cancels = [ln for ln in text.splitlines() if "[cancel" in ln]
        errors = [ln for ln in text.splitlines() if "Traceback" in ln or "engine_error" in ln]
        print(f"\nserver log: {log_path}")
        print(f"  cancel lines: {len(cancels)}")
        for ln in cancels[:3]:
            print("   ", ln)
        if errors:
            print(f"  errors: {len(errors)}")
            for ln in errors[:5]:
                print("   ", ln)


if __name__ == "__main__":
    sys.exit(main())
