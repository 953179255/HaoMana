#!/usr/bin/env python3
"""End-to-end smoke test for api_server.py.

Starts the server, waits for it to answer /health, then exercises the OpenAI
surface the way a product client would:

  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream=false)
  POST /v1/chat/completions   (stream=true, twice)

The stream timing is measured on the raw socket, one SSE line at a time, so the
numbers reflect what the client actually receives - not what the server intended
to send. That is the point: buffering anywhere in the chain shows up here as a
burst at the end instead of spaced-out chunks.

Usage
  python scripts/smoke_api.py                 # default port 8801
  python scripts/smoke_api.py --port 8800 --keep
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
ROOT = HERE.parent
PY = sys.executable or "python"

PROMPT = "用一句话解释什么是推理引擎。"


def wait_healthy(host: str, port: int, timeout_s: float) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            if resp.status == 200:
                return (time.perf_counter() - t0) * 1000.0
        except (ConnectionError, OSError, socket.timeout):
            pass
        time.sleep(0.3)
    raise SystemExit(f"server did not become healthy within {timeout_s:.0f}s")


def get_json(host: str, port: int, path: str) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(host, port, timeout=30)
    conn.request("GET", path)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw or b"{}")


def post_json(host: str, port: int, body: dict, timeout: float = 300) -> tuple[int, dict, float]:
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    conn.request("POST", "/v1/chat/completions", body=payload,
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw or b"{}"), (time.perf_counter() - t0) * 1000.0


def post_stream(host: str, port: int, body: dict, timeout: float = 300) -> dict:
    """Read the SSE body line by line, stamping each content chunk on arrival."""
    payload = json.dumps({**body, "stream": True}, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=payload,
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    headers_at = (time.perf_counter() - t0) * 1000.0

    chunks: list[tuple[float, str]] = []
    reasoning: list[tuple[float, str]] = []
    finish_reason = None
    saw_done = False
    first_byte_at = None

    while True:
        line = resp.readline()
        if not line:
            break
        t = (time.perf_counter() - t0) * 1000.0
        if first_byte_at is None:
            first_byte_at = t
        text = line.decode("utf-8", errors="replace").strip()
        if not text.startswith("data:"):
            continue
        data = text[5:].strip()
        if data == "[DONE]":
            saw_done = True
            break
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        if "error" in obj:
            raise SystemExit(f"stream error: {obj['error']}")
        choice = (obj.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        if delta.get("content"):
            chunks.append((t, delta["content"]))
        if delta.get("reasoning_content"):
            reasoning.append((t, delta["reasoning_content"]))
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
    conn.close()

    out = {
        "headers_ms": headers_at,
        "first_byte_ms": first_byte_at,
        "chunks": len(chunks),
        "reasoning_chunks": len(reasoning),
        "finish_reason": finish_reason,
        "saw_done": saw_done,
        "text": "".join(c[1] for c in chunks),
    }
    if chunks:
        out["first_content_ms"] = chunks[0][0]
        out["last_content_ms"] = chunks[-1][0]
        out["spread_ms"] = chunks[-1][0] - chunks[0][0]
        out["ttft_ms"] = chunks[0][0] - headers_at
        if len(chunks) > 1:
            gaps = [chunks[i + 1][0] - chunks[i][0] for i in range(len(chunks) - 1)]
            gs = sorted(gaps)
            out["gap_median_ms"] = gs[len(gs) // 2]
            out["gap_max_ms"] = gs[-1]
            out["decode_chunk_s"] = len(chunks) / max(1e-6, out["spread_ms"] / 1000.0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8801)
    ap.add_argument("--backend", choices=("worker", "oneshot"), default="worker")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--keep", action="store_true", help="leave the server running")
    ap.add_argument("--no-preload", action="store_true",
                    help="do not preload the model; the first request then pays the load")
    ap.add_argument("--boot-timeout", type=float, default=180.0)
    args = ap.parse_args()

    srv_cmd = [PY, str(HERE / "api_server.py"), "--host", args.host, "--port", str(args.port),
               "--backend", args.backend]
    if not args.no_preload:
        srv_cmd.append("--preload")
    srv = subprocess.Popen(
        srv_cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    failures: list[str] = []
    try:
        boot_ms = wait_healthy(args.host, args.port, args.boot_timeout)
        print(f"[ok] server healthy in {boot_ms:.0f} ms  (backend={args.backend})")

        code, health = get_json(args.host, args.port, "/health")
        resident = health.get("model_resident")
        print(f"[ok] /health -> {code} resident={resident}")
        if not args.no_preload and args.backend == "worker":
            t0 = time.perf_counter()
            while not resident and (time.perf_counter() - t0) < args.boot_timeout:
                time.sleep(0.5)
                _, health = get_json(args.host, args.port, "/health")
                resident = health.get("model_resident")
            load_ms = (time.perf_counter() - t0) * 1000.0
            if resident:
                print(f"[ok] model resident after {load_ms:.0f} ms")
            else:
                print("[FAIL] model never became resident")
                failures.append("preload")

        code, models = get_json(args.host, args.port, "/v1/models")
        ids = [m.get("id") for m in models.get("data", [])]
        print(f"[{'ok' if code == 200 and ids else 'FAIL'}] /v1/models -> {code} {ids}")
        if not (code == 200 and ids):
            failures.append("/v1/models")

        body = {"model": ids[0] if ids else "qwen4", "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": args.tokens, "temperature": 0.0,
                "enable_thinking": False}

        code, obj, wall_ms = post_json(args.host, args.port, body)
        answer = ((obj.get("choices") or [{}])[0].get("message") or {}).get("content", "")
        good = code == 200 and bool(answer)
        print(f"[{'ok' if good else 'FAIL'}] non-stream -> {code}, {wall_ms:.0f} ms, "
              f"{len(answer)} chars: {answer[:50]!r}")
        if not good:
            failures.append("non-stream")

        print("[..] stream #1 (cold: includes model load)")
        s1 = post_stream(args.host, args.port, body)
        print(f"     headers {s1['headers_ms']:.0f} ms | {s1['chunks']} content chunks "
              f"| {s1['reasoning_chunks']} reasoning | done={s1['saw_done']} "
              f"| finish={s1['finish_reason']}")
        if s1["chunks"]:
            print(f"     first content {s1['first_content_ms']:.0f} ms, spread {s1['spread_ms']:.0f} ms, "
                  f"gap med {s1.get('gap_median_ms', 0):.1f} ms")
            print(f"     text: {s1['text'][:60]!r}")
        else:
            print("     no content chunks (budget spent on reasoning?)")
        if s1["chunks"] < 2 or not s1["saw_done"]:
            failures.append("stream #1")

        print("[..] stream #2 (warm: model already resident)")
        s2 = post_stream(args.host, args.port, body)
        print(f"     headers {s2['headers_ms']:.0f} ms | {s2['chunks']} content chunks "
              f"| {s2['reasoning_chunks']} reasoning | done={s2['saw_done']}")
        if s2["chunks"]:
            print(f"     first content {s2['first_content_ms']:.0f} ms, spread {s2['spread_ms']:.0f} ms, "
                  f"gap med {s2.get('gap_median_ms', 0):.1f} ms")
            print(f"     text: {s2['text'][:60]!r}")
        else:
            print("     no content chunks (budget spent on reasoning?)")
        if s2["chunks"] < 2 or not s2["saw_done"]:
            failures.append("stream #2")

        # Streaming is proven only if chunks are spaced out in time. A buffered
        # chain delivers them in one burst, so spread collapses toward zero.
        if s2.get("spread_ms") is not None and s2["chunks"] > 3 \
                and s2["spread_ms"] < s2["chunks"] * 2:
            failures.append("stream looks buffered (chunks in one burst)")

        print()
        print(f"warm TTFT: {s2.get('ttft_ms', 0):.0f} ms "
              f"(cold {s1.get('ttft_ms', 0):.0f} ms)")
        print("RESULT:", "PASS" if not failures else "FAIL -> " + ", ".join(failures))
        return 0 if not failures else 1
    finally:
        if not args.keep:
            srv.terminate()
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()
        else:
            print(f"server left running on http://{args.host}:{args.port}")


if __name__ == "__main__":
    sys.exit(main())
