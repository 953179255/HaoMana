#!/usr/bin/env python3
"""HaoMana API server - OpenAI-compatible facade over the Aila engine.

Design goals
  * Zero third-party dependencies (stdlib only), so it runs on a bare Python.
  * One stable HTTP contract for the product layer (HaoAI). Engines are
    swappable behind it: today Aila, later HaoMana's own engine.
  * Backends are pluggable. `oneshot` spawns Aila.exe per request (correct,
    slow to first token because the model reloads). `worker` keeps one Aila
    process alive and feeds it requests over stdin (fast, requires the
    `--chat-stream-jsonl-loop` engine mode).

Endpoints
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream=true -> SSE, stream=false -> JSON)

Engine contract used here
  Aila.exe -m <model> -s <ctx> --messages-json - --chat-stream-jsonl
  stdin  : one OpenAI-style request JSON
  stdout : JSONL events, one per line, flushed per event
           {"type":"reasoning_delta","text":"..."}
           {"type":"content_delta","text":"..."}
           {"type":"tool_call_delta",...}
           {"type":"warning","warnings":[...]}
           {"type":"final","finish_reason":"stop"}

Run
  python scripts/api_server.py --port 8800
  python scripts/api_server.py --selftest        # runs one request, prints the
                                                 # per-event arrival timeline
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

DEFAULT_EXE = Path("../aila/Aila/build-dbg/Aila.exe")
DEFAULT_MODEL = Path(os.environ.get("HAOMANA_MODEL", "models/Qwen4-35B-A3B-BNB-NF4"))
ONEAPI_ROOT = Path(os.environ.get("ONEAPI_ROOT", "."))

# Mirrors ../aila/runchat-b570-safe.bat / bench.py's SAFE_ENV.
SAFE_ENV = {
    "AILA_Q4E_EXPERT_XMX_XE2": "1",
    "AUREX_GG_XE2_SLM": "1",
    "AILA_Q4E_PREFILL_EXPERT_XMX_C1_F32": "1",
    "AILA_Q4E_XMX_WS_RESERVE_ON_XE2": "1",
    "AILA_Q4E_HC_PREFILL_FUSED": "1",
    "AILA_DFLASH2_SWAP_INTERVAL": "0",
    "AILA_Q4E_VERIFY_SMALL_ROWS": "1",
}

ENV_PREFIXES = ("AILA_", "AUREX_", "UR_L0", "SYCL_", "ZE_")

# Upper bound on waiting for the engine. A cold start (model load) is ~30 s, so
# this leaves room for load plus a long generation while still failing fast
# instead of wedging a request forever.
REQUEST_TIMEOUT_S = float(os.environ.get("HAOMANA_TIMEOUT_S", "300"))


def engine_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Sanitized environment: drop inherited engine knobs, apply the B570 safe set."""
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(ENV_PREFIXES):
            env.pop(key, None)
    env.update(SAFE_ENV)
    env.setdefault("AILA_LOG_LEVEL", "warning")
    if extra:
        env.update(extra)
    env["PATH"] = os.pathsep.join((
        str(ONEAPI_ROOT / "2026.2" / "bin"),
        str(ONEAPI_ROOT / "compiler" / "latest" / "bin"),
        str(DEFAULT_EXE.parent),
        env.get("PATH", ""),
    ))
    return env


def sse(obj: dict) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n"


def now_ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


class EngineError(RuntimeError):
    pass


def next_event(q: "queue.Queue") -> dict:
    """Blocking read with a ceiling, so a stalled engine cannot wedge a request."""
    try:
        return q.get(timeout=REQUEST_TIMEOUT_S)
    except queue.Empty:
        raise EngineError(f"engine timed out after {REQUEST_TIMEOUT_S:.0f}s") from None


def kill_tree(pid: int) -> None:
    """Kill a process and its descendants.

    Aila.exe re-execs itself as an `--ffi-worker` child with inherited handles
    (`runtime/WorkerProcess.cpp`). Killing only the parent leaves that child
    alive, which is bad twice over: it keeps our stdout pipe open so the reader
    never sees EOF, and it keeps the model's VRAM allocated so the next engine
    loads into a crowded GPU.
    """
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                   capture_output=True, errors="replace")
    # If the parent is already gone, /T cannot walk the tree any more. Ask CIM
    # for processes that still name it as their parent.
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             f"Get-CimInstance Win32_Process -Filter 'ParentProcessId={pid}' | "
             f"ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force "
             f"-ErrorAction SilentlyContinue }}"],
            capture_output=True, errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        pass


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

class OneShotBackend:
    """Spawn Aila.exe once per request.

    Correct but pays the model load on every request (tens of seconds), so it is
    only suitable for validating the API contract and for debugging.
    """

    name = "oneshot"

    def __init__(self, exe: Path, model: Path, ctx: int, mtp: bool = True,
                 engine_env_extra: dict[str, str] | None = None):
        self.exe = Path(exe)
        self.model = Path(model)
        self.ctx = ctx
        self.mtp = mtp
        self.engine_env_extra = engine_env_extra or {}
        self._proc: subprocess.Popen | None = None
        self._restarts = 0

    def warm(self) -> None:
        return None

    def is_ready(self) -> bool:
        # Nothing stays resident between requests, so every request is cold.
        return False

    def abort(self) -> None:
        """No protocol for this backend: killing the process tree is the only stop.

        The process is per-request here, so this costs nothing beyond the request
        that was cancelled - which is already being thrown away.
        """
        proc = self._proc
        if proc:
            kill_tree(proc.pid)

    def shutdown(self) -> None:
        return None

    def _argv(self) -> list[str]:
        argv = [str(self.exe), "-m", str(self.model), "-s", str(self.ctx),
                "--messages-json", "-", "--chat-stream-jsonl"]
        if self.mtp:
            argv.append("--mtp")
        return argv

    def stream(self, request: dict, trace=None) -> "queue.Queue":
        """Return a queue that yields event dicts, terminated by {'type': '_end'}."""
        q: queue.Queue = queue.Queue()
        payload = json.dumps(request, ensure_ascii=False)

        def run():
            t0 = time.perf_counter()
            proc = None
            try:
                proc = subprocess.Popen(
                    self._argv(),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, env=engine_env(self.engine_env_extra),
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                )
                self._proc = proc
                proc.stdin.write(payload)
                proc.stdin.close()
                for line in proc.stdout:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        # Engine diagnostics on stdout: forward as a trace line.
                        if trace:
                            trace("engine-log", line)
                        continue
                    if trace:
                        trace(ev.get("type", "?"), now_ms(t0))
                    q.put(ev)
                    if ev.get("type") == "final":
                        break
                code = proc.wait()
                if code != 0:
                    q.put({"type": "_error", "error": f"engine exited with {code}"})
            except Exception as exc:  # noqa: BLE001 - surfaced to the client
                q.put({"type": "_error", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                # Kill the tree even when the parent is already gone: the
                # --ffi-worker child would otherwise keep the VRAM.
                if proc:
                    kill_tree(proc.pid)
                q.put({"type": "_end"})

        threading.Thread(target=run, name="aila-oneshot", daemon=True).start()
        return q


class WorkerBackend:
    """Keep one Aila process alive and feed it one JSON request per stdin line.

    Requires the engine's loop mode, which is not upstream yet:
        Aila.exe ... --messages-json - --chat-stream-jsonl-loop
    Each request's events are terminated by {"type":"final"}, so the reader can
    demultiplex responses. Single in-flight request at a time (one GPU).
    """

    name = "worker"

    def __init__(self, exe: Path, model: Path, ctx: int, mtp: bool = True,
                 engine_env_extra: dict[str, str] | None = None):
        self.exe = Path(exe)
        self.model = Path(model)
        self.ctx = ctx
        self.mtp = mtp
        self.engine_env_extra = engine_env_extra or {}
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        # FIFO of in-flight requests; the head owns the incoming event stream.
        self._pending: deque[queue.Queue] = deque()
        self._pending_lock = threading.Lock()
        self._error: str | None = None
        self._restarts = 0  # how many times the engine process was (re)started
        self._dead_lock = threading.Lock()
        self._dead_proc: subprocess.Popen | None = None

    def _argv(self) -> list[str]:
        argv = [str(self.exe), "-m", str(self.model), "-s", str(self.ctx),
                "--messages-json", "-", "--chat-stream-jsonl-loop"]
        if self.mtp:
            argv.append("--mtp")
        return argv

    @staticmethod
    def _kill_tree(pid: int) -> None:
        kill_tree(pid)

    def _mark_dead(self, proc: subprocess.Popen, reason: str) -> None:
        """Declare the engine dead once, and fail every waiting request now.

        Called from two places on purpose: the reader thread (stdout EOF) and a
        watchdog (process exit). Either alone is unreliable - a surviving child
        keeps the pipe open, while a hung reader never notices a dead process.
        """
        with self._dead_lock:
            if self._dead_proc is proc:
                return
            self._dead_proc = proc
        self._ready.clear()
        self._error = reason
        with self._pending_lock:
            leftover = list(self._pending)
            self._pending.clear()
        for pending in leftover:
            pending.put({"type": "_error", "error": reason})
            pending.put({"type": "_end"})
        self._kill_tree(proc.pid)

    def warm(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                return
            # Fresh process: forget the previous readiness and restart the reader.
            self._ready.clear()
            try:
                proc = subprocess.Popen(
                    self._argv(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, env=engine_env(self.engine_env_extra),
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                )
            except OSError as exc:
                raise EngineError(f"cannot start engine: {exc}") from exc
            self._proc = proc
            self._restarts += 1
            threading.Thread(target=self._reader, args=(proc,), name="aila-worker-reader",
                             daemon=True).start()
            threading.Thread(target=self._watch, args=(proc,), name="aila-worker-watch",
                             daemon=True).start()

    def _watch(self, proc: subprocess.Popen) -> None:
        """Detect the engine exiting, even when a child keeps stdout open."""
        code = proc.wait()
        # Give the reader a moment to deliver anything already buffered, so a
        # clean exit after `final` is not reported as a crash to a live request.
        time.sleep(0.15)
        self._mark_dead(proc, f"engine exited (code={code})")

    def _reader(self, proc: subprocess.Popen) -> None:
        assert proc.stdout
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("type") == "_ready":
                self._ready.set()
                continue
            # Events belong to whichever request is at the head of the FIFO. The
            # engine serves requests one at a time, so arrival order is request
            # order - and a request keeps its place until its terminator shows up,
            # even if its client already walked away. A single "current request"
            # slot would let the next request inherit the abandoned one's stream.
            with self._pending_lock:
                if not self._pending:
                    continue  # nobody is waiting: drop it rather than misfile it
                pending = self._pending[0]
                pending.put(ev)
                if ev.get("type") in ("final", "aborted", "error"):
                    # One of these terminates one request.
                    self._pending.popleft()
                    pending.put({"type": "_end"})
        # stdout closed: the engine died (or was killed). Every request still
        # waiting must be told, or its client would hang until the timeout.
        try:
            code = proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            code = proc.poll()
        self._mark_dead(proc, f"engine closed stdout (code={code})")

    def stream(self, request: dict, trace=None) -> "queue.Queue":
        q: queue.Queue = queue.Queue()
        try:
            self.warm()  # restarts a dead engine here, then just waits for load
        except EngineError as exc:
            q.put({"type": "_error", "error": str(exc)})
            q.put({"type": "_end"})
            return q
        payload = json.dumps(request, ensure_ascii=False)
        with self._pending_lock:
            self._pending.append(q)
        try:
            assert self._proc and self._proc.stdin
            self._proc.stdin.write(payload + "\n")
            self._proc.stdin.flush()
        except Exception as exc:  # noqa: BLE001
            q.put({"type": "_error", "error": f"write failed: {exc}"})
            q.put({"type": "_end"})
            with self._pending_lock:
                try:
                    self._pending.remove(q)
                except ValueError:
                    pass
        return q

    def shutdown(self) -> None:
        proc = self._proc
        if proc:
            kill_tree(proc.pid)

    def is_ready(self) -> bool:
        """True once the engine finished loading and announced its loop start."""
        return self._ready.is_set() and bool(self._proc) and self._proc.poll() is None

    def abort(self) -> None:
        """Ask the engine to stop the running generation at the next token.

        A control line, not a kill: the resident model and the KV cache survive,
        so the next request still starts warm.
        """
        try:
            proc = self._proc
            if proc and proc.poll() is None and proc.stdin:
                proc.stdin.write('{"abort":true}\n')
                proc.stdin.flush()
        except (OSError, ValueError):
            pass


# --------------------------------------------------------------------------
# OpenAI translation
# --------------------------------------------------------------------------

def to_engine_request(body: dict, default_max_tokens: int) -> dict:
    messages = body.get("messages") or []
    if not isinstance(messages, list) or not messages:
        raise EngineError("`messages` must be a non-empty array")
    clean = []
    for m in messages:
        if not isinstance(m, dict):
            raise EngineError("each message must be an object")
        role = m.get("role")
        content = m.get("content")
        if role not in ("system", "user", "assistant"):
            raise EngineError(f"unsupported role: {role!r}")
        if isinstance(content, list):  # OpenAI content parts -> flatten text
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str):
            raise EngineError("message content must be a string")
        clean.append({"role": role, "content": content})
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or default_max_tokens
    req = {
        "messages": clean,
        "max_tokens": int(max_tokens),
        "temperature": float(body.get("temperature", 0.7)),
    }
    # Thinking is off unless the client asks for it. Reasoning tokens would
    # otherwise eat the budget and push first-token latency out by seconds, which
    # is the wrong default for an interactive product.
    thinking = body.get("chat_template_kwargs", {}).get("enable_thinking")
    if thinking is None:
        thinking = body.get("enable_thinking")
    if thinking is None:
        thinking = False
    req["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
    return req


class Server:
    def __init__(self, backend, model_name: str, model_path: Path, trace: bool = False):
        self.backend = backend
        self.model_name = model_name
        self.model_path = model_path
        self.trace = trace
        self.gpu_lock = threading.Lock()  # one request on the GPU at a time

    # -- helpers ---------------------------------------------------------
    def trace_fn(self, rid: str):
        if not self.trace:
            return None

        def _t(kind, value=None):
            stamp = f"{value:9.1f}ms" if isinstance(value, (int, float)) else "        -"
            print(f"[trace {rid}] {stamp} {kind}", file=sys.stderr, flush=True)
        return _t

    def completion(self, rid: str, body: dict) -> dict:
        req = to_engine_request(body, 512)
        text, reasoning, finish, chunks = [], [], "stop", 0
        # The lock covers the whole request, including handing it to the engine:
        # a second request must not reach the backend before this one finishes,
        # or both would be writing to the same single-request stdin stream.
        with self.gpu_lock:
            q = self.backend.stream(req, self.trace_fn(rid))
            while True:
                ev = next_event(q)
                t = ev.get("type")
                if t == "content_delta":
                    text.append(ev.get("text", ""))
                    chunks += 1
                elif t == "reasoning_delta":
                    # Kept apart from the answer: a client that asked for
                    # thinking gets it as reasoning_content, never glued onto
                    # the visible answer.
                    reasoning.append(ev.get("text", ""))
                elif t == "final":
                    finish = ev.get("finish_reason") or "stop"
                    break
                elif t == "aborted":
                    finish = "cancelled"
                    break
                elif t == "_error":
                    raise EngineError(ev.get("error", "engine failed"))
                elif t == "_end":
                    break
        answer = "".join(text)
        message = {"role": "assistant", "content": answer}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        return {
            "id": rid,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_name,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 0, "completion_tokens": chunks,
                      "total_tokens": chunks, "note": "token counts are chunk-approximate"},
        }

    def stream_chunks(self, rid: str, body: dict):
        """Yield OpenAI SSE chunk dicts; caller wraps them into `data:` frames."""
        req = to_engine_request(body, 512)
        created = int(time.time())
        base = {"id": rid, "object": "chat.completion.chunk", "created": created,
                "model": self.model_name}

        def chunk(delta: dict, finish=None) -> dict:
            return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        with self.gpu_lock:
            q = self.backend.stream(req, self.trace_fn(rid))
            yield chunk({"role": "assistant", "content": ""})
            finish = "stop"
            while True:
                ev = next_event(q)
                t = ev.get("type")
                if t == "content_delta":
                    yield chunk({"content": ev.get("text", "")})
                elif t == "reasoning_delta":
                    yield chunk({"reasoning_content": ev.get("text", "")})
                elif t == "warning":
                    print(f"[warn {rid}] {ev.get('warnings')}", file=sys.stderr, flush=True)
                elif t == "final":
                    finish = ev.get("finish_reason") or "stop"
                    break
                elif t == "aborted":
                    finish = "cancelled"
                    break
                elif t == "_error":
                    raise EngineError(ev.get("error", "engine failed"))
                elif t == "_end":
                    break
            yield chunk({}, finish)


def make_handler(srv: Server):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "HaoMana/0.1"

        def log_message(self, fmt, *args):  # route access logs to stderr, quieter
            sys.stderr.write("[http] %s\n" % (fmt % args))

        def handle_one_request(self):
            # A client that vanishes between requests would otherwise surface as a
            # socketserver traceback on the next readline. It is not an error we
            # can act on, so close the connection quietly.
            try:
                super().handle_one_request()
            except ConnectionError:
                self.close_connection = True

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                self.close_connection = True  # client left before the answer

        def do_OPTIONS(self):  # noqa: N802
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "content-type, authorization")
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/health":
                return self._send_json(200, {
                    "status": "ok",
                    "backend": srv.backend.name,
                    "model": srv.model_name,
                    "model_path": str(srv.model_path),
                    "model_resident": bool(srv.backend.is_ready()),
                    "engine_restarts": int(getattr(srv.backend, "_restarts", 0)),
                })
            if path == "/v1/models":
                return self._send_json(200, {"object": "list", "data": [{
                    "id": srv.model_name, "object": "model", "owned_by": "haomana",
                }]})
            return self._send_json(404, {"error": {"message": f"no route {path}", "type": "not_found"}})

        def do_POST(self):  # noqa: N802
            path = self.path.split("?")[0]
            if path != "/v1/chat/completions":
                return self._send_json(404, {"error": {"message": f"no route {path}", "type": "not_found"}})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError as exc:
                return self._send_json(400, {"error": {"message": f"bad json: {exc}", "type": "invalid_request"}})

            rid = "chatcmpl-" + uuid.uuid4().hex[:24]
            want_stream = bool(body.get("stream"))
            if not want_stream:
                try:
                    return self._send_json(200, srv.completion(rid, body))
                except EngineError as exc:
                    return self._send_json(500, {"error": {"message": str(exc), "type": "engine_error"}})

            # SSE. No Content-Length: the connection delimits the body.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            gen = srv.stream_chunks(rid, body)
            gone = False
            try:
                for obj in gen:
                    self.wfile.write(sse(obj))
                    self.wfile.flush()  # one flush per token: the SSE handoff
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except ConnectionError:
                # The reader left. Stop generating for nobody: tell the engine to
                # abort at the next token, then close the generator so the GPU
                # lock is released for the next request. ConnectionError covers
                # BrokenPipe, ConnectionReset and (on Windows) ConnectionAborted -
                # catching only the first two let an aborted write escape and
                # leave the engine generating a whole answer for a dead socket.
                gone = True
                print(f"[cancel {rid}] client disconnected", file=sys.stderr, flush=True)
            except EngineError as exc:
                try:
                    self.wfile.write(sse({"error": {"message": str(exc), "type": "engine_error"}}))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:  # noqa: BLE001 - client already gone
                    gone = True
            finally:
                if gone:
                    srv.backend.abort()
                    self.close_connection = True
                gen.close()  # runs the generator's `with` exit, dropping the lock

    return Handler


# --------------------------------------------------------------------------
# Self-test: measure per-event arrival, which is the flush question
# --------------------------------------------------------------------------

def selftest(backend, prompt: str, max_tokens: int, rounds: int = 1) -> int:
    """Answer two questions at once: is stdout flushed per event, and what does a
    round cost once the model is already resident.

    Round 1 on the oneshot backend pays the whole model load; on the worker
    backend only the very first round does. Comparing round 1 with round 2 is the
    direct measurement of what process residency buys.
    """
    ok = True
    texts: list[str] = []
    for rnd in range(1, rounds + 1):
        req = {"messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0.0,
               "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.perf_counter()
        load_at: float | None = None
        contents: list[tuple[float, str]] = []
        reasonings: list[tuple[float, str]] = []
        events = 0

        def trace(kind, value=None):
            nonlocal load_at
            if kind == "engine-log" and load_at is None and "Engine ready!" in str(value):
                load_at = now_ms(t0)

        q = backend.stream(req, trace)
        while True:
            try:
                ev = q.get(timeout=REQUEST_TIMEOUT_S)
            except queue.Empty:
                print(f"ERROR timed out after {REQUEST_TIMEOUT_S}s waiting for engine", file=sys.stderr)
                ok = False
                break
            t = ev.get("type")
            if t == "_end":
                break
            if t == "_error":
                print(f"ERROR {ev.get('error')}", file=sys.stderr)
                ok = False
                break
            events += 1
            if t == "_ready" and load_at is None:
                load_at = now_ms(t0)
            elif t == "content_delta":
                contents.append((now_ms(t0), ev.get("text", "")))
            elif t == "reasoning_delta":
                reasonings.append((now_ms(t0), ev.get("text", "")))
            elif t == "final":
                break

        print(f"--- round {rnd} ---")
        print(f"events          : {events}  (reasoning {len(reasonings)}, content {len(contents)})")
        print(f"model load      : {f'{load_at:9.1f} ms' if load_at else '    n/a (already warm)'}")
        if not contents:
            print("NO CONTENT: nothing to measure")
            ok = False
            continue
        first, last = contents[0][0], contents[-1][0]
        baseline = load_at or 0.0
        print(f"first content   : {first:9.1f} ms   (TTFT after load: {first - baseline:9.1f} ms)")
        print(f"last content    : {last:9.1f} ms")
        print(f"decode window   : {last - first:9.1f} ms for {len(contents)} chunks")
        if len(contents) > 1:
            gaps = [contents[i + 1][0] - contents[i][0] for i in range(len(contents) - 1)]
            gs = sorted(gaps)
            print(f"gap median/max  : {gs[len(gs) // 2]:.1f} / {gs[-1]:.1f} ms")
            print(f"decode rate     : {len(contents) / max(1e-6, (last - first) / 1000.0):.1f} chunk/s")
            spread = last - first
            if spread < 5.0 and len(contents) > 3:
                print("VERDICT         : BUFFERED - chunks arrived in one burst")
                ok = False
            else:
                print(f"VERDICT         : STREAMING - chunks spread over {spread:.0f} ms")
        print(f"text            : {''.join(c[1] for c in contents)[:80]!r}")
        print(f"timeline        : " + " ".join(f"{t:.0f}" for t, _ in contents[:12]) + " ...")
        texts.append("".join(c[1] for c in contents))
        if rnd == 1 and rounds > 1:
            print()
    if len(texts) > 1:
        # Greedy decoding is asked for explicitly (temperature 0), so identical
        # output is the expectation. A difference here means something in the
        # engine reorders numerics between requests - with MTP enabled, batched
        # draft verification is the usual suspect.
        same = len(set(texts)) == 1
        print(f"determinism     : {'IDENTICAL' if same else 'DIFFERS'} across {len(texts)} rounds")
        if not same:
            for i, t in enumerate(texts, 1):
                print(f"  round {i}: {t[:70]!r}")
    return 0 if ok else 1


def engine_processes(image: str) -> list[int]:
    """PIDs of an already-running engine. Used only to warn, never to kill."""
    try:
        out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {image}", "/FO", "CSV", "/NH"],
                             capture_output=True, errors="replace", timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    raw = out.stdout or ""
    text = raw if isinstance(raw, str) else raw.decode("utf-8", errors="replace")
    pids = []
    for line in text.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) >= 2 and parts[0].lower() == image.lower():
            try:
                pids.append(int(parts[1]))
            except ValueError:
                pass
    return pids


def backend_warm(backend) -> None:
    try:
        backend.warm()
    except Exception as exc:  # noqa: BLE001 - logged, the request path will retry
        print(f"[preload] failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


def main() -> int:
    # Optional delegation: when HAOMANA_SERVER_BIN points at the Rust binary,
    # hand the same argv over to it (the acceptance scripts keep speaking HTTP).
    _rust_bin = os.environ.get("HAOMANA_SERVER_BIN")
    if _rust_bin:
        os.execv(_rust_bin, [_rust_bin, *sys.argv[1:]])
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--backend", choices=("oneshot", "worker"), default="oneshot")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--preload", action="store_true",
                    help="load the model in the background at startup (worker backend)")
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--trace", action="store_true", help="print per-event arrival timing")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-prompt",
                    default="用一句话解释什么是推理引擎。")
    ap.add_argument("--selftest-tokens", type=int, default=48)
    ap.add_argument("--selftest-rounds", type=int, default=1)
    args = ap.parse_args()

    cls = OneShotBackend if args.backend == "oneshot" else WorkerBackend
    backend = cls(args.exe, args.model, args.ctx, mtp=not args.no_mtp)
    model_name = args.model_name or Path(args.model).name

    if args.selftest:
        return selftest(backend, args.selftest_prompt, args.selftest_tokens, args.selftest_rounds)

    srv = Server(backend, model_name, Path(args.model), trace=args.trace)
    stale = engine_processes(Path(args.exe).name)
    if stale:
        # A force-killed server leaves its engine child alive, holding the model's
        # VRAM. Warn instead of killing: the process may belong to someone else.
        print(f"[warn] {len(stale)} engine process(es) already running {stale} - they may hold "
              f"VRAM. If a previous server was force-killed, stop them first.",
              file=sys.stderr, flush=True)
    if args.preload:
        # Load in the background so /health answers immediately and reports
        # model_resident=false until the model is actually up. The product can
        # poll that instead of showing a hang.
        threading.Thread(target=backend_warm, args=(backend,), name="preload", daemon=True).start()
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(srv))
    print(f"HaoMana API on http://{args.host}:{args.port}  backend={backend.name}  model={model_name}",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        backend.shutdown()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
