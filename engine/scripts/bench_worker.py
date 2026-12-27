#!/usr/bin/env python
"""Repeatable worker benchmark for the HaoMana native engine (realistic prompts).

Drives `haomana-native --chat-stream-jsonl-loop` directly and prints one line
per request plus the engine-side stderr lines emitted during it.

Usage:
  python scripts/bench_worker.py --suite a-core
  python scripts/bench_worker.py --suite a-core --env HAOMANA_KV_QUANT=rk4v4
  python scripts/bench_worker.py --suite a-core --json out.json --stderr-out err.log

Suites:
  a-core   short chat cold/warm, idle 6s, tool request, code, sampled default
           temperature, long-zh prefill, then short chat again (post-long state).
  quick    short chat twice + idle 6s + short chat (fast sanity).
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

DEFAULT_EXE = r"J:/工作台/HaoMana/engine/target/release/haomana-native.exe"
DEFAULT_MODEL = r"G:/AI/strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf"

# --- prompts -----------------------------------------------------------------

ZH_CHAT = "请介绍一下广州的三个著名景点，并推荐两道当地美食，控制在150字左右。"

ZH_SYSTEM = "你是一个细致的中文技术编辑。回答用简体中文，直接给结论，不要客套。"

EN_PROSE = (
    "Write two short paragraphs for a software engineering handbook explaining why "
    "memory-bound inference is limited by data movement rather than arithmetic. "
    "Use plain language and one concrete example."
)

CODE_PROMPT = (
    "用 Python 写一个带过期时间的 LRU 缓存类，支持 get/put，并给出两个使用示例。"
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name in Chinese"},
                    "unit": {"type": "string", "enum": ["c", "f"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_notes",
            "description": "Search local notes by keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
]
TOOL_PROMPT = "帮我查一下广州今天的天气，用工具来查，不要自己编。"

# A long, varied Chinese document (~6.5K tokens after the chat template).
_ZH_PARAS = [
    "推理服务的延迟由许多小段等待组成，真正用于乘加计算的时间往往只占一小部分。模型权重放在显存里还是内存里，决定了每个生成步骤需要搬运多少字节。当每生成一个词元都要把数吉字节的权重从内存读一遍时，带宽就成了最硬的约束，算力再强也只能等着数据。",
    "专家混合模型把前馈网络拆成很多个小专家，每个词元只激活其中少数几个。路由网络先在隐藏状态上打分，选出得分最高的若干个专家，再把它们的输出按权重相加。由于不同词元选中的专家不一样，权重访问模式会随输入变化，缓存命中率因此成为影响速度的关键变量。",
    "分页缓存和连续内存的区别，类似索引表和整本书的区别。连续内存不需要查表，但预留空间大；分页缓存能按需增长，却要多做一次地址换算。在长上下文场景下，键值缓存占据的空间会随长度线性增长，如果不加控制，就会挤压其他常驻数据的存放位置。",
    "量化把浮点数映射成更短的整数编码，再配合缩放因子还原近似值。四位量化的误差主要来自舍入，通道分组越细，缩放因子越多，精度通常越好，但元数据也越多。实际选择位数时，要同时考虑精度评测、内存占用和解码内核是否高效。",
    "调度器的目标不是让每个请求都最快，而是让整体吞吐和尾延迟达到平衡。把预填充和逐词解码分开看待很有帮助：前者更像矩阵乘法，适合大批量并行；后者每次只有一行，受内存带宽限制。两阶段混在一起时，调度策略要避免长提示把解码请求堵住。",
    "测性能时，冷热两种状态要分别记录。页面缓存刚预热时，读取权重几乎不花磁盘时间；进程刚启动或空闲一段时间后，部分页面可能已经不在工作集里，首次访问会出现明显抖动。把两者混在一起取平均，会掩盖用户真实感受到的首字等待。",
    "上下文长度配置越大，预留的缓存空间越多，但真实请求往往很短。懒分配的思路是先用一个小容量，随着位置增长再逐步扩大；问题在于扩大的容量如果从不收缩，进程就会越用越慢，直到重启才能恢复。把容量回收到初始水位，是保持长期稳定的必要措施。",
    "对话系统里的工具调用，本质上是让模型输出结构化的函数名和参数。为了稳定解析，需要约束输出格式，并在客户端把工具结果作为新的消息回填。流式输出时，文本增量要实时送到用户界面，同时把工具调用的片段累积起来，等结束时再一次性解析。",
    "批处理大小对显存带宽利用率影响很大。一次只算一行时，每次读取权重只能服务一个词元；把多行拼在一起，同样的权重读取可以服务多行，单位成本因此下降。当然，行数增加也会带来更多中间激活和临时缓冲，需要在显存预算里预留位置。",
    "草稿投机解码用一个轻量模型先猜出接下来的若干词元，再让主模型一次验证。猜对的部分可以直接接受，猜错的部分从第一个分歧处截断。它的收益取决于草稿的接受率和验证一轮的额外开销；如果主模型的结构使验证代价接近两次独立前向，投机就很难带来净收益。",
]


def make_long_zh() -> str:
    parts = []
    for ch in range(6):
        parts.append(f"第{ch + 1}章 推理系统笔记")
        for j in range(len(_ZH_PARAS)):
            idx = (ch * 3 + j) % len(_ZH_PARAS)
            parts.append(f"{ch + 1}.{j + 1} " + _ZH_PARAS[idx])
    parts.append("请根据以上材料，用三句话总结影响推理速度的主要因素。")
    return "\n\n".join(parts)


# --- worker harness ----------------------------------------------------------

class Worker:
    def __init__(self, exe, model, ctx, vram_mb, env_over, extra_args=None):
        env = dict(os.environ)
        env["HAOMANA_GPU"] = "1"
        env["HAOMANA_VRAM_BUDGET_MB"] = str(vram_mb)
        env["HAOMANA_STATS"] = "1"
        # Deterministic defaults for the benchmark unless explicitly overridden.
        env.setdefault("HAOMANA_MTP", "0")
        for k in ("HAOMANA_KV_QUANT", "HAOMANA_TRIM_WS", "HAOMANA_HOST_KV"):
            if k in env_over:
                env[k] = env_over[k]
            else:
                env.pop(k, None)
        for kv in env_over.items():
            env[kv[0]] = kv[1]
        argv = [exe, "-m", model, "-s", str(ctx), "--messages-json", "-",
                "--chat-stream-jsonl-loop"] + list(extra_args or [])
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, env=env, bufsize=0)
        self.q = queue.Queue()
        self.errs = []
        self.err_lock = threading.Lock()
        self.t0 = time.time()
        threading.Thread(target=self._rout, daemon=True).start()
        threading.Thread(target=self._rerr, daemon=True).start()
        self.next_req = 0

    def _rout(self):
        for line in iter(self.p.stdout.readline, b""):
            try:
                self.q.put((time.time(), json.loads(line.decode("utf-8", "replace"))))
            except Exception:
                pass

    def _rerr(self):
        for line in iter(self.p.stderr.readline, b""):
            s = line.decode("utf-8", "replace").rstrip()
            with self.err_lock:
                self.errs.append((time.time(), s))

    def errs_since(self, idx):
        with self.err_lock:
            return [s for _, s in self.errs[idx:]]

    def err_count(self):
        with self.err_lock:
            return len(self.errs)

    def request(self, tag, messages, max_tokens=64, temperature=0.0, tools=None,
                timeout=300.0):
        req = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if tools is not None:
            req["tools"] = tools
        e0 = self.err_count()
        self.next_req += 1
        n = self.next_req
        # Flush stale events (should be none) by draining queue.
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        t_send = time.time()
        self.p.stdin.write((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
        self.p.stdin.flush()
        prefill = None
        final = None
        first_delta = None
        text_parts = []
        deadline = t_send + timeout
        while time.time() < deadline:
            try:
                t_ev, ev = self.q.get(timeout=0.5)
            except queue.Empty:
                if self.p.poll() is not None:
                    break
                continue
            ty = ev.get("type")
            if ty == "_prefill":
                prefill = dict(ev, t=t_ev)
            elif ty == "content_delta":
                if first_delta is None:
                    first_delta = t_ev
                text_parts.append(ev.get("text") or "")
            elif ty == "final":
                final = dict(ev, t=t_ev)
                break
        t_end = time.time()
        errs = self.errs_since(e0)
        rec = {
            "tag": tag, "n": n, "max_tokens": max_tokens, "temperature": temperature,
            "text": "".join(text_parts),
            "wall_s": round(t_end - t_send, 3),
            "prefill_ms": round(prefill["prefill_ms"], 1) if prefill else None,
            "prompt_tokens": prefill.get("prompt") if prefill else (final or {}).get("prompt_tokens"),
            "reused": prefill.get("reused") if prefill else None,
            "ttft_ms": round(prefill["ttft_ms"], 1) if prefill else (
                round((first_delta - t_send) * 1e3, 1) if first_delta else None),
            "completion_tokens": (final or {}).get("completion_tokens"),
            "finish_reason": (final or {}).get("finish_reason"),
            "poll": self.p.poll(),
        }
        if prefill and final:
            dec_s = max(0.0, final["t"] - prefill["t"])
            ct = max(1, final.get("completion_tokens") or 1)
            rec["decode_ms_per_tok"] = round(dec_s * 1e3 / ct, 2)
        rec["stderr"] = [e for e in errs if any(k in e for k in (
            "QSA KV", "expert cache", "trim", "MTP", "mtp", "prefill error",
            "spec decode error", "gpu load failed", "KV cache grown", "device",
            "decode error", "out of device", "pool_end", "slots",
        ))]
        return rec

    def close(self):
        try:
            if self.p.poll() is None:
                self.p.terminate()
                try:
                    self.p.wait(timeout=10)
                except Exception:
                    self.p.kill()
        except Exception:
            pass


def warm_file_pages(path, chunk=64 << 20):
    """Read the model file once so the OS page cache holds its pages (the
    benchmark's documented 'warm page cache' state)."""
    if not os.path.exists(path):
        return 0.0
    t0 = time.time()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            n += len(b)
    return n / 1e9


def fmt_row(r):
    dec = r.get("decode_ms_per_tok")
    return (f"{r['n']:>2} {r['tag']:<18} wall={r['wall_s']:>6.2f}s "
            f"ptok={str(r['prompt_tokens']):>5} reused={str(r['reused']):>4} "
            f"prefill={str(r['prefill_ms']):>7}ms ttft={str(r['ttft_ms']):>7}ms "
            f"gen={str(r['completion_tokens']):>4} dec={str(dec):>6}ms/tok "
            f"fin={r['finish_reason']}")


def suite_a_core(w, max_new, idle_s):
    recs = []
    def run(*a, **k):
        r = w.request(*a, **k)
        recs.append(r)
        print(fmt_row(r), flush=True)
        print("      > " + r.get("text", "")[:64].replace("\n", " "), flush=True)
        for line in r["stderr"]:
            print("      | " + line, flush=True)
        return r

    run("zh_short", [{"role": "user", "content": ZH_CHAT}], max_tokens=max_new)
    run("zh_short_again", [{"role": "user", "content": ZH_CHAT}], max_tokens=max_new)
    print(f"      .. sleeping {idle_s}s idle ..", flush=True)
    time.sleep(idle_s)
    run("zh_after_idle", [{"role": "user", "content": ZH_CHAT}], max_tokens=max_new)
    run("tool_req", [{"role": "user", "content": TOOL_PROMPT}], max_tokens=max_new, tools=TOOLS)
    run("code_req", [{"role": "user", "content": CODE_PROMPT}], max_tokens=max_new)
    run("en_prose_t0.7", [{"role": "user", "content": EN_PROSE}], max_tokens=max_new, temperature=0.7)
    run("long_zh_prefill", [{"role": "user", "content": make_long_zh()}], max_tokens=2)
    run("zh_after_long", [{"role": "user", "content": ZH_CHAT}], max_tokens=max_new)
    run("zh_after_long2", [{"role": "user", "content": ZH_CHAT + "请更简短。"}], max_tokens=max_new)
    return recs


def suite_quick(w, max_new, idle_s):
    recs = []
    def run(*a, **k):
        r = w.request(*a, **k)
        recs.append(r)
        print(fmt_row(r), flush=True)
        print("      > " + r.get("text", "")[:64].replace("\n", " "), flush=True)
        for line in r["stderr"]:
            print("      | " + line, flush=True)
        return r
    run("zh_short", [{"role": "user", "content": ZH_CHAT}], max_tokens=max_new)
    run("zh_short_again", [{"role": "user", "content": ZH_CHAT}], max_tokens=max_new)
    print(f"      .. sleeping {idle_s}s idle ..", flush=True)
    time.sleep(idle_s)
    run("zh_after_idle", [{"role": "user", "content": ZH_CHAT}], max_tokens=max_new)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ctx", type=int, default=128000)
    ap.add_argument("--vram-mb", type=int, default=6500)
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--suite", default="a-core", choices=["a-core", "quick"])
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--idle", type=float, default=6.0)
    ap.add_argument("--json", default="")
    ap.add_argument("--stderr-out", default="")
    ap.add_argument("--arg", action="append", default=[], help="extra native argv")
    ap.add_argument("--no-warm", action="store_true", help="skip warming the trunk file page cache")
    args = ap.parse_args()
    if not args.no_warm:
        tw = time.time()
        gb = warm_file_pages(args.model)
        print(f"[bench] page-cache warm: read {gb:.1f} GB in {time.time() - tw:.1f}s", flush=True)
    env_over = {}
    for kv in args.env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            env_over[k] = v
    print(f"[bench] suite={args.suite} ctx={args.ctx} vram={args.vram_mb} env={env_over}", flush=True)
    w = Worker(args.exe, args.model, args.ctx, args.vram_mb, env_over, args.arg)
    t_start = time.time()
    try:
        if args.suite == "a-core":
            recs = suite_a_core(w, args.max_new, args.idle)
        else:
            recs = suite_quick(w, args.max_new, args.idle)
    finally:
        w.close()
    wall = time.time() - t_start
    print(f"[bench] done in {wall:.1f}s", flush=True)
    if args.stderr_out:
        with open(args.stderr_out, "w", encoding="utf-8") as f:
            for t, s in w.errs:
                f.write(f"{t - w.t0:8.2f} {s}\n")
        print(f"[bench] stderr -> {args.stderr_out}", flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"meta": vars(args), "records": recs}, f, ensure_ascii=False, indent=1)
        print(f"[bench] json -> {args.json}", flush=True)


if __name__ == "__main__":
    main()
