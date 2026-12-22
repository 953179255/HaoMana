#!/usr/bin/env python3
"""ngram_eval.py - offline evaluation of an n-gram / suffix copy drafter.

For each case in a directory with `<case>.ids` (comma-separated prompt token
ids) and `<case>.log` (gpu_gen output containing `[step i next=N]` lines),
simulate a suffix-copy speculative drafter:

  * at generation position t, the last `min_match` (default 4) tokens of the
    context are matched against earlier occurrences in the context (prompt +
    already generated tokens); the earliest/nearest match with the longest
    suffix is used;
  * the drafter proposes up to `copy_max` (default 7) continuation tokens
    taken from after the match;
  * the proposal is verified against the actual greedy continuation: `a`
    matching prefix tokens are accepted and one bonus token is emitted, so a
    round advances by `accept + 1` tokens.

Reported per case: rounds, emitted/round, draft hit rate, average draft length,
how many accepted tokens were copied from the prompt vs from generated text,
and comparison with real MTP rounds when `<case>_mtp.log` exists.

Usage: python scripts/ngram_eval.py /tmp/hmopt/ngram [--min-match 4] [--copy-max 7]
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys


def parse_ids(path: str) -> list[int]:
    s = open(path, encoding="utf-8").read()
    return [int(x) for x in re.split(r"[,\s]+", s.strip()) if x]


def parse_steps(log_path: str) -> list[int]:
    toks: list[int] = []
    pat = re.compile(r"\[step\s+\d+\].*?next=(\d+)")
    for line in open(log_path, encoding="utf-8", errors="replace"):
        m = pat.search(line)
        if m:
            toks.append(int(m.group(1)))
    return toks


def parse_mtp_rounds(log_path: str):
    if not os.path.exists(log_path):
        return None
    txt = open(log_path, encoding="utf-8", errors="replace").read()
    m = re.search(r"\[gpu_gen\] mtp rounds=(\d+) emitted=(\d+)", txt)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def find_match(ctx: list[int], min_match: int, window: int = 2048) -> int:
    """Longest suffix of ctx (>= min_match) that occurs earlier within the last
    `window` tokens; return the absolute index right after that occurrence
    (the draft start), or -1."""
    t = len(ctx)
    if t < min_match:
        return -1
    max_len = min(t - 1, 64)
    best_len = 0
    best_next = -1
    lo = max(0, t - window)
    for p in range(t - 2, lo - 1, -1):
        m = 0
        while m < max_len and p - m >= 0 and ctx[p - m] == ctx[t - 1 - m]:
            m += 1
        if m >= min_match and m > best_len:
            best_len = m
            best_next = p + 1
    return best_next if best_len >= min_match else -1


def simulate(prompt_len: int, gen: list[int], min_match: int, copy_max: int):
    ctx = []  # full token list built incrementally
    # avoid copying whole prompt each step: start from prompt ids passed separately
    raise RuntimeError("use simulate_full")


def simulate_full(prompt: list[int], gen: list[int], min_match: int, copy_max: int):
    ctx = list(prompt)
    total = len(prompt) + len(gen)
    t = len(prompt)
    rounds = 0
    hit_rounds = 0
    accepted_total = 0
    draft_tokens = 0
    from_prompt = 0
    from_gen = 0
    while t < total:
        rounds += 1
        nxt = find_match(ctx, min_match)
        actual = gen[t - len(prompt):]
        if nxt < 0:
            # no draft -> emit the actual token
            ctx.append(actual[0])
            t += 1
            continue
        # draft up to copy_max tokens following the match (within context only)
        start = nxt
        draft = ctx[start:start + copy_max]
        if not draft:
            ctx.append(actual[0])
            t += 1
            continue
        draft_tokens += len(draft)
        a = 0
        while a < len(draft) and a < len(actual) and draft[a] == actual[a]:
            a += 1
        if a > 0:
            hit_rounds += 1
            accepted_total += a
            if start < len(prompt):
                from_prompt += a
            else:
                from_gen += a
        emitted = a + (1 if a < len(actual) else 0)
        # append accepted tokens + the bonus/actual token
        for k in range(a):
            ctx.append(draft[k])
            t += 1
        if t < total:
            ctx.append(actual[a])
            t += 1
    return {
        "rounds": rounds,
        "hit_rounds": hit_rounds,
        "accepted": accepted_total,
        "draft_tokens": draft_tokens,
        "from_prompt": from_prompt,
        "from_gen": from_gen,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--min-match", type=int, default=4)
    ap.add_argument("--copy-max", type=int, default=7)
    ap.add_argument("--json", help="write results as JSON")
    args = ap.parse_args()
    cases = sorted(glob.glob(os.path.join(args.dir, "*.ids")))
    if not cases:
        print("no *.ids cases in", args.dir)
        return 2
    results = []
    print(
        f"{'case':<16} {'gen':>4} {'rounds':>6} {'emit/rd':>7} {'hit%':>6} {'acc':>4} "
        f"{'draft':>5} {'acc%':>5} {'mtp_rd':>6} {'vs_mtp':>6}"
    )
    for ids_path in cases:
        name = os.path.splitext(os.path.basename(ids_path))[0]
        log_path = os.path.join(args.dir, name + ".log")
        if not os.path.exists(log_path):
            continue
        prompt = parse_ids(ids_path)
        gen = parse_steps(log_path)
        if not gen:
            continue
        r = simulate_full(prompt, gen, args.min_match, args.copy_max)
        mtp = parse_mtp_rounds(os.path.join(args.dir, name + "_mtp.log"))
        mtp_rounds = mtp[0] if mtp else 0
        vs = (mtp_rounds / r["rounds"]) if mtp and r["rounds"] else float("nan")
        hit = 100.0 * r["hit_rounds"] / r["rounds"] if r["rounds"] else 0.0
        accp = 100.0 * r["accepted"] / r["draft_tokens"] if r["draft_tokens"] else 0.0
        r.update(
            {
                "case": name,
                "prompt": len(prompt),
                "gen": len(gen),
                "emit_per_round": len(gen) / r["rounds"] if r["rounds"] else 0.0,
                "hit_pct": hit,
                "acc_pct": accp,
                "mtp_rounds": mtp_rounds,
                "vs_mtp": vs,
            }
        )
        results.append(r)
        print(
            f"{name:<16} {len(gen):>4} {r['rounds']:>6} {r['emit_per_round']:>7.2f} {hit:>5.1f}% "
            f"{r['accepted']:>4} {r['draft_tokens']:>5} {accp:>4.1f}% {mtp_rounds:>6} "
            f"{('%.2fx' % vs) if mtp else '   -'}"
        )

    if results:
        tot_gen = sum(x["gen"] for x in results)
        tot_rounds = sum(x["rounds"] for x in results)
        tot_hit = sum(x["hit_rounds"] for x in results)
        tot_acc = sum(x["accepted"] for x in results)
        tot_draft = sum(x["draft_tokens"] for x in results)
        print(
            f"\nTOTAL: {tot_gen} tokens in {tot_rounds} rounds = {tot_gen / max(tot_rounds,1):.2f} emitted/round; "
            f"hit {100.0 * tot_hit / max(tot_rounds,1):.1f}% of rounds; accepted {tot_acc}/{tot_draft} drafted tokens "
            f"({100.0 * tot_acc / max(tot_draft,1):.1f}%)"
        )
    if args.json:
        import json

        open(args.json, "w", encoding="utf-8").write(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
