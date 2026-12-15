#!/usr/bin/env python3
"""Offline MoE expert-cache policy simulator (P3).

Input: a route trace written by `haomana-native` / `gpu_gen` with
`HAOMANA_ROUTE_TRACE=<path>`: for every token and every layer, the `topk`
selected expert ids as u8 in routing order (L * K bytes per token).

The simulator replays the trace against several cache policies and reports
hit rate, evictions per 1k tokens, misses/token and admissions/token (the
admission count is the H2D traffic proxy: each admission stages one expert).

Usage:
  python tools/route_sim.py tools/trace_t0.7_520.bin [--slots 3072] [--layers 40]
                            [--topk 8] [--experts 256] [--skip 0]
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque


def load_trace(path: str, layers: int, topk: int) -> list[list[list[int]]]:
    data = open(path, "rb").read()
    per_tok = layers * topk
    ntok = len(data) // per_tok
    trace = []
    for t in range(ntok):
        base = t * per_tok
        tok = []
        for l in range(layers):
            off = base + l * topk
            tok.append(list(data[off:off + topk]))
        trace.append(tok)
    return trace


class ClockCache:
    """Global/per-layer clock cache with optional heat admission + pinning."""

    def __init__(self, slots: int, layers: int, experts: int, admit_threshold: int = 0,
                 admit_max: int = 0, pin_ratio: float = 0.0, decay: float = 1.0,
                 decay_every: int = 32, rebalance_every: int = 0, heat_mode: str = "int"):
        self.slots = slots
        self.layers = layers
        self.experts = experts
        self.admit_threshold = admit_threshold
        self.admit_max = admit_max
        self.pin_ratio = pin_ratio
        self.decay = decay
        self.decay_every = decay_every
        self.rebalance_every = rebalance_every
        self.heat_mode = heat_mode
        # per-layer quotas
        base = slots // layers
        rem = slots - base * layers
        self.quota = [base + (1 if l < rem else 0) for l in range(layers)]
        # state: global slot arrays
        self.map: dict[int, int] = {}
        self.key: list[int] = [-1] * slots
        self.ref: list[bool] = [False] * slots
        self.pinned: list[bool] = [False] * slots
        self.hand = 0
        # per-layer slot ranges
        self.start = [0] * layers
        acc = 0
        for l in range(layers):
            self.start[l] = acc
            acc += self.quota[l]
        self.heat = [[0.0] * experts for _ in range(layers)]
        self.tok = 0
        self.admit_left = admit_max

    # --- heat -----------------------------------------------------------
    def bump_heat(self, layer: int, e: int) -> None:
        if self.heat_mode == "int":
            self.heat[layer][e] = min(65535.0, self.heat[layer][e] + 1.0)
        else:
            self.heat[layer][e] += 1.0

    def decay_heat(self) -> None:
        if self.heat_mode == "int":
            for l in range(self.layers):
                h = self.heat[l]
                for e in range(self.experts):
                    h[e] = float(int(h[e]) >> 1)
        else:
            d = self.decay
            for l in range(self.layers):
                h = self.heat[l]
                for e in range(self.experts):
                    h[e] *= d

    # --- clock eviction inside a layer's slot range ---------------------
    def find_victim(self, layer: int, used: set[int]) -> int:
        s0 = self.start[layer]
        q = self.quota[layer]
        hand = self.hand % q if q else 0
        # two passes: clear ref bits, then pick an unpinned cold slot
        for _pass in range(2):
            for _ in range(q):
                s = s0 + (hand % q)
                hand += 1
                if s in used or self.pinned[s]:
                    continue
                if self.ref[s]:
                    self.ref[s] = False
                    continue
                self.hand = hand
                return s
        # fallback: allow evicting a pinned slot only when nothing else exists
        for _ in range(q):
            s = s0 + (hand % q)
            hand += 1
            if s not in used:
                self.hand = hand
                return s
        self.hand = hand
        return -1

    def insert(self, layer: int, e: int, used: set[int]) -> tuple[bool, bool]:
        """Returns (inserted, evicted)."""
        slot = self.find_victim(layer, used)
        if slot < 0:
            return False, False
        evicted = self.key[slot] != -1
        if evicted:
            del self.map[self.key[slot]]
        key = (layer << 8) | e
        self.map[key] = slot
        self.key[slot] = key
        self.ref[slot] = True
        self.pinned[slot] = False
        used.add(slot)
        return True, evicted

    def rebalance(self) -> None:
        """Re-pin top-heat experts per layer (whole switch, every interval)."""
        for l in range(self.layers):
            q = self.quota[l]
            npin = int(q * self.pin_ratio)
            s0 = self.start[l]
            # unpin all
            for s in range(s0, s0 + q):
                self.pinned[s] = False
            if npin <= 0:
                continue
            order = sorted(range(self.experts), key=lambda e: -self.heat[l][e])
            chosen = [e for e in order[:npin] if self.heat[l][e] > 0]
            used: set[int] = set()
            # keep already-cached chosen ones
            for e in chosen:
                key = (l << 8) | e
                s = self.map.get(key)
                if s is not None:
                    self.pinned[s] = True
                    self.ref[s] = True
                    used.add(s)
            # admit missing chosen ones into non-pinned slots
            for e in chosen:
                key = (l << 8) | e
                if key in self.map:
                    continue
                slot = self.find_victim(l, used)
                if slot < 0:
                    break
                if self.key[slot] != -1:
                    del self.map[self.key[slot]]
                self.map[key] = slot
                self.key[slot] = key
                self.ref[slot] = True
                self.pinned[slot] = True
                used.add(slot)

    def run(self, trace: list[list[list[int]]], stats: dict) -> None:
        for tok in trace:
            self.tok += 1
            self.admit_left = self.admit_max if self.admit_max > 0 else 10 ** 9
            if self.rebalance_every and self.tok % self.rebalance_every == 0:
                self.rebalance()
            for l, sels in enumerate(tok):
                used: set[int] = set()
                for e in sels:
                    self.bump_heat(l, e)
                    key = (l << 8) | e
                    slot = self.map.get(key)
                    if slot is not None:
                        self.ref[slot] = True
                        used.add(slot)
                        stats["hits"] += 1
                        continue
                    stats["misses"] += 1
                    if self.admit_threshold <= 0:
                        ok_admit = True
                    else:
                        ok_admit = self.admit_left > 0 and self.heat[l][e] >= self.admit_threshold
                    if ok_admit:
                        ins, ev = self.insert(l, e, used)
                        if ins:
                            stats["admits"] += 1
                            if ev:
                                stats["evictions"] += 1
                            if self.admit_max > 0:
                                self.admit_left -= 1
            if self.heat_mode != "int" and self.decay_every and self.tok % self.decay_every == 0:
                self.decay_heat()
            elif self.heat_mode == "int" and self.decay_every and self.tok % self.decay_every == 0:
                self.decay_heat()


class LruCache:
    def __init__(self, slots: int, layers: int, per_layer: bool):
        self.per_layer = per_layer
        self.slots = slots
        if per_layer:
            base = slots // layers
            rem = slots - base * layers
            self.cap = [base + (1 if l < rem else 0) for l in range(layers)]
            self.d = [OrderedDict() for _ in range(layers)]
        else:
            self.cap = [slots]
            self.d = [OrderedDict()]

    def run(self, trace, stats):
        for tok in trace:
            for l, sels in enumerate(tok):
                li = l if self.per_layer else 0
                d = self.d[li]
                cap = self.cap[li]
                for e in sels:
                    key = (l << 8) | e
                    if key in d:
                        d.move_to_end(key)
                        stats["hits"] += 1
                    else:
                        stats["misses"] += 1
                        d[key] = True
                        stats["admits"] += 1
                        if len(d) > cap:
                            d.popitem(last=False)
                            stats["evictions"] += 1


def report(name: str, stats: dict, ntok: int) -> dict:
    req = stats["hits"] + stats["misses"]
    row = {
        "policy": name,
        "hit_rate": stats["hits"] / req if req else 0.0,
        "miss_per_tok": stats["misses"] / ntok,
        "evict_per_1k": stats["evictions"] / ntok * 1000.0,
        "admit_per_tok": stats["admits"] / ntok,
    }
    print(
        f"{name:<44} hit={row['hit_rate']*100:6.2f}%  miss/tok={row['miss_per_tok']:6.2f}  "
        f"evict/1k={row['evict_per_1k']:8.1f}  admit/tok={row['admit_per_tok']:6.2f}"
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--slots", type=int, default=3072)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--skip", type=int, default=0, help="skip first N warmup tokens")
    args = ap.parse_args()

    trace = load_trace(args.trace, args.layers, args.topk)[args.skip:]
    ntok = len(trace)
    print(f"trace: {args.trace}  tokens={ntok} (skip {args.skip}) layers={args.layers} topk={args.topk} slots={args.slots}")

    def zero():
        return {"hits": 0, "misses": 0, "evictions": 0, "admits": 0}

    results = []

    # current engine streaming policy: global clock, insert on every miss
    st = zero()
    ClockCache(args.slots, args.layers, args.experts, admit_threshold=0).run(trace, st)
    results.append(report("clock_lru (current streaming)", st, ntok))

    st = zero()
    LruCache(args.slots, args.layers, per_layer=False).run(trace, st)
    results.append(report("lru_global", st, ntok))

    st = zero()
    LruCache(args.slots, args.layers, per_layer=True).run(trace, st)
    results.append(report("per_layer_lru (quota)", st, ntok))

    # P2 implementation: heat>=2 admission, clock eviction, budget 64/token, decay >>1 / 32 tok
    for thr, amax in [(2, 16), (2, 64), (1, 64)]:
        st = zero()
        ClockCache(args.slots, args.layers, args.experts, admit_threshold=thr, admit_max=amax,
                   decay_every=32, heat_mode="int").run(trace, st)
        results.append(report(f"heat_admit thr={thr} budget={amax} (P2)", st, ntok))

    # per-layer quota + heat admission + pinning sweeps
    for pin in [0.0, 0.1, 0.2, 0.3, 0.4]:
        for interval in [64, 256]:
            st = zero()
            ClockCache(args.slots, args.layers, args.experts, admit_threshold=2, admit_max=10 ** 9,
                       pin_ratio=pin, decay=0.98, decay_every=32, rebalance_every=interval,
                       heat_mode="float").run(trace, st)
            results.append(report(f"quota_heat_pin pin={pin:.1f} iv={interval} decay=.98", st, ntok))

    for decay in [0.95, 0.99]:
        st = zero()
        ClockCache(args.slots, args.layers, args.experts, admit_threshold=2, admit_max=10 ** 9,
                   pin_ratio=0.3, decay=decay, decay_every=32, rebalance_every=128,
                   heat_mode="float").run(trace, st)
        results.append(report(f"quota_heat_pin pin=0.3 iv=128 decay={decay}", st, ntok))


if __name__ == "__main__":
    main()
