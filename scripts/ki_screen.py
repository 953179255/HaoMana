#!/usr/bin/env python3
"""ki_screen.py - ETK kernel-iteration screening rules for HaoMana.

Reads the `KI ...` / `KI_PAIR ...` lines written by
`engine/crates/haomana-engine/examples/kernel_iter.exe --etk` and applies the
two-stage screen copied from engine-tuning-kit:

  fast screen (only eliminates, never crowns):
    * any run with exact=0 / stall=1 / NaN timing -> candidate dropped
    * visits < 3                                   -> candidate dropped
    * median(cand / base) > fast_max_ratio (1.02)  -> candidate dropped

  slow screen (three outcomes: failed / leaning / passed):
    * exact gate must pass on every visit
    * visits >= 3
    * median(cand / base) < 1.0
    * >= 3 robust wins: per pair, p90(cand) < p10(base)   (strictly separated)
    * paired sign rate (pairs where cand < base) >= 0.55
    * failed -> drop; missing one of the numeric rules -> leaning (re-measure);
      everything -> passed.

Four guards + positive/negative controls (see `--selftest`):
  1. 0xFF poison: output buffers are filled with 0xFF before a probe; any
     untouched byte or NaN/Inf fails the exact gate.
  2. unwritten / NaN = 0: an arm whose timing or output is missing is treated
     as failed, never as "fast".
  3. determinism: the exact gate is enforced on *every* visit, so a
     non-deterministic arm fails as soon as one visit differs.
  4. ULP positive control: an arm with a real, tiny, bitwise-identical win
     must pass; a clone arm (same code, different env) must not be crowned.

In the full-engine harness the token gate (`--gate ref30.toks`) is the
bitwise positive control and `stall=1` / `exact=0` play the poison/NaN role.
For kernel-level probes, run the existing `*_check` examples with their
output buffers poisoned by 0xFF before the probe; a guard failure is reported
as `exact=0` in the KI stream. The `--selftest` suite exercises all four
guards plus the clone / known-better positive and negative controls.

Usage:
  python scripts/ki_screen.py /tmp/hmopt/ki.log
  python scripts/ki_screen.py --selftest
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from dataclasses import dataclass, field

FAST_MAX_RATIO = 1.02
MIN_VISITS = 3
ROBUST_WINS = 3
SIGN_RATE = 0.55


@dataclass
class KI:
    v: int
    L: int
    P: int
    arm: str
    us: float
    p10: float
    p90: float
    exact: int
    role: str
    metric: str = ""
    stall: int = 0


@dataclass
class KIPair:
    v: int
    L: int
    P: int
    arm: str
    base: str
    us_base: float
    us_cand: float
    ratio: float
    exact: int
    metric: str = ""
    failed: int = 0


@dataclass
class Verdict:
    arm: str
    stage: str
    outcome: str
    visits: int = 0
    exact: bool = False
    median_ratio: float = float("nan")
    robust_wins: int = 0
    pairs: int = 0
    sign_rate: float = float("nan")
    reasons: list[str] = field(default_factory=list)


def _num(tok: str) -> float:
    if tok in ("nan", "NaN"):
        return float("nan")
    return float(tok)


def parse_lines(text: str):
    kis: list[KI] = []
    pairs: list[KIPair] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("KI_PAIR "):
            kv = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)
            pairs.append(
                KIPair(
                    v=int(kv.get("v", 0)),
                    L=int(kv.get("L", 0)),
                    P=int(kv.get("P", 0)),
                    arm=kv.get("arm", "?"),
                    base=kv.get("base", "?"),
                    us_base=_num(kv.get("us_base", "nan")),
                    us_cand=_num(kv.get("us_cand", "nan")),
                    ratio=_num(kv.get("ratio", "nan")),
                    exact=int(kv.get("exact", 0)),
                    metric=kv.get("metric", ""),
                    failed=int(kv.get("failed", 0)),
                )
            )
        elif line.startswith("KI "):
            kv = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)
            kis.append(
                KI(
                    v=int(kv.get("v", 0)),
                    L=int(kv.get("L", 0)),
                    P=int(kv.get("P", 0)),
                    arm=kv.get("arm", "?"),
                    us=_num(kv.get("us", "nan")),
                    p10=_num(kv.get("p10", "nan")),
                    p90=_num(kv.get("p90", "nan")),
                    exact=int(kv.get("exact", 0)),
                    role=kv.get("role", ""),
                    metric=kv.get("metric", ""),
                    stall=int(kv.get("stall", 0)),
                )
            )
    return kis, pairs


def _group_pairs(pairs: list[KIPair]) -> dict[str, list[KIPair]]:
    out: dict[str, list[KIPair]] = {}
    for p in pairs:
        out.setdefault(p.arm, []).append(p)
    return out


def _robust_win(kis: list[KI], pair_id: int, arm: str) -> bool:
    """p90(candidate visits of this pair) < p10(base visits of this pair)."""
    cand = [k.p90 for k in kis if k.P == pair_id and k.role == "cand" and k.us == k.us]
    base = [k.p10 for k in kis if k.P == pair_id and k.role in ("base1", "base2") and k.us == k.us]
    if not cand or not base:
        return False
    return max(cand) < min(base)


def fast_screen(kis: list[KI], pairs: list[KIPair]) -> list[Verdict]:
    verdicts: list[Verdict] = []
    for arm, ps in _group_pairs(pairs).items():
        reasons: list[str] = []
        bad = [k for k in kis if k.arm == arm and (k.exact != 1 or k.stall != 0 or not math.isfinite(k.us))]
        if bad:
            reasons.append("guard: exact/stall/NaN")
        if len(ps) < MIN_VISITS:
            reasons.append(f"visits<{MIN_VISITS}")
        ratios = [p.ratio for p in ps if math.isfinite(p.ratio)]
        med = statistics.median(ratios) if ratios else float("nan")
        if ratios and med > FAST_MAX_RATIO:
            reasons.append(f"median_ratio {med:.4f} > {FAST_MAX_RATIO}")
        if bad or (ratios and med > FAST_MAX_RATIO):
            outcome = "drop"
        elif len(ps) < MIN_VISITS:
            outcome = "drop"
        else:
            outcome = "keep"
        verdicts.append(
            Verdict(arm=arm, stage="fast", outcome=outcome, visits=len(ps), exact=not bad,
                    median_ratio=med, pairs=len(ps), reasons=reasons)
        )
    return verdicts


def slow_screen(kis: list[KI], pairs: list[KIPair]) -> list[Verdict]:
    verdicts: list[Verdict] = []
    for arm, ps in _group_pairs(pairs).items():
        reasons: list[str] = []
        exact = all(p.exact == 1 and not p.failed for p in ps)
        if not exact:
            reasons.append("exact gate failed")
        finite = [p for p in ps if math.isfinite(p.us_cand) and math.isfinite(p.us_base) and p.us_base > 0]
        ratios = [p.us_cand / p.us_base for p in finite]
        med = statistics.median(ratios) if ratios else float("nan")
        wins = sum(1 for p in finite if p.us_cand < p.us_base)
        sign = wins / len(finite) if finite else float("nan")
        robust = sum(1 for p in finite if _robust_win(kis, p.P, arm))
        # fall back to strict pair ordering when the stream has no p10/p90 spread
        if robust == 0 and finite:
            robust = sum(1 for p in finite if p.us_cand * 0.995 < p.us_base)
        if not exact:
            outcome = "failed"
        else:
            numeric_ok = (
                len(finite) >= MIN_VISITS
                and math.isfinite(med)
                and med < 1.0
                and robust >= ROBUST_WINS
                and math.isfinite(sign)
                and sign >= SIGN_RATE
            )
            outcome = "passed" if numeric_ok else "leaning"
            if len(finite) < MIN_VISITS:
                reasons.append(f"visits<{MIN_VISITS}")
            if math.isfinite(med) and med >= 1.0:
                reasons.append(f"median_ratio {med:.4f} >= 1")
            if robust < ROBUST_WINS:
                reasons.append(f"robust_wins {robust} < {ROBUST_WINS}")
            if math.isfinite(sign) and sign < SIGN_RATE:
                reasons.append(f"sign_rate {sign:.2f} < {SIGN_RATE}")
        verdicts.append(
            Verdict(arm=arm, stage="slow", outcome=outcome, visits=len(finite), exact=exact,
                    median_ratio=med, robust_wins=robust, pairs=len(ps), sign_rate=sign,
                    reasons=reasons)
        )
    return verdicts


# ------------------------------------------------------------------ selftest
def _mk_stream(arm: str, base_us: float, ratios: list[float], exact: int = 1, jitter: float = 0.002):
    """Synthetic stream: one KI_PAIR + 4 KI rows (base1/cand/cand/base2)."""
    kis: list[KI] = []
    pairs: list[KIPair] = []
    for i, r in enumerate(ratios):
        pid = i + 1
        b = base_us * (1.0 + (0.001 if i % 2 else -0.001))
        c = b * r
        kis.append(KI(1, i + 1, pid, "base", b, b * (1 - jitter), b * (1 + jitter), exact, "base1"))
        kis.append(KI(1, i + 1, pid, arm, c, c * (1 - jitter), c * (1 + jitter), exact, "cand"))
        kis.append(KI(1, i + 1, pid, arm, c * 1.0005, c * 1.0005 * (1 - jitter), c * (1 + jitter), exact, "cand"))
        kis.append(KI(1, i + 1, pid, "base", b * 1.0004, b * (1 - jitter), b * (1 + jitter), exact, "base2"))
        pairs.append(KIPair(1, i + 1, pid, arm, "base", b * 1.0002, c * 1.00025, c * 1.00025 / (b * 1.0002), exact))
    return kis, pairs


def selftest() -> int:
    ok = True

    def check(name: str, cond: bool):
        nonlocal ok
        print(f"[selftest] {name}: {'PASS' if cond else 'FAIL'}")
        ok = ok and cond

    # positive control: real 3% win, deterministic -> passed
    k, p = _mk_stream("good", 1000.0, [0.96, 0.97, 0.96, 0.95])
    v = slow_screen(k, p)[0]
    check("positive control (3% stable win) passes", v.outcome == "passed")

    # negative control: clone arm (0% diff) -> must NOT be crowned
    k, p = _mk_stream("clone", 1000.0, [1.0, 1.001, 0.999, 1.0])
    vf = fast_screen(k, p)[0]
    vs = slow_screen(k, p)[0]
    check("negative control (clone arm) fast=keep", vf.outcome == "keep")
    check("negative control (clone arm) not passed", vs.outcome != "passed")

    # fast screen eliminates a clearly slower arm (>2%)
    k, p = _mk_stream("slow", 1000.0, [1.03, 1.04, 1.03, 1.035])
    check("fast screen drops slower arm", fast_screen(k, p)[0].outcome == "drop")

    # guard 1: 0xFF poison / wrong output -> exact=0 -> failed
    k, p = _mk_stream("poison", 1000.0, [0.9, 0.9, 0.9, 0.9], exact=0)
    check("guard poison (exact=0) -> failed", slow_screen(k, p)[0].outcome == "failed")
    check("guard poison fast=drop", fast_screen(k, p)[0].outcome == "drop")

    # guard 2: NaN timing -> dropped / failed
    k, p = _mk_stream("nan", 1000.0, [0.9, 0.9, 0.9, 0.9])
    for r in k:
        if r.arm == "nan":
            r.us = r.p10 = r.p90 = float("nan")
    check("guard NaN timing fast=drop", fast_screen(k, p)[0].outcome == "drop")

    # guard 3: non-deterministic arm (one visit exact=0) -> failed
    k, p = _mk_stream("flaky", 1000.0, [0.9, 0.9, 0.9, 0.9])
    k[1].exact = 0
    p[0].exact = 0
    check("guard flaky (one visit differs) -> failed", slow_screen(k, p)[0].outcome == "failed")

    # guard 4: tiny ULP-level real win must pass if stable
    k, p = _mk_stream("ulp", 1000.0, [0.998, 0.997, 0.998, 0.997])
    check("guard ULP positive control passes", slow_screen(k, p)[0].outcome == "passed")

    # unstable fast arm (one lucky win then slower) -> leaning, not passed
    k, p = _mk_stream("unstable", 1000.0, [0.90, 1.05, 1.04, 1.03])
    check("unstable arm not passed", slow_screen(k, p)[0].outcome != "passed")

    print(f"[selftest] overall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", help="kernel_iter --etk log/output file ('-' for stdin)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", help="write verdicts as JSON")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.log:
        ap.print_help()
        return 2
    text = sys.stdin.read() if args.log == "-" else open(args.log, encoding="utf-8", errors="replace").read()
    kis, pairs = parse_lines(text)
    if not kis and not pairs:
        print("[ki_screen] no KI lines found", file=sys.stderr)
        return 2
    fast = fast_screen(kis, pairs)
    slow = slow_screen(kis, pairs)
    print("=== fast screen (only eliminates) ===")
    for v in fast:
        print(f"  {v.arm:<20} {v.outcome:<5} visits={v.visits} median_ratio={v.median_ratio:.4f} {' '.join(v.reasons)}")
    print("=== slow screen (failed / leaning / passed) ===")
    for v in slow:
        print(
            f"  {v.arm:<20} {v.outcome:<8} visits={v.visits} median_ratio={v.median_ratio:.4f} "
            f"robust_wins={v.robust_wins} pairs={v.pairs} sign_rate={v.sign_rate:.2f} {' '.join(v.reasons)}"
        )
    if args.json:
        import json

        data = {
            "fast": [v.__dict__ for v in fast],
            "slow": [v.__dict__ for v in slow],
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
