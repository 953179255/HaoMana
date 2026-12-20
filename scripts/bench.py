"""Aila B570 benchmark harness.

Runs Aila.exe on a controlled prompt with a sanitized environment, keeps the full
log, and prints/appends a one-line JSON summary.

Examples
  python bench.py --tag base --filler 60 --ctx 8192
  python bench.py --tag base --filler 400 --ctx 131072 --gen 128
  python bench.py --arms "A|B:AILA_Q4E_EXPERT_XMX_XE2=0" --order A B B A --filler 60
  python bench.py --tag prof --filler 60 --set AILA_PROFILE_Q4E_DECODE=1 --set AILA_PROFILE_Q4E_STAGES=0
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOG_DIR = ROOT / 'logs'
RESULT_FILE = ROOT / 'results' / 'results.jsonl'

DEFAULT_EXE = Path('../aila/Aila/build-dbg/Aila.exe')
MODEL = Path(os.environ.get('AILA_BENCH_MODEL', 'models/Qwen4-35B-A3B-BNB-NF4'))
DRAFT = Path(os.environ.get('AILA_BENCH_DRAFT', 'models/Qwen4-35B-A3B-Dflash2'))
ONEAPI_ROOT = Path(os.environ.get('ONEAPI_ROOT', '.'))

# Same base configuration as ../aila/runchat-b570-safe.bat
SAFE_ENV = {
    'AILA_Q4E_EXPERT_XMX_XE2': '1',
    'AUREX_GG_XE2_SLM': '1',
    'AILA_Q4E_PREFILL_EXPERT_XMX_C1_F32': '1',
    'AILA_Q4E_XMX_WS_RESERVE_ON_XE2': '1',
    'AILA_Q4E_HC_PREFILL_FUSED': '1',
    'AILA_DFLASH2_SWAP_INTERVAL': '0',
    'AILA_Q4E_VERIFY_SMALL_ROWS': '1',
}


def build_prompt(filler_lines: int) -> str:
    body = []
    for i in range(filler_lines):
        body.append(f'Line {i}: the maintenance log for rack {i % 37} records routine checks only.')
    body.insert(filler_lines // 2, 'Important: the door pass code is 7419. Keep it for later.')
    body.append('Question: what is the door pass code? Answer with the four digits, '
                'then continue with 120 numbered routine maintenance log lines, one per line, '
                'without stopping or adding explanations.')
    return '\n'.join(body)


def make_env(sets, unsets, no_safe):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith('AILA_') or key.startswith('AUREX_') or key.startswith('UR_L0') \
                or key.startswith('SYCL_') or key.startswith('ZE_'):
            env.pop(key, None)
    if not no_safe:
        env.update(SAFE_ENV)
    for key in unsets:
        env.pop(key, None)
    env.update(sets)
    env['PATH'] = os.pathsep.join((
        str(ONEAPI_ROOT / '2026.2' / 'bin'),
        str(ONEAPI_ROOT / 'compiler' / 'latest' / 'bin'),
        str(DEFAULT_EXE.parent),
        env['PATH'],
    ))
    return env


def parse_args_sets(values):
    sets = {}
    for v in values:
        if '=' not in v:
            raise SystemExit(f'--set expects KEY=VALUE, got {v!r}')
        k, val = v.split('=', 1)
        sets[k.strip()] = val.strip()
    return sets


def parse_arms(spec):
    arms = {}
    for part in spec.split('|'):
        if not part.strip():
            continue
        name, _, kv = part.partition(':')
        name = name.strip()
        sets = parse_args_sets([x for x in kv.split(',') if x.strip()]) if kv.strip() else {}
        unsets = []
        for k in list(sets):
            if sets[k] == '__unset__':
                unsets.append(k)
                del sets[k]
        arms[name] = (sets, unsets)
    return arms


RE_FULL = re.compile(r'Full prefill: (\d+) tokens')
RE_FINAL = re.compile(r'Prompt=(\d+) Generated=(\d+)(?: prefill=([\d.]+)ms decode=([\d.]+)ms \(([\d.]+) tok/s\))?[ |]*.*? in ([\d.]+) ms')
RE_PP = re.compile(r'pp iter (\d+): ([\d.]+) ms \(([\d.]+) tok/s\)')
RE_TG = re.compile(r'tg iter (\d+): ([\d.]+) ms \(([\d.]+) tok/s\)')


def run_once(args, tag, sets, unsets, payload_path, prompt_tokens_hint):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    log_path = LOG_DIR / f'{stamp}-{tag}.log'
    cmd = [str(args.exe), '-m', str(MODEL), '-s', str(args.ctx), '--temperature', '0',
           '--max-new-tokens', str(args.gen)]
    if args.bench:
        cmd += ['--bench', '--bench-pp', str(args.bench_pp), '--bench-tg', str(args.bench_tg),
                '--bench-iters', str(args.bench_iters), '--bench-warmup', str(args.bench_warmup),
                '--bench-greedy']
    else:
        cmd += ['--messages-json', str(payload_path), '--chat-stream-jsonl']
    if args.dflash:
        cmd += ['--dflash2-model', str(DRAFT)]
    if args.engine_args:
        cmd += args.engine_args
    env = make_env(sets, unsets, args.no_safe)
    started = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env=env)
    prefill_start = None
    first_delta = last_delta = None
    deltas = 0
    text = []
    final = None
    pp_iters, tg_iters = [], []
    extra_lines = []
    dflash_stats = None
    warm_ms = None
    load_ready_ms = None
    with log_path.open('wb') as log:
        for raw in proc.stdout:
            now = time.perf_counter() - started
            log.write(raw)
            log.flush()
            line = raw.decode('utf-8', errors='replace').rstrip('\r\n')
            if 'Engine ready!' in line and load_ready_ms is None:
                load_ready_ms = now * 1000.0
            m = re.search(r'\[Warmup\] Completed in ([\d.]+) ms', line)
            if m:
                warm_ms = float(m.group(1))
            if RE_FULL.search(line):
                prefill_start = now
            if line.startswith('{'):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get('type') == 'content_delta' and row.get('text'):
                    text.append(row['text'])
                    deltas += 1
                    if first_delta is None:
                        first_delta = now
                    last_delta = now
                continue
            if '[DFlash2 Stats]' in line:
                dflash_stats = line[line.index('[DFlash2]'):]
            m = RE_FINAL.search(line)
            if m:
                final = m
            m = RE_PP.search(line)
            if m:
                pp_iters.append(float(m.group(2)))
            m = RE_TG.search(line)
            if m:
                tg_iters.append(float(m.group(2)))
            if args.echo and ('[Q4E' in line or '[DFlash' in line or '[Bench]' in line
                              or 'pp iter' in line or 'tg iter' in line):
                extra_lines.append(line[:args.echo])
    code = proc.wait()
    wall = time.perf_counter() - started

    result = {
        'tag': tag, 'exit': code, 'log': str(log_path), 'env': sets, 'unset': unsets,
        'load_ready_ms': round(load_ready_ms, 0) if load_ready_ms else None,
        'warmup_ms': warm_ms, 'wall_s': round(wall, 2),
    }
    answer = ''.join(text).strip()
    result['answer'] = answer[:40].replace('\n', '\\n')
    result['answer_ok'] = ('7419' in answer) if prompt_tokens_hint else None
    if final:
        result['prompt_tokens'] = int(final.group(1))
        result['generated'] = int(final.group(2))
        result['engine_total_ms'] = float(final.group(6))
        if final.group(3):
            result['engine_prefill_ms'] = float(final.group(3))
            result['engine_decode_ms'] = float(final.group(4))
            result['engine_decode_tok_s'] = float(final.group(5))
    if first_delta is not None and prefill_start is not None and final:
        ttft = (first_delta - prefill_start) * 1000.0
        gen = int(final.group(2))
        result['ttft_ms'] = round(ttft, 0)
        if result.get('prompt_tokens') and ttft > 0:
            result['prefill_tok_s'] = round(result['prompt_tokens'] / (ttft / 1000.0), 1)
        if last_delta and last_delta > first_delta and gen > 1:
            result['decode_ms_per_tok'] = round((last_delta - first_delta) * 1000.0 / (gen - 1), 2)
            result['decode_tok_s'] = round((gen - 1) / (last_delta - first_delta), 2)
    if pp_iters:
        result['pp_ms'] = pp_iters
        result['pp_tok_s'] = [round(float(args.bench_pp) / (x / 1000.0), 1) for x in pp_iters]
    if tg_iters:
        result['tg_ms'] = tg_iters
        result['tg_tok_s'] = [round(float(args.bench_tg) / (x / 1000.0), 2) for x in tg_iters]
    if dflash_stats:
        result['dflash_stats'] = dflash_stats
    if extra_lines:
        result['echo'] = extra_lines
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', type=Path, default=DEFAULT_EXE)
    ap.add_argument('--tag', default='run')
    ap.add_argument('--filler', type=int, default=60)
    ap.add_argument('--text-file', type=Path, default=None,
                    help='use this UTF-8 text as the prompt body (repeat/truncate to --text-chars)')
    ap.add_argument('--text-chars', type=int, default=0, help='target prompt body length in chars')
    ap.add_argument('--ctx', type=int, default=8192)
    ap.add_argument('--gen', type=int, default=128)
    ap.add_argument('--dflash', action='store_true')
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--bench-pp', type=int, default=1024)
    ap.add_argument('--bench-tg', type=int, default=128)
    ap.add_argument('--bench-iters', type=int, default=3)
    ap.add_argument('--bench-warmup', type=int, default=1)
    ap.add_argument('--set', action='append', default=[], help='KEY=VALUE (repeatable)')
    ap.add_argument('--unset', action='append', default=[], help='KEY (repeatable)')
    ap.add_argument('--no-safe', action='store_true', help='do not apply the B570 safe env')
    ap.add_argument('--arms', default=None, help='"A|B:KEY=V,KEY2=__unset__" named env arms')
    ap.add_argument('--order', nargs='*', default=None, help='arm names to run in order')
    ap.add_argument('--echo', type=int, default=0, help='print [Q4E]/[DFlash] lines up to N chars')
    ap.add_argument('--engine-args', nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    args.engine_args = [a for a in args.engine_args if a != '--']

    payload_path = ROOT / 'results' / 'payload.json'
    prompt_tokens_hint = True
    if not args.bench:
        (ROOT / 'results').mkdir(parents=True, exist_ok=True)
        if args.text_file:
            body = args.text_file.read_text(encoding='utf-8', errors='replace')
            if args.text_chars > 0:
                reps = (args.text_chars // max(1, len(body))) + 1
                body = (body * reps)[:args.text_chars]
            message = body + '\n\nSummarize the text above in five numbered points.'
            prompt_tokens_hint = False
        else:
            message = build_prompt(args.filler)
        payload = {'messages': [{'role': 'user', 'content': message}], 'max_tokens': args.gen,
                   'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}
        payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')

    if args.arms:
        arms = parse_arms(args.arms)
        order = args.order or list(arms)
        runs = [(f'{args.tag}-{name}', *arms[name]) for name in order]
    else:
        base_sets = parse_args_sets(args.set)
        base_unsets = [k for k in list(base_sets) if base_sets[k] == '__unset__']
        for k in base_unsets:
            del base_sets[k]
        base_unsets += args.unset
        runs = [(args.tag, base_sets, base_unsets)]

    for tag, sets, unsets in runs:
        res = run_once(args, tag, sets, unsets, payload_path, prompt_tokens_hint)
        RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with RESULT_FILE.open('a', encoding='utf-8') as f:
            f.write(json.dumps(res, ensure_ascii=False) + '\n')
        brief = {k: v for k, v in res.items() if k not in ('echo', 'env', 'unset', 'log', 'dflash_stats')}
        print(json.dumps(brief, ensure_ascii=False), flush=True)
        if res.get('dflash_stats'):
            print('  ' + res['dflash_stats'], flush=True)
        for line in res.get('echo', []):
            print('  ' + line, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
