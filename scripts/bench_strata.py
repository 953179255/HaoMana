"""Head-to-head: same prompt as bench.py, sent to Strata's OpenAI endpoint.

Measures wall TTFT and engine-reported prefill from the stream, mirroring the
Aila bench (filler 400 -> 7860 prompt tokens, greedy, 96 generated).
"""
import json
import sys
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8082
GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 96
FILLER = int(sys.argv[3]) if len(sys.argv) > 3 else 400


def build_prompt(filler_lines: int) -> str:
    body = []
    for i in range(filler_lines):
        body.append(
            f'Line {i}: the maintenance log for rack {i % 37} records routine checks only.')
    body.insert(filler_lines // 2,
                'Important: the door pass code is 7419. Keep it for later.')
    body.append('Question: what is the door pass code? Answer with the four digits, '
                'then continue with 120 numbered routine maintenance log lines, one per line, '
                'without stopping or adding explanations.')
    return '\n'.join(body)


def main() -> int:
    message = build_prompt(FILLER)
    payload = {
        'model': 'qwen4-35b-a3b-ud-iq4_xs',
        'messages': [{'role': 'user', 'content': message}],
        'max_tokens': GEN,
        'temperature': 0,
        'stream': True,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    req = urllib.request.Request(
        f'http://127.0.0.1:{PORT}/v1/chat/completions',
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.perf_counter()
    ttft = None
    first_text = None
    text_parts = []
    usage = None
    timings = None
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get('usage'):
                usage = obj['usage']
            if obj.get('timings'):
                timings = obj['timings']
            for ch in obj.get('choices', []):
                piece = (ch.get('delta') or {}).get('content') or ''
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                        first_text = piece
                    text_parts.append(piece)
    total = time.perf_counter() - t0
    answer = ''.join(text_parts)
    prompt_tokens = (usage or {}).get('prompt_tokens')
    completion_tokens = (usage or {}).get('completion_tokens')
    out = {
        'wall_s': round(total, 2),
        'ttft_ms': round(ttft * 1000) if ttft else None,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'answer_ok': '7419' in answer,
        'answer_head': answer[:60],
        'usage': usage,
        'timings': timings,
    }
    if prompt_tokens and ttft:
        out['prefill_tok_s_wall'] = round(prompt_tokens / ttft, 1)
    if completion_tokens and ttft and total > ttft:
        out['decode_tok_s_wall'] = round(completion_tokens / (total - ttft), 1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
