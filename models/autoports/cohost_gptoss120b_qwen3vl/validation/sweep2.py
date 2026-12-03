"""sweep2.py <base> <req.json> <tag> <msg_index> <frac1,frac2,..> [extra_k]: truncate message msg_index to frac of its chars; miss then hit."""
import json, sys
sys.path.insert(0, sys.argv[0].rsplit('/',1)[0])
from replay import post, garbage
base, f, tag, mi, fr = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), [float(x) for x in sys.argv[5].split(',')]
EX = int(sys.argv[6]) if len(sys.argv) > 6 else 0
d = json.load(open(f))['req']
for x in fr:
    q = json.loads(json.dumps(d)); c = q['messages'][mi]['content']; q['messages'][mi]['content'] = c[:int(len(c) * x)]
    q['messages'][-1]['content'] += ' x' * EX
    q['cache_salt'] = f'{tag}-{x}-{EX}'
    for kk in ('stream', 'stream_options', 'top_k', 'top_p', 'max_completion_tokens'): q.pop(kk, None)
    q['temperature'] = 0; q['max_tokens'] = 40
    out = []
    for rep in range(2):
        r = post(f'{base}/v1/chat/completions', q)
        m = r['choices'][0]['message']; out.append((m.get('reasoning_content') or m.get('reasoning') or '') + '|' + (m.get('content') or ''))
    n = r['usage']['prompt_tokens']; cached = (n - 1) // 64 * 64; al = cached - cached % 512; st = max(0, al - 2560)
    good = lambda t: t.startswith('The user') or t.startswith('We need') or t.startswith('We have') or t.startswith('We ')
    print(x, n, 'cached', cached, 'start', st, 'miss', 'ok' if good(out[0]) else 'BAD', 'hit', 'ok' if good(out[1]) else 'BAD', repr(out[1][:50]), flush=True)
