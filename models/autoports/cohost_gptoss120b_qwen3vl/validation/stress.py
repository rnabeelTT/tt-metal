"""stress.py <base> <cap.jsonl> <conc> <salt> [max_tokens]: replay captured chat requests concurrently (sampled params as captured)."""
import json, sys, threading, queue, time
sys.path.insert(0, sys.argv[0].rsplit('/',1)[0])
from replay import post, garbage
base, cap, conc, salt = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
mt = int(sys.argv[5]) if len(sys.argv) > 5 else 512
recs = [json.loads(l) for l in open(cap)]
recs = [r['req'] for r in recs if r['path'].endswith('chat/completions') and r.get('req')]
q = queue.Queue()
for i, r in enumerate(recs): q.put((i, r))
bad = []; n = [0]
def w():
    while True:
        try: i, r = q.get_nowait()
        except queue.Empty: return
        r = dict(r); r.pop('stream', None); r.pop('max_completion_tokens', None); r['max_tokens'] = mt
        if salt != '-': r['cache_salt'] = salt
        try:
            o = post(f'{base}/v1/chat/completions', r)
            m = o['choices'][0]['message']; c = (m.get('content') or '')
            rs = m.get('reasoning_content') or m.get('reasoning') or ''
            g = ('<|endoftext|>' in c) or ('<|reserved' in c) or (not m.get('tool_calls') and not c.strip() and not rs.strip())
            n[0] += 1
            if g or garbage(rs[:300]): bad.append(i); print('BAD', i, o['usage']['prompt_tokens'], repr((rs[:80], c[:80])), flush=True)
        except Exception as e:
            print('ERR', i, e, flush=True)
ts = [threading.Thread(target=w) for _ in range(conc)]; [t.start() for t in ts]; [t.join() for t in ts]
print('done', n[0], 'bad', len(bad), bad, flush=True)
