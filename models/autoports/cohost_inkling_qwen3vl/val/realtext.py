"""One-user served decode on real text, the Inkling card's method: math / code / chat as 300-token prompts
(~/.cache/inkling2/fixtures/texts.json), 256 tokens, ignore_eos, streamed; decode tok/s = 1 / TPOT, median of 5 runs
per text, then the mean of the three texts.   usage: python3 realtext.py <port> [temps=1,0]"""
import json, os, statistics, sys, time, urllib.request
PORT = int(sys.argv[1])
TEMPS = [float(t) for t in (sys.argv[2] if len(sys.argv) > 2 else "1,0").split(",")]
MODEL = os.environ.get("MODEL", "thinkingmachines/Inkling-2-Mini")
T = json.load(open(os.path.expanduser("~/.cache/inkling2/fixtures/texts.json")))


def run(ids, temp):
    body = {"model": MODEL, "prompt": ids, "max_tokens": 256, "temperature": temp, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"http://localhost:{PORT}/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; n = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                n = d["usage"]["completion_tokens"]
            if d["choices"] and d["choices"][0].get("text") and ttft is None:
                ttft = time.perf_counter() - t0
    e2e = time.perf_counter() - t0
    return ttft, (e2e - ttft) / (n - 1)


for temp in TEMPS:
    run(T["math_gsm8k"][:300], temp)  # warm-up
    rates = []
    for name in ("math_gsm8k", "code_mbpp", "chat_english"):
        tp = [run(T[name][:300], temp) for _ in range(5)]
        r = statistics.median(1 / t for _, t in tp)
        rates.append(r)
        print(f"T={temp:g} {name:14s} TTFT {statistics.median(a for a, _ in tp)*1e3:7.1f} ms  {r:6.1f} tok/s", flush=True)
    print(f"T={temp:g} mean of 3 texts: {sum(rates)/3:.1f} tok/s", flush=True)
