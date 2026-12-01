"""One long-context request: <n> random token ids through /v1/completions, 32 tokens out, greedy; prints TTFT/E2E.
usage: python3 long.py <port> <n_tokens>"""
import json, os, random, sys, time, urllib.request
port, n = int(sys.argv[1]), int(sys.argv[2])
r = random.Random(n)
body = {"model": os.environ.get("MODEL", "thinkingmachines/Inkling-2-Mini"), "prompt": [r.randint(1000, 150000) for _ in range(n)],
        "max_tokens": 32, "temperature": 0, "ignore_eos": True, "stream": True}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
t0 = time.time(); ttft = None; text = ""
with urllib.request.urlopen(req, timeout=7200) as resp:
    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d["choices"] and d["choices"][0].get("text"):
            ttft = ttft or time.time() - t0
            text += d["choices"][0]["text"]
print(json.dumps({"prompt_tokens": n, "ttft_s": round(ttft, 1), "e2e_s": round(time.time() - t0, 1), "text": text[:120]}), flush=True)
