"""gpt-oss-120b checks through the OpenAI API.
  llm_probe.py greedy <base> <out.json>        8 fixed prompts, temperature 0, 200 tokens (/v1/completions, raw text)
  llm_probe.py cmp <a.json> <b.json>
  llm_probe.py tools <base>                    tool call + reasoning_effort low/high on chat completions
"""
import json, sys, time, urllib.request

MODEL = "openai/gpt-oss-120b"
PROMPTS = [
    "The capital of Australia is",
    "Write a Python function that returns the n-th Fibonacci number.\n\ndef fib(n):",
    "Explain in two sentences why the sky is blue.",
    "List the first ten prime numbers:",
    "Translate to French: 'The weather is nice today and we are going to the beach.'",
    "Q: A train travels 120 km in 1.5 hours. What is its average speed?\nA:",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
    "The three laws of thermodynamics are",
]


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def greedy(base, out):
    res = []
    for p in PROMPTS:
        r = post(f"{base}/v1/completions", {"model": MODEL, "prompt": p, "max_tokens": 200, "temperature": 0})
        res.append(r["choices"][0]["text"])
    json.dump(res, open(out, "w"), indent=1)
    print(f"{len(res)} outputs -> {out}")


def cmp(a, b):
    A = json.load(open(a)); B = json.load(open(b))
    same = sum(x == y for x, y in zip(A, B))
    print(f"greedy identical {same}/{len(A)}")
    for i, (x, y) in enumerate(zip(A, B)):
        if x != y:
            k = next(j for j in range(min(len(x), len(y)) + 1) if j == min(len(x), len(y)) or x[j] != y[j])
            print(f"  prompt {i}: differs at char {k}: {x[k:k+60]!r} vs {y[k:k+60]!r}")


def tools(base):
    tool = {"type": "function", "function": {"name": "search", "description": "Search the document corpus",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
    msgs = [{"role": "system", "content": "Use the search tool to answer questions about filings."},
            {"role": "user", "content": "What was 3M's FY2018 capital expenditure? Search for it."}]
    r = post(f"{base}/v1/chat/completions", {"model": MODEL, "messages": msgs, "tools": [tool], "tool_choice": "auto",
                                             "temperature": 0, "max_tokens": 512})
    m = r["choices"][0]["message"]; tc = m.get("tool_calls") or []
    print("tool_calls:", [(c["function"]["name"], c["function"]["arguments"]) for c in tc],
          "finish:", r["choices"][0]["finish_reason"], "reasoning chars:", len(m.get("reasoning_content") or m.get("reasoning") or ""))
    ok = bool(tc) and tc[0]["function"]["name"] == "search" and "query" in json.loads(tc[0]["function"]["arguments"])
    if tc:   # feed a tool result back, as an agent loop does
        msgs += [m, {"role": "tool", "tool_call_id": tc[0]["id"], "content": "3M 2018 cash flow: purchases of PP&E (1,577)"}]
        r2 = post(f"{base}/v1/chat/completions", {"model": MODEL, "messages": msgs, "tools": [tool], "temperature": 0, "max_tokens": 512})
        print("after tool result:", repr((r2["choices"][0]["message"].get("content") or "")[:200]))
        ok = ok and "1,577" in (r2["choices"][0]["message"].get("content") or "").replace("1577", "1,577")
    lens = {}
    for eff in ("low", "high"):
        r = post(f"{base}/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "How many r's are in 'strawberry raspberry'?"}],
                                                 "reasoning_effort": eff, "temperature": 0, "max_tokens": 4096})
        m = r["choices"][0]["message"]
        lens[eff] = (r["usage"]["completion_tokens"], len(m.get("reasoning_content") or m.get("reasoning") or ""), (m.get("content") or "")[:80])
    print("reasoning_effort (completion tokens, reasoning chars, answer):", lens)
    print("TOOLS_OK" if ok else "TOOLS_FAIL", "EFFORT_OK" if lens["high"][0] > lens["low"][0] else "EFFORT_SAME")


def long(base, target="130900"):
    """One request at the full context: ~target prompt tokens + 100 output tokens (<= 131,072)."""
    target = int(target)
    words = " ".join(f"Item {i}: the value of register R{i % 97} is {i * 7919 % 100003}." for i in range(9000))
    toks = post(f"{base}/tokenize", {"model": MODEL, "prompt": words})["tokens"]
    prompt_ids = toks[:target - 40]
    tail = post(f"{base}/tokenize", {"model": MODEL, "prompt": "\nQuestion: what is the value of register R5 in Item 5? Answer:"})["tokens"]
    ids = prompt_ids + tail
    t = time.perf_counter()
    r = post(f"{base}/v1/completions", {"model": MODEL, "prompt": ids, "max_tokens": 100, "temperature": 0})
    u = r["usage"]
    print(f"LONG prompt {u['prompt_tokens']} + completion {u['completion_tokens']} = {u['prompt_tokens'] + u['completion_tokens']} tokens "
          f"in {time.perf_counter() - t:.1f} s: {r['choices'][0]['text'][:120]!r}")


if __name__ == "__main__":
    {"greedy": greedy, "cmp": cmp, "tools": tools, "long": long}[sys.argv[1]](*sys.argv[2:])
