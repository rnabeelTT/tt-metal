"""Replay captured chat requests greedily and compare.
  replay.py pick <capture.jsonl> <dir> [n]      save the n longest distinct chat requests (+ their original output) as dir/rNN.json
  replay.py run <base> <dir> <tag> [max_tokens] send each dir/r*.json at temperature 0; writes dir/<tag>.json
  replay.py cmp <dir> <tagA> <tagB>
  replay.py show <dir> <tag>
"""
import glob, json, os, re, sys, time, urllib.request


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def out_text(rec):
    if "resp" in rec and isinstance(rec["resp"], dict):
        m = rec["resp"]["choices"][0]["message"]
        return (m.get("content") or "") + " || TOOLS " + json.dumps(m.get("tool_calls") or [])[:300]
    raw = rec.get("stream_raw", "")
    s = ""
    for line in raw.splitlines():
        if line.startswith("data: ") and line[6:].strip() not in ("[DONE]", ""):
            try:
                d = json.loads(line[6:])["choices"][0]["delta"]
                s += (d.get("content") or "")
                if d.get("tool_calls"):
                    s += json.dumps(d["tool_calls"])
            except Exception:
                pass
    return s


def pick(cap, d, n="12"):
    os.makedirs(d, exist_ok=True)
    recs = [json.loads(l) for l in open(cap)]
    recs = [r for r in recs if r["path"].endswith("/chat/completions") and r.get("req")]
    for r in recs:
        r["_len"] = len(json.dumps(r["req"]["messages"]))
    seen, keep = set(), []
    for r in sorted(recs, key=lambda r: -r["_len"]):
        k = json.dumps(r["req"]["messages"])[:2000] + str(r["_len"])
        if k in seen:
            continue
        seen.add(k)
        keep.append(r)
        if len(keep) >= int(n):
            break
    for i, r in enumerate(keep):
        json.dump({"req": r["req"], "orig": out_text(r)}, open(f"{d}/r{i:02d}.json", "w"))
        print(i, r["_len"], len(r["req"]["messages"]), repr(out_text(r)[:120]))


def run(base, d, tag, max_tokens="400"):
    res = {}
    for f in sorted(glob.glob(f"{d}/r*.json")):
        body = dict(json.load(open(f))["req"])
        body.pop("stream", None); body.pop("stream_options", None)
        for k in ("top_k", "top_p", "seed", "n"):
            body.pop(k, None)
        body["temperature"] = 0
        body["max_tokens"] = int(max_tokens)
        body.pop("max_completion_tokens", None)
        t = time.perf_counter()
        try:
            r = post(f"{base}/v1/chat/completions", body)
            m = r["choices"][0]["message"]
            rec = {"content": m.get("content"), "reasoning": m.get("reasoning_content") or m.get("reasoning"),
                   "tools": m.get("tool_calls"), "usage": r["usage"], "finish": r["choices"][0]["finish_reason"]}
        except Exception as e:
            rec = {"error": str(e)}
        rec["s"] = round(time.perf_counter() - t, 1)
        name = os.path.basename(f)
        res[name] = rec
        txt = (rec.get("reasoning") or "") + " | " + (rec.get("content") or "") + " | " + json.dumps(rec.get("tools") or "")[:200]
        print(name, rec.get("usage", {}).get("prompt_tokens"), rec["s"], "s", "GARBAGE?" if garbage(txt) else "ok", repr(txt[:160]), flush=True)
        json.dump(res, open(f"{d}/{tag}.json", "w"), indent=1)


def garbage(t):
    if "<|endoftext|>" in t or "<|reserved" in t:
        return True
    words = re.findall(r"[A-Za-z]{2,}", t)
    if len(t) > 80 and len(words) < len(t) / 25:
        return True
    return False


def cmp(d, a, b):
    A, B = json.load(open(f"{d}/{a}.json")), json.load(open(f"{d}/{b}.json"))
    same = 0
    for k in sorted(A):
        x, y = A[k], B.get(k, {})
        tx = json.dumps([x.get("reasoning"), x.get("content"), x.get("tools")])
        ty = json.dumps([y.get("reasoning"), y.get("content"), y.get("tools")])
        if tx == ty:
            same += 1
            continue
        j = next(i for i in range(min(len(tx), len(ty)) + 1) if i == min(len(tx), len(ty)) or tx[i] != ty[i])
        print(f"  {k}: differs at char {j}/{len(tx)}: {tx[j:j+70]!r} vs {ty[j:j+70]!r}")
    print(f"identical {same}/{len(A)}")


def show(d, tag):
    for k, v in json.load(open(f"{d}/{tag}.json")).items():
        print(k, v.get("usage"), v.get("finish"), repr(((v.get("reasoning") or "") + " | " + (v.get("content") or ""))[:400]))


if __name__ == "__main__":
    {"pick": pick, "run": run, "cmp": cmp, "show": show}[sys.argv[1]](*sys.argv[2:])
