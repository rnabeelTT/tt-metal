"""rerank_ab.py run <base-url> <model> <set.json> <out.json>   |   rerank_ab.py cmp <set.json> <a.json> <b.json>"""
import json, statistics, sys, time, urllib.request

INSTR = "Given a research question, retrieve passages that contain information needed to answer it"


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def run(base, model, sset, out):
    items = json.load(open(sset)); res = []
    post(f"{base}/v1/rerank", {"model": model, "query": items[0]["question"], "documents": items[0]["passages"], "instruction": INSTR})
    for it in items:
        t = time.perf_counter()
        r = post(f"{base}/v1/rerank", {"model": model, "query": it["question"], "documents": it["passages"], "instruction": INSTR})
        ms = (time.perf_counter() - t) * 1000
        sc = [0.0] * len(it["passages"])
        for x in r["results"]:
            sc[x["index"]] = x["relevance_score"]
        res.append({"id": it["id"], "scores": sc, "ms": ms})
    json.dump(res, open(out, "w"))
    report(items, res, model)


def ranks(sc):
    order = sorted(range(len(sc)), key=lambda i: -sc[i]); r = [0] * len(sc)
    for k, i in enumerate(order):
        r[i] = k
    return order, r


def report(items, res, name):
    t1 = t5 = 0
    for it, r in zip(items, res):
        order, _ = ranks(r["scores"])
        best = min(order.index(g) for g in it["gold"])
        t1 += best < 1; t5 += best < 5
    ms = [r["ms"] for r in res]
    print(f"{name}: top-1 {t1}/{len(items)} ({100*t1/len(items):.1f}%), top-5 {t5}/{len(items)} ({100*t5/len(items):.1f}%), "
          f"ms per 30-passage request p50 {statistics.median(ms):.0f} mean {statistics.mean(ms):.0f}")


def cmp(sset, a, b):
    items = json.load(open(sset)); A = json.load(open(a)); B = json.load(open(b))
    report(items, A, a); report(items, B, b)
    same1 = rho = 0.0
    for x, y in zip(A, B):
        ox, rx = ranks(x["scores"]); oy, ry = ranks(y["scores"]); n = len(rx)
        same1 += ox[0] == oy[0]
        rho += 1 - 6 * sum((p - q) ** 2 for p, q in zip(rx, ry)) / (n * (n * n - 1))
    print(f"agreement: same top-1 {int(same1)}/{len(A)}, mean Spearman {rho/len(A):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:6])
    else:
        cmp(*sys.argv[2:5])
