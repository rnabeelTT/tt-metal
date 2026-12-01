"""Fixed text inputs for the 8B members: dump embeddings / rerank scores, or compare two dumps.
  probe8b.py embed  <base-url> <out.json>
  probe8b.py rerank <base-url> <out.json>
  probe8b.py cmp-embed  <a.json> <b.json>
  probe8b.py cmp-rerank <a.json> <b.json>
"""
import json, math, sys, urllib.request

DOCS = [
    "Tenstorrent Blackhole is a RISC-V based AI accelerator with 140 Tensix cores and 32 GB of GDDR6 memory.",
    "The Treaty of Westphalia in 1648 ended the Thirty Years' War and established principles of state sovereignty.",
    "Photosynthesis converts light energy into chemical energy stored in glucose, releasing oxygen as a by-product.",
    "In fiscal 2023, the company's capital expenditures rose to $3.1 billion, driven by data-center construction.",
    "Mixture-of-experts language models route each token to a small subset of feed-forward experts.",
    "The Great Barrier Reef is the world's largest coral reef system, stretching over 2,300 kilometres.",
    "Python's asyncio library provides an event loop for writing concurrent code with async and await.",
    "Mount Kilimanjaro, a dormant volcano in Tanzania, is the highest mountain in Africa at 5,895 metres.",
    "Interest rate hikes by central banks tend to strengthen the domestic currency and cool inflation.",
    "The mitochondrion is the organelle responsible for producing most of the cell's supply of ATP.",
    "Shakespeare's Hamlet follows the Prince of Denmark as he seeks revenge for his father's murder.",
    "A reranker scores each query-document pair jointly, unlike a bi-encoder that embeds them separately.",
    "What was Activision Blizzard's revenue in 2022?",
    "how do transformers use attention",
    "Lithium-ion batteries degrade faster at high temperatures and when kept at full charge for long periods.",
    "The 2008 financial crisis was triggered by the collapse of the US subprime mortgage market. " * 20,
]
QUERIES = [
    ("What memory does the Blackhole accelerator have?", [0, 4, 11, 6, 14, 1, 9, 3]),
    ("When did the Thirty Years' War end?", [1, 10, 7, 5, 8, 2, 15, 13]),
    ("How do cells produce energy?", [9, 2, 14, 4, 0, 6, 12, 1]),
    ("company capex growth due to data centers", [3, 8, 15, 12, 0, 5, 7, 11]),
]


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    mode = sys.argv[1]
    if mode == "embed":
        base, out = sys.argv[2], sys.argv[3]
        r = post(f"{base}/v1/embeddings", {"model": "Qwen/Qwen3-VL-Embedding-8B", "input": DOCS})
        vecs = [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
        json.dump({"vectors": vecs}, open(out, "w"))
        print(f"{len(vecs)} vectors, dim {len(vecs[0])}")
    elif mode == "rerank":
        base, out = sys.argv[2], sys.argv[3]
        res = []
        for q, idx in QUERIES:
            r = post(f"{base}/v1/rerank", {"model": "Qwen/Qwen3-VL-Reranker-8B", "query": q,
                                           "documents": [DOCS[i] for i in idx]})
            scores = {d["index"]: d["relevance_score"] for d in r["results"]}
            res.append([scores[i] for i in range(len(idx))])
        json.dump({"scores": res}, open(out, "w"))
        print("scores", [[round(s, 4) for s in row] for row in res])
    elif mode == "cmp-embed":
        a = json.load(open(sys.argv[2]))["vectors"]; b = json.load(open(sys.argv[3]))["vectors"]
        cos = []
        for x, y in zip(a, b):
            d = sum(p * q for p, q in zip(x, y)); nx = math.sqrt(sum(p * p for p in x)); ny = math.sqrt(sum(q * q for q in y))
            cos.append(d / nx / ny)
        print(f"cosine mean {sum(cos)/len(cos):.5f} min {min(cos):.5f} n {len(cos)}")
        print(json.dumps({"cos_mean": sum(cos) / len(cos), "cos_min": min(cos)}))
    elif mode == "cmp-rerank":
        a = json.load(open(sys.argv[2]))["scores"]; b = json.load(open(sys.argv[3]))["scores"]
        agree = 0; top1 = 0; maxd = 0.0
        for x, y in zip(a, b):
            ox = sorted(range(len(x)), key=lambda i: -x[i]); oy = sorted(range(len(y)), key=lambda i: -y[i])
            agree += ox == oy; top1 += ox[0] == oy[0]; maxd = max(maxd, max(abs(p - q) for p, q in zip(x, y)))
        print(f"full ranking identical {agree}/{len(a)}, top-1 {top1}/{len(a)}, max |score delta| {maxd:.4f}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
