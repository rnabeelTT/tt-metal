"""Record and compare the group's outputs (stdlib only; run on the host against a served group or the standalone packages).

  probe.py llm    <port> <out.json>             Inkling greedy on 8 prompts (sequential)
  probe.py embed  <port> <out.json>             12 text chunks + query, and the 8 page images (pages/page<i>.png)
  probe.py rerank <port> <out.json>             text rerank, and the source-page test: page i's passage vs the 8 pages
  probe.py group  <base> <out.json>             all of the above alone, then Inkling's 8 prompts at once while the
                                                embedder and reranker run text AND image requests the whole time
  probe.py sizes  <base> <out.json>             images 40x40 .. 4000x5000 through both 8B models, timings, status
  probe.py cmp    <kind> <a.json> <b.json>      kind: llm | embed | rerank
"""
import base64
import io
import json
import math
import os
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = os.environ.get("PAGES", os.path.join(HERE, "pages"))
LLM_MODEL = os.environ.get("LLM_MODEL", "thinkingmachines/Inkling-2-Mini")

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in three sentences why the sky is blue.",
    "List five prime numbers greater than 100.",
    "Translate 'good morning, how are you?' into Spanish and German.",
    "What is 17 * 23? Show the steps.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "Give three tips for writing clear technical documentation.",
]
CHUNKS = [
    "Blackhole is a RISC-V based AI accelerator from Tenstorrent.",
    "The QuietBox 2 holds two p300 boards with two chips each.",
    "Retrieval-augmented generation pairs a retriever with a language model.",
    "Cats are small domesticated carnivorous mammals.",
    "The Eiffel Tower is in Paris.",
    "Matryoshka embeddings can be truncated to fewer dimensions.",
    "A reranker scores how relevant a document is to a query.",
    "Photosynthesis converts light energy into chemical energy.",
    "Tensor parallelism splits a layer's weights across devices.",
    "The French Revolution began in 1789.",
    "KV cache stores attention keys and values for past tokens.",
    "Mount Everest is the highest mountain above sea level.",
]
QUERY = "Which accelerator chip does Tenstorrent make?"


def post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def data_url(path):
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()


def pages():
    return [data_url(os.path.join(PAGES, f"page{i}.png")) for i in range(8)]


def passages():
    out = []
    for i in range(8):
        words = open(os.path.join(PAGES, f"t{i}.txt")).read().split()
        out.append(" ".join(words[20:80]))   # a passage from the page body (skip the header)
    return out


def llm(port, prompt, max_tokens=128, image=None):
    content = prompt if image is None else [{"type": "image_url", "image_url": {"url": image}},
                                            {"type": "text", "text": prompt}]
    r = post(port, "/v1/chat/completions", {
        "model": LLM_MODEL, "temperature": 0, "max_tokens": max_tokens, "seed": 0,
        "messages": [{"role": "user", "content": content}]})
    msg = r["choices"][0]["message"]
    return {"content": msg.get("content"), "reasoning": msg.get("reasoning") or msg.get("reasoning_content")}


def embed_text(port):
    r = post(port, "/v1/embeddings", {"model": "Qwen/Qwen3-VL-Embedding-8B", "input": CHUNKS + [QUERY]})
    return [d["embedding"] for d in r["data"]]


def embed_images(port, imgs=None):
    r = post(port, "/v1/embeddings", {"model": "Qwen/Qwen3-VL-Embedding-8B",
                                      "input": [{"image": u} for u in (imgs or pages())]})
    return [d["embedding"] for d in r["data"]]


def rerank_text(port):
    r = post(port, "/v1/rerank", {"model": "Qwen/Qwen3-VL-Reranker-8B", "query": QUERY, "documents": CHUNKS})
    return sorted((x["index"], x["relevance_score"]) for x in r["results"])


def rerank_pages(port, imgs=None):
    imgs = imgs or pages()
    out = []
    for q in passages():
        r = post(port, "/v1/rerank", {"model": "Qwen/Qwen3-VL-Reranker-8B", "query": q,
                                      "documents": [{"image": u} for u in imgs]})
        out.append(sorted((x["index"], x["relevance_score"]) for x in r["results"]))
    return out


def status(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=30) as r:
        return json.loads(r.read())


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def make_png(w, h):
    """A synthetic test image (gradient + stripes) without PIL on the host: an uncompressed PNG."""
    import struct
    import zlib
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw += bytes(((x * 255) // max(1, w - 1), (y * 255) // max(1, h - 1), 255 if (x // 16 + y // 16) % 2 else 0))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(bytes(raw), 1)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def main():
    cmd = sys.argv[1]
    if cmd == "cmp":
        kind, a, b = sys.argv[2], json.load(open(sys.argv[3])), json.load(open(sys.argv[4]))
        if kind == "llm":
            for key in [k for k in a if k.startswith("llm") and isinstance(a[k], list)]:
                for kb in [k for k in b if k.startswith("llm") and isinstance(b[k], list)]:
                    same = sum(x == y for x, y in zip(a[key], b[kb]))
                    print(f"llm {key} vs {kb}: {same}/{len(a[key])} identical")
        elif kind == "embed":
            for key in ("embed_text", "embed_images"):
                for kb in [k for k in b if k.startswith(key)]:
                    c = [cos(x, y) for x, y in zip(a[key], b[kb])]
                    print(f"{key} vs {kb}: cosine mean {sum(c)/len(c):.5f} min {min(c):.5f} max {max(c):.5f}")
            if "embed_images" in a and "embed_images" in b:   # nearest reference page for each group page vector
                hits = sum(max(range(8), key=lambda j: cos(a["embed_images"][i], b["embed_images"][j])) == i
                           for i in range(8))
                print(f"embed_images: {hits}/8 nearest their own reference page")
        elif kind == "rerank":
            for key in ("rerank_text", "rerank_pages"):
                for kb in [k for k in b if k.startswith(key)]:
                    fa = [s for _, s in (a[key] if key == "rerank_text" else sum(a[key], []))]
                    fb = [s for _, s in (b[kb] if key == "rerank_text" else sum(b[kb], []))]
                    d = [abs(x - y) for x, y in zip(fa, fb)]
                    print(f"{key} vs {kb}: max |delta| {max(d):.4f} mean {sum(d)/len(d):.4f}")
        return
    port, out = int(sys.argv[2]), sys.argv[3]
    res = {}
    if cmd == "llm":
        res["llm"] = [llm(port, p) for p in PROMPTS]
    elif cmd == "embed":
        res["embed_text"], res["embed_images"] = embed_text(port), embed_images(port)
    elif cmd == "rerank":
        res["rerank_text"], res["rerank_pages"] = rerank_text(port), rerank_pages(port)
    elif cmd == "group":
        L, R, E, S = port, port + 4, port + 5, port + 6
        res["status_before"] = status(S)
        t = time.time()
        res["llm"] = [llm(L, p) for p in PROMPTS]
        res["llm_s"] = round(time.time() - t, 1)
        res["embed_text"], res["embed_images"] = embed_text(E), embed_images(E)
        res["rerank_text"], res["rerank_pages"] = rerank_text(R), rerank_pages(R)
        res["llm_again"] = [llm(L, p) for p in PROMPTS]
        # the busy run's control: the same 8 prompts at once with the 8B members idle (Inkling's greedy output depends
        # on its decode width, so a batch of 8 is compared with a batch of 8)
        conc = [None] * len(PROMPTS)
        th = [threading.Thread(target=lambda i=i: conc.__setitem__(i, llm(L, PROMPTS[i]))) for i in range(len(PROMPTS))]
        [x.start() for x in th]
        [x.join() for x in th]
        res["llm_conc"] = conc
        busy = {"llm": [None] * len(PROMPTS), "embed_text": [], "embed_images": [], "rerank_text": [],
                "rerank_pages": []}
        stop = threading.Event()
        imgs = pages()

        def side_embed():
            while not stop.is_set():
                busy["embed_text"].append(embed_text(E))
                busy["embed_images"].append(embed_images(E, imgs))

        def side_rerank():
            while not stop.is_set():
                busy["rerank_text"].append(rerank_text(R))
                busy["rerank_pages"].append(rerank_pages(R, imgs))

        sides = [threading.Thread(target=side_embed), threading.Thread(target=side_rerank)]
        [s.start() for s in sides]
        time.sleep(2)
        th = [threading.Thread(target=lambda i=i: busy["llm"].__setitem__(i, llm(L, PROMPTS[i])))
              for i in range(len(PROMPTS))]
        [x.start() for x in th]
        [x.join() for x in th]
        stop.set()
        [s.join() for s in sides]
        res["llm_busy"] = busy["llm"]
        for k in ("embed_text", "embed_images", "rerank_text", "rerank_pages"):
            res[k + "_busy"] = busy[k][-1]
        res["side_passes"] = {k: len(v) for k, v in busy.items() if k != "llm"}
        res["status_after"] = status(S)
    elif cmd == "sizes":
        R, E, S = port + 4, port + 5, port + 6
        rows = []
        for w, h in [(40, 40), (64, 2000), (300, 300), (612, 792), (1024, 768), (1920, 1080), (2480, 3508),
                     (4000, 5000)]:
            img = make_png(w, h)
            t = time.time()
            e = post(E, "/v1/embeddings", {"model": "Qwen/Qwen3-VL-Embedding-8B", "input": [{"image": img}]})
            te = time.time() - t
            t = time.time()
            r = post(R, "/v1/rerank", {"model": "Qwen/Qwen3-VL-Reranker-8B", "query": {"image": img},
                                       "documents": CHUNKS[:3]})
            tr = time.time() - t
            rows.append({"size": f"{w}x{h}", "embed_s": round(te, 3), "rerank3_s": round(tr, 3),
                         "dim": len(e["data"][0]["embedding"]), "n_results": len(r["results"])})
            print(rows[-1], flush=True)
        two = {"image": [make_png(64, 64), make_png(96, 96)]}
        try:
            post(E, "/v1/embeddings", {"model": "Qwen/Qwen3-VL-Embedding-8B", "input": [two]})
            res["two_images"] = "accepted"
        except urllib.error.HTTPError as e:
            res["two_images"] = f"HTTP {e.code}"
        res["sizes"], res["status_after"] = rows, status(S)
        print("two images:", res["two_images"], "compiles_after_capture:", res["status_after"].get("compiles_after_capture"))
    json.dump(res, open(out, "w"))
    print("ok", cmd, out)


if __name__ == "__main__":
    main()
