"""Keep the embedder and reranker busy (text + page images) until <stopfile> exists; print pass counts.
usage: python3 sideload.py <base_port> <stopfile>"""
import os, sys, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe
base, stopf = int(sys.argv[1]), sys.argv[2]
imgs = probe.pages()
n = {"embed": 0, "rerank": 0, "errors": 0}

def loop(fn):
    while not os.path.exists(stopf):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            n["errors"] += 1; print("error", e, flush=True)

def e():
    probe.embed_text(base + 5); probe.embed_images(base + 5, imgs); n["embed"] += 1

def r():
    probe.rerank_text(base + 4); probe.rerank_pages(base + 4, imgs); n["rerank"] += 1

th = [threading.Thread(target=loop, args=(f,)) for f in (e, r)]
[t.start() for t in th]; [t.join() for t in th]
print("side passes", n, flush=True)
