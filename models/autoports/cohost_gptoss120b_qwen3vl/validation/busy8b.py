"""Keep the embedder and reranker busy until <stop-file> exists:  busy8b.py <base-port> <stop-file>"""
import json, os, sys, threading, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from probe8b import DOCS, post
port, stop = int(sys.argv[1]), sys.argv[2]
n = {"embed": 0, "rerank": 0, "err": 0}
def loop(kind):
    while not os.path.exists(stop):
        try:
            if kind == "embed":
                post(f"http://localhost:{port+5}/v1/embeddings", {"model": "Qwen/Qwen3-VL-Embedding-8B", "input": DOCS * 4})
            else:
                post(f"http://localhost:{port+4}/v1/rerank", {"model": "Qwen/Qwen3-VL-Reranker-8B", "query": "capital expenditure", "documents": DOCS * 2})
            n[kind] += 1
        except Exception as e:
            n["err"] += 1; print("busy8b error", kind, e, flush=True); time.sleep(1)
ts = [threading.Thread(target=loop, args=(k,)) for k in ("embed", "embed", "rerank", "rerank")]
[t.start() for t in ts]; [t.join() for t in ts]
print("busy8b requests", n, flush=True)
