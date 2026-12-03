"""Logging reverse proxy for the OpenAI API: proxy.py <listen_port> <upstream base e.g. http://localhost:8000> <out.jsonl>
Every POST body + the (reassembled) response is appended to out.jsonl."""
import json, sys, time
import httpx, uvicorn
from starlette.applications import Starlette
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

PORT, UP, OUT = int(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3]
client = httpx.AsyncClient(timeout=None)


def log(rec):
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


async def handle(request):
    body = await request.body()
    url = UP + request.url.path + (("?" + request.url.query) if request.url.query else "")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
    t0 = time.time()
    try:
        req_json = json.loads(body) if body else None
    except Exception:
        req_json = None
    stream = bool(req_json and req_json.get("stream"))
    rq = client.build_request(request.method, url, content=body, headers=headers)
    r = await client.send(rq, stream=True)
    if not stream:
        data = await r.aread()
        await r.aclose()
        if req_json is not None:
            try:
                resp = json.loads(data)
            except Exception:
                resp = data.decode(errors="replace")
            log({"t": t0, "dt": time.time() - t0, "path": request.url.path, "req": req_json, "resp": resp})
        return Response(data, status_code=r.status_code, headers={"content-type": r.headers.get("content-type", "application/json")})

    chunks = []

    async def gen():
        try:
            async for c in r.aiter_raw():
                chunks.append(c)
                yield c
        finally:
            await r.aclose()
            log({"t": t0, "dt": time.time() - t0, "path": request.url.path, "req": req_json,
                 "stream_raw": b"".join(chunks).decode(errors="replace")})
    return StreamingResponse(gen(), status_code=r.status_code, headers={"content-type": r.headers.get("content-type", "text/event-stream")})


app = Starlette(routes=[Route("/{path:path}", handle, methods=["GET", "POST"])])
uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
