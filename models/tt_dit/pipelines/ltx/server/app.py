# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""FastAPI app for LTX-2.5 on Tenstorrent, served by tt-model's ``tt-dit-server`` kind:

    python -m uvicorn --host 0.0.0.0 --port <port> --lifespan on models.tt_dit.pipelines.ltx.server.app:app

The pipeline is loaded and warmed inside the lifespan, so uvicorn's "Application startup complete"
means "ready to generate". A load failure raises out of the lifespan and the container exits non-zero.
"""

from __future__ import annotations

import atexit
import logging
import os
import queue
import sys
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from .config import build_config
from .engine import GenerationRequest, Job, LTXEngine, normalize

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout, force=True
)
log = logging.getLogger("ltx25.server")

try:
    CONFIG = build_config()
except Exception as exc:  # noqa: BLE001 - re-raised from the lifespan
    # Importing must succeed with no mesh and no weights: `tt-model package` imports the ASGI target
    # inside the image at build time to prove the server ships.
    CONFIG, ENGINE, CONFIG_ERROR = None, None, exc
else:
    ENGINE, CONFIG_ERROR = LTXEngine(CONFIG, log_fn=log.info), None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if CONFIG_ERROR is not None:
        raise CONFIG_ERROR
    log.info(f"LTX-2.5 server starting: profile {CONFIG.profile}, mesh {CONFIG.mesh_shape}, out {CONFIG.out_dir}")
    os.makedirs(CONFIG.out_dir, exist_ok=True)
    ENGINE.start()
    await run_in_threadpool(ENGINE.wait_ready)
    try:
        yield
    finally:
        log.info("shutting down: cancelling work and closing the mesh")
        t0 = time.time()
        await run_in_threadpool(ENGINE.shutdown)
        log.info(f"shutdown complete in {time.time() - t0:.1f} s")
        # The mesh is closed. UMD's chip lock was taken by the worker thread that opened it, and its static
        # teardown on the main thread aborts unlocking it (EPERM -> SIGSEGV, exit 139); exit cleanly instead.
        atexit.register(os._exit, 0)


app = FastAPI(title="LTX-2.5 on Tenstorrent", version="1.0.0", lifespan=lifespan)


async def auth(request: Request) -> None:
    if CONFIG.api_key and request.headers.get("authorization") != f"Bearer {CONFIG.api_key}":
        raise HTTPException(401, "invalid or missing API key")


PROTECTED = [Depends(auth)]


def _job_view(job: Job) -> dict:
    return job.to_dict(queue_position=ENGINE.queue_position(job))


def _require(job_id: str) -> Job:
    job = ENGINE.get(job_id)
    if job is None:
        raise HTTPException(404, f"no job {job_id}")
    return job


def _submit(body: GenerationRequest) -> Job:
    try:
        req = normalize(body, CONFIG)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    try:
        return ENGINE.submit(req)
    except queue.Full:
        raise HTTPException(429, f"queue is full ({CONFIG.queue_max} jobs queued or running)") from None
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from None


@app.get("/v1/health")
async def health():
    payload = ENGINE.health()
    return JSONResponse(payload, status_code=200 if payload["ready"] else 503)


@app.get("/healthz")
async def healthz():
    ready = ENGINE.ready.is_set() and not ENGINE.dead
    return JSONResponse({"ok": ready, "ready": ready}, status_code=200 if ready else 503)


@app.get("/v1/models", dependencies=PROTECTED)
async def models():
    return {
        "object": "list",
        "data": [
            {
                "id": CONFIG.model_id,
                "object": "model",
                "created": int(ENGINE.started),
                "owned_by": "tenstorrent",
                "task": "text-image-to-audio-video",
                "profile": CONFIG.profile,
                "mesh": CONFIG.mesh_shape,
            }
        ],
    }


@app.get("/v1/capabilities", dependencies=PROTECTED)
async def capabilities():
    return CONFIG.capabilities


@app.post("/v1/videos/generations", status_code=202, dependencies=PROTECTED)
async def submit(body: GenerationRequest):
    return JSONResponse(_job_view(_submit(body)), status_code=202)


@app.get("/v1/videos/generations", dependencies=PROTECTED)
async def list_jobs(limit: int = 32):
    return {"object": "list", "data": [_job_view(j) for j in ENGINE.recent(limit)]}


@app.get("/v1/videos/generations/{job_id}", dependencies=PROTECTED)
async def get_job(job_id: str):
    return _job_view(_require(job_id))


@app.delete("/v1/videos/generations/{job_id}", dependencies=PROTECTED)
async def cancel_job(job_id: str):
    return _job_view(ENGINE.cancel(_require(job_id)))


@app.get("/v1/videos/generations/{job_id}/download", dependencies=PROTECTED)
async def download(job_id: str):
    job = _require(job_id)
    if job.status != "completed":
        raise HTTPException(409, f"job {job_id} is {job.status}")
    if not job.path or not os.path.exists(job.path):
        raise HTTPException(410, f"the result for {job_id} was pruned (the last {CONFIG.out_keep} clips are kept)")
    return FileResponse(job.path, media_type="video/mp4", filename=f"{job_id}.mp4")
