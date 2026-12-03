# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Request validation, the job queue, and the one worker thread that owns the mesh.

HTTP handlers only touch the queue and the job table; exactly one thread opens the mesh, builds the
pipeline and runs generations. A diffusion mesh serves one request at a time, so concurrency here is
queueing (``queue_position``, 429 when full). Cancel removes a queued job at once; a running job is
abandoned at the next stage boundary the pipeline reports through the progress hook.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import os
import queue
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import (
    AUTO_MAX_SECONDS,
    AUTO_MIN_SECONDS,
    CANVAS_MULTIPLE,
    DEFAULT_SEED,
    FPS,
    MAX_PROMPT_CHARS,
    TIERS,
    ServerConfig,
    frames_for_seconds,
    snap_frames,
)

log = logging.getLogger("ltx25.server")

PHASES = ("queued", "encoding", "denoising", "decoding", "muxing", "completed")
PHASE_PROGRESS = {
    "queued": 0.0,
    "encoding": 0.02,
    "denoising": 0.08,
    "decoding": 0.80,
    "muxing": 0.95,
    "completed": 1.0,
}


class Cancelled(Exception):
    """Raised from the progress hook to abandon a running job."""


# --------------------------------------------------------------------------- request


class ImagePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str = Field(..., description="base64 PNG/JPEG/WebP, or a data: URL carrying one")
    position: Literal["first", "last"] | int = Field(
        "first", description="'first', 'last', or a 0-based output frame index (a keyframe)"
    )
    strength: float = Field(1.0, ge=0.0, le=1.0, description="1.0 pins the frame; lower lets the model drift")

    def decode(self) -> bytes:
        data = self.image
        if data.startswith("data:"):
            data = data.split(",", 1)[-1]
        try:
            raw = base64.b64decode(data, validate=False)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"image is not valid base64: {exc}") from None
        from PIL import Image

        try:
            Image.open(io.BytesIO(raw)).verify()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"image is not a readable picture: {exc}") from None
        return raw


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=MAX_PROMPT_CHARS)
    model: str | None = None
    mode: Literal["t2va", "i2va", "kf2va"] | None = None
    resolution: Literal["540p", "720p", "1024p", "1080p"] | None = None
    aspect_ratio: Literal["3:2", "2:3", "16:9", "9:16", "1:1", "4:3", "3:4"] | None = None
    width: int | None = Field(None, ge=256, le=2048)
    height: int | None = Field(None, ge=256, le=2048)
    num_frames: int | None = Field(None, ge=9, le=1024)
    duration_seconds: float | None = Field(None, gt=0, le=40)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    image_prompts: list[ImagePrompt] | None = Field(None, max_length=4)
    image: str | None = Field(None, description="shorthand for image_prompts=[{image, position: first}]")

    @model_validator(mode="after")
    def _check(self) -> "GenerationRequest":
        if (self.width is None) != (self.height is None):
            raise ValueError("give both width and height, or neither")
        if self.width is not None and (self.resolution or self.aspect_ratio):
            raise ValueError("give width/height or resolution/aspect_ratio, not both")
        if self.num_frames is not None and self.duration_seconds is not None:
            raise ValueError("give num_frames or duration_seconds, not both")
        if self.image and self.image_prompts:
            raise ValueError("give image or image_prompts, not both")
        return self


@dataclass
class NormalizedRequest:
    prompt: str
    width: int
    height: int
    num_frames: int | None  # None: the duration head picks it (upstream auto-duration)
    seed: int
    mode: str
    images: list[tuple[bytes, int, float]] = field(default_factory=list)  # (bytes, pixel frame, strength); -1 = last
    max_frames: int = 0  # the tier's cap, which bounds an auto duration

    def as_dict(self) -> dict:
        return {
            "prompt": self.prompt,
            "mode": self.mode,
            "width": self.width,
            "height": self.height,
            "num_frames": self.num_frames,
            "duration_s": None if self.num_frames is None else round(self.num_frames / FPS, 3),
            "fps": FPS,
            "seed": self.seed,
            "images": [{"frame": "last" if f < 0 else f, "strength": s} for _b, f, s in self.images],
        }


def _tier_cap(tier: str) -> int:
    return max(w * h for w, h in TIERS[tier].values())


def _tier_of(width: int, height: int) -> str:
    """The smallest tier whose pixel budget holds the canvas (1080p if none does)."""
    return next((t for t in TIERS if width * height <= _tier_cap(t)), "1080p")


def normalize(req: GenerationRequest, cfg: ServerConfig) -> NormalizedRequest:
    if req.width is not None:
        width, height = int(req.width), int(req.height)
        if width % CANVAS_MULTIPLE or height % CANVAS_MULTIPLE:
            raise ValueError(f"width and height must be multiples of {CANVAS_MULTIPLE} (got {width}x{height})")
        tier = _tier_of(width, height)
        if tier not in cfg.tiers:
            raise ValueError(f"{width}x{height} is a {tier} canvas; profile {cfg.profile} serves {cfg.tiers}")
        if width * height > _tier_cap(tier):
            raise ValueError(f"{width}x{height} exceeds the largest served canvas ({_tier_cap(tier)} pixels)")
    else:
        tier = req.resolution or cfg.default_tier
        if tier not in cfg.tiers:
            raise ValueError(f"resolution {tier} is not served by profile {cfg.profile} (serves {cfg.tiers})")
        aspect = req.aspect_ratio or (
            cfg.default_aspect if cfg.default_aspect in TIERS[tier] else next(iter(TIERS[tier]))
        )
        if aspect not in TIERS[tier]:
            raise ValueError(f"{tier} is served at {sorted(TIERS[tier])}, not {aspect}")
        width, height = TIERS[tier][aspect]

    if req.num_frames is not None:
        num_frames = snap_frames(req.num_frames)
    elif req.duration_seconds is not None:
        num_frames = frames_for_seconds(req.duration_seconds)
    elif cfg.record.get("auto_duration", True):
        num_frames = None  # upstream default: the duration head predicts the length from the prompt
    else:
        num_frames = cfg.default_frames  # a traced profile keeps its warmed length unless asked otherwise
    max_frames = cfg.max_frames[tier]
    if num_frames is not None and num_frames > max_frames:
        raise ValueError(
            f"{num_frames} frames ({num_frames / FPS:.1f} s) exceeds the {tier} limit of {max_frames} "
            f"frames ({max_frames / FPS:.1f} s) on profile {cfg.profile}"
        )

    prompts = req.image_prompts or ([ImagePrompt(image=req.image)] if req.image else [])
    images: list[tuple[bytes, int, float]] = []
    for p in prompts:
        if p.position == "first":
            frame = 0
        elif p.position == "last":
            frame = -1 if num_frames is None else num_frames - 1
        else:
            frame = int(p.position)
            limit = num_frames or max_frames
            if not 0 <= frame < limit:
                raise ValueError(f"image position {frame} is outside the clip (0..{limit - 1})")
        images.append((p.decode(), frame, float(p.strength)))
    if len({f for _b, f, _s in images}) != len(images):
        raise ValueError("two image prompts target the same frame")

    mode = req.mode or ("t2va" if not images else ("i2va" if [f for _b, f, _s in images] == [0] else "kf2va"))
    if mode == "t2va" and images:
        raise ValueError("mode t2va takes no images")
    if mode != "t2va" and not images:
        raise ValueError(f"mode {mode} needs at least one image")
    only = cfg.record.get("only_shape")
    if only and (width, height, num_frames) != (only["width"], only["height"], only["num_frames"]):
        # The traced profile serves one canvas and length: another one runs eager (no faster than the default
        # profile) and costs a ~30 s re-capture on the way back, so it is refused rather than served slowly.
        raise ValueError(
            f"profile {cfg.profile} serves {only['width']}x{only['height']} at {only['num_frames']} frames "
            f"({only['num_frames'] / FPS:.2f} s) only; serve the default profile for other canvases or lengths"
        )
    seed = req.seed if req.seed is not None else DEFAULT_SEED
    return NormalizedRequest(
        prompt=req.prompt.strip(),
        width=width,
        height=height,
        num_frames=num_frames,
        seed=seed,
        mode=mode,
        images=sorted(images, key=lambda t: t[1] if t[1] >= 0 else 1 << 30),
        max_frames=max_frames,
    )


# --------------------------------------------------------------------------- job


@dataclass
class Job:
    req: NormalizedRequest
    id: str = field(default_factory=lambda: f"vid_{uuid.uuid4().hex[:20]}")
    status: str = "queued"
    phase: str = "queued"
    progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    timings: dict = field(default_factory=dict)
    result: dict | None = None
    path: str | None = None
    error: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set_phase(self, phase: str, progress: float | None = None) -> None:
        with self._lock:
            if PHASES.index(phase) < PHASES.index(self.phase):
                return
            self.phase = phase
            self.progress = max(self.progress, PHASE_PROGRESS[phase] if progress is None else progress)

    @property
    def elapsed_s(self) -> float:
        start = self.started_at or self.created_at
        return round((self.completed_at or time.time()) - start, 2)

    def to_dict(self, queue_position: int = 0) -> dict:
        return {
            "id": self.id,
            "object": "video.generation",
            "status": self.status,
            "phase": self.phase,
            "progress": round(self.progress, 4),
            "queue_position": queue_position,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "elapsed_s": self.elapsed_s,
            "request": self.req.as_dict(),
            "timings": dict(self.timings),
            "result": self.result,
            "error": self.error,
        }


# --------------------------------------------------------------------------- engine


class LTXEngine:
    """One worker thread, one mesh, a FIFO queue in front of it."""

    def __init__(self, cfg: ServerConfig, log_fn: Callable[[str], None] | None = None):
        self.cfg = cfg
        self.log = log_fn or log.info
        self.pipeline = None
        self.mesh_device = None
        self._fabric = False
        self.ready = threading.Event()
        self.stopping = threading.Event()
        self.dead: str | None = None
        self.started = time.time()
        self.boot_s: dict[str, float] = {}
        self.served = 0
        self._q: "queue.Queue[Job | None]" = queue.Queue()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._current: Job | None = None
        self._thread = threading.Thread(target=self._run, name="ltx-worker", daemon=True)
        self._tmp = Path(tempfile.mkdtemp(prefix="ltx25-img-"))
        self._trace_sig: tuple | None = None  # (width, height, frames) the traces hold
        self._traces_dirty = False  # an eager gen ran since the last capture; see _generate
        self._shape_moved = False  # an off-shape gen re-placed the upsampler/decoder since the last capture

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self._thread.start()

    def wait_ready(self) -> None:
        while not self.ready.wait(0.5):
            if self.dead:
                raise RuntimeError(f"engine failed to start: {self.dead}")
            if self.stopping.is_set():
                raise RuntimeError("engine stopped before it became ready")

    def shutdown(self, timeout: float = 300.0) -> None:
        self.stopping.set()
        with self._lock:
            pending = [j for j in self._jobs.values() if not j.done.is_set()]
        for job in pending:
            job.cancel.set()
        self._q.put(None)
        self._thread.join(timeout)
        if self._thread.is_alive():
            self.log("worker did not stop in time; closing the mesh from the main thread")
        self._close_mesh()

    def _close_mesh(self) -> None:
        if self.mesh_device is None:
            return
        import ttnn

        device, self.mesh_device = self.mesh_device, None
        try:
            if self.pipeline is not None and hasattr(self.pipeline, "release_traces"):
                try:
                    self.pipeline.release_traces()
                except Exception:  # noqa: BLE001
                    pass
            ttnn.close_mesh_device(device)
        finally:
            if self._fabric:
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        self.log("mesh closed")

    # ---------------------------------------------------------------- load
    def _open_mesh(self):
        import ttnn

        rec = self.cfg.record
        self._fabric = self.cfg.mesh_rows * self.cfg.mesh_cols > 1
        if self._fabric:
            ttnn.set_fabric_config(
                ttnn.FabricConfig.FABRIC_1D_RING if rec.get("topology") == "ring" else ttnn.FabricConfig.FABRIC_1D
            )
        kwargs = {"l1_small_size": int(rec.get("l1_small_size", 32768))}
        if rec.get("trace_region_size"):
            kwargs["trace_region_size"] = int(rec["trace_region_size"])
        return ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(self.cfg.mesh_rows, self.cfg.mesh_cols), **kwargs)

    def _apply_env(self) -> None:
        """The profile's pipeline knobs are env reads inside the pipeline; set them before import."""
        os.environ["LTX25_ROOT"] = self.cfg.weights_dir or os.environ.get("LTX25_ROOT", "")
        if os.environ.get("LTX_WEIGHT_CACHE", "0") != "1":
            # Convert from the checkpoint at boot (~2 min) and page evicted modules through host RAM
            # rather than a converted-weight disk cache (~70 GB, and keyed on names that do not
            # capture every layout change).
            os.environ.pop("TT_DIT_CACHE_DIR", None)
            os.environ.setdefault("TT_DIT_HOST_OFFLOAD", "1")
        else:
            os.environ.setdefault("TT_DIT_HOST_WEIGHT_CACHE", "1")
        for key, value in self.cfg.record.get("env", {}).items():
            os.environ.setdefault(key, str(value))
        from ....utils.ltx import apply_quality_env

        # LTX_QUALITY=high|medium|fast -> the quant preset and sigma schedules, read at pipeline import.
        apply_quality_env()

    def _load(self) -> None:
        import ttnn

        self._apply_env()
        from ..pipeline_ltx25_distilled import LTX25DistilledPipeline

        cfg, rec = self.cfg, self.cfg.record
        self.log(f"profile {cfg.profile} on mesh {cfg.mesh_shape}: {json.dumps(rec, sort_keys=True)}")
        t0 = time.time()
        self.mesh_device = self._open_mesh()
        self.boot_s["mesh_open_s"] = round(time.time() - t0, 1)

        warm = cfg.warm_shapes[0] if cfg.warm_shapes else None
        diffvae = rec.get("decoder") == "diffvae"
        diffvae_options = None
        if diffvae:
            from ....models.vae.diffvae_ltx import DiffVAEOptions

            diffvae_options = DiffVAEOptions.production(slab_frames=int(rec.get("diffvae_slab_frames", 78)) or None)
        t0 = time.time()
        self.pipeline = LTX25DistilledPipeline.create_pipeline(
            mesh_device=self.mesh_device,
            sp_axis=int(rec["sp_axis"]),
            tp_axis=int(rec["tp_axis"]),
            num_links=int(rec["num_links"]),
            dynamic_load=bool(rec.get("dynamic_load", False)),
            topology=ttnn.Topology.Ring if rec.get("topology") == "ring" else ttnn.Topology.Linear,
            is_fsdp=bool(rec.get("is_fsdp", False)),
            run_warmup=False,
            traced=bool(rec.get("traced", False)),
            num_frames=warm["num_frames"] if warm else cfg.default_frames,
            height=warm["height"] if warm else 704,
            width=warm["width"] if warm else 1280,
            diffusion_decoder=diffvae,
            diffvae_options=diffvae_options,
        )
        # The warmed shapes stay stashed for the server's life; others are bounded by LTX_SHAPE_BANK_MAX.
        self.pipeline.pinned_shapes = {(s["num_frames"], s["height"], s["width"]) for s in cfg.warm_shapes or []}
        self.boot_s["build_s"] = round(time.time() - t0, 1)
        self.log(f"pipeline built in {self.boot_s['build_s']} s")

        if cfg.warmup:
            t0 = time.time()
            for shape in cfg.warm_shapes or [{"width": 1280, "height": 704, "num_frames": cfg.default_frames}]:
                self.log(f"Warm up: {shape['width']}x{shape['height']} x{shape['num_frames']}")
                req = NormalizedRequest(
                    prompt=cfg.warmup_prompt,
                    width=shape["width"],
                    height=shape["height"],
                    num_frames=shape["num_frames"],
                    seed=0,
                    mode="t2va",
                )
                if self._trace_sig is None:
                    self._trace_sig = (req.width, req.height, req.num_frames)  # the first warm shape is traced
                self._generate(req, Job(req=req))
            if getattr(self.pipeline, "_diffusion_decoder", False) and rec.get("traced"):
                # The DiffVAE keeps its neighborhood-attention plans (index tables, masks) on device after
                # the first decode, so every later DiT reload lands above them -- not where the boot-time
                # capture placed it. Re-capture once with the plans resident; placement is stable after.
                t_r = time.time()
                self.pipeline.rewarm()
                self.log(f"re-captured the traces beside the DiffVAE plan cache in {time.time() - t_r:.1f} s")
            self.boot_s["warmup_s"] = round(time.time() - t0, 1)
            self.log(f"Warm up complete in {self.boot_s['warmup_s']} s")
            pending = self._pending_precompile()
            if pending:
                t0 = time.time()
                self.log(f"first boot: compiling {len(pending)} more length(s) the duration head can pick")
                for shape in pending:
                    self._precompile_shape(shape)
                self.boot_s["precompile_s"] = round(time.time() - t0, 1)
        self.boot_s["total_s"] = round(time.time() - self.started, 1)

    # ---------------------------------------------------------------- worker
    def _run(self) -> None:
        try:
            self._load()
        except Exception as exc:  # noqa: BLE001
            self.dead = f"{type(exc).__name__}: {exc}"
            self.log(f"load failed:\n{traceback.format_exc()}")
            self._close_mesh()
            return
        self.ready.set()
        self.log(f"ready in {self.boot_s.get('total_s')} s: {json.dumps(self.boot_s)}")
        while True:
            job = self._q.get()
            if job is None or self.stopping.is_set():
                break
            if job.cancel.is_set():
                continue
            self._serve(job)
            if self.dead:
                self._fail_pending(f"engine is down: {self.dead}")
                break
        self._close_mesh()

    # ---------------------------------------------------------------- first-boot precompile
    def _precompile_marker(self, shape: dict) -> Path | None:
        """Marker for a shape whose kernels are in the persistent JIT cache (TT_METAL_CACHE, which tt-model
        mounts), keyed by the ttnn build so a new image compiles again. None when that cache is not set."""
        root = os.environ.get("TT_METAL_CACHE")
        if not root:
            return None
        import ttnn

        version = getattr(ttnn, "__version__", "unknown")
        name = f"{shape['width']}x{shape['height']}x{shape['num_frames']}"
        return Path(root) / "ltx25-precompiled" / version / self.cfg.profile / name

    def _pending_precompile(self) -> list[dict]:
        pending = []
        for shape in self.cfg.precompile_shapes:
            marker = self._precompile_marker(shape)
            if marker is not None and not marker.exists():
                pending.append(shape)
        return pending

    def _precompile_shape(self, shape: dict) -> None:
        """Compile one shape with a throwaway generation and mark it done, so later boots skip it. Errors
        propagate: boot fails loudly rather than serving with a half-compiled set."""
        req = NormalizedRequest(
            prompt=self.cfg.warmup_prompt,
            width=shape["width"],
            height=shape["height"],
            num_frames=shape["num_frames"],
            seed=0,
            mode="t2va",
        )
        job = Job(req=req)
        t0 = time.time()
        try:
            self._generate(req, job)
        finally:
            (Path(self.cfg.out_dir) / f"{job.id}.mp4").unlink(missing_ok=True)
        marker = self._precompile_marker(shape)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        self.log(
            f"compiled {shape['width']}x{shape['height']}x{shape['num_frames']} in {time.time() - t0:.0f} s; "
            f"{self._memory_report()}"
        )

    def _fail_pending(self, detail: str) -> None:
        while True:
            try:
                job = self._q.get_nowait()
            except queue.Empty:
                break
            if job is not None and not job.done.is_set():
                job.error = detail
                self._finish(job, "failed")

    def _finish(self, job: Job, status: str) -> None:
        job.status = status
        job.completed_at = time.time()
        if status == "completed":
            job.set_phase("completed")
        job.done.set()

    def _write_images(self, req: NormalizedRequest, job: Job) -> list[tuple]:
        out = []
        for i, (raw, frame, strength) in enumerate(req.images):
            from PIL import Image

            path = self._tmp / f"{job.id}_{i}.png"
            Image.open(io.BytesIO(raw)).convert("RGB").save(path)
            out.append((str(path), frame, strength))
        return out

    def _generate(self, req: NormalizedRequest, job: Job) -> dict:
        dest = Path(self.cfg.out_dir) / f"{job.id}.mp4"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if req.num_frames is None:
            # Upstream auto-duration, bounded by the canvas tier's cap on this profile.
            job.set_phase("encoding")
            t_d = time.time()
            max_s = min(AUTO_MAX_SECONDS, (req.max_frames or self.cfg.default_frames) / FPS)
            req.num_frames = self.pipeline.predict_num_frames(
                req.prompt, min_seconds=AUTO_MIN_SECONDS, max_seconds=max_s
            )
            job.timings["duration_head_s"] = round(time.time() - t_d, 3)
            for i, (raw, frame, strength) in enumerate(req.images):
                if frame >= req.num_frames:
                    raise ValueError(f"image position {frame} is past the predicted clip ({req.num_frames} frames)")
            self.log(f"{job.id}: duration head picked {req.num_frames} frames ({req.num_frames / FPS:.2f} s)")
        req.images = [(raw, req.num_frames - 1 if frame < 0 else frame, st) for raw, frame, st in req.images]
        # The pipeline memoizes conditioning latents by image path; job images get unique temp paths, so the
        # entries never hit again and would accumulate for the server's life.
        getattr(self.pipeline, "_i2v_cond_cache", {}).clear()
        images = self._write_images(req, job) if req.images else None
        # Traces hold the warmed shape only. Anything else -- another canvas or length, or the per-token
        # i2v graph -- runs eager, which is byte-identical: capturing outside warmup would compile inside
        # the capture (refused by the device), and a second trace family would not fit the trace region.
        sig = (req.width, req.height, req.num_frames)
        traced = bool(self.cfg.record.get("traced"))
        off_shape = traced and sig != self._trace_sig
        eager = traced and (bool(req.images) or off_shape)
        if traced and not off_shape and (self._shape_moved or (self._traces_dirty and not eager)):
            # An eager gen allocated around the captured traces, and an off-shape one also reloaded the home
            # upsampler/decoder elsewhere. Replaying the old captures would read stale addresses (a grey clip)
            # or, worse, write their activations over the reloaded weights (noise from then on): rewarm
            # reloads the home pair first and captures every trace afresh around it.
            t_r = time.time()
            self.pipeline.rewarm()
            self._traces_dirty = self._shape_moved = False
            self.log(f"{job.id}: re-captured the traces after an eager gen in {time.time() - t_r:.1f} s")
        if eager:
            self._traces_dirty = True
        gemma = getattr(self.pipeline, "gemma_encoder_pair", None) if off_shape else None
        if off_shape:
            # This gen swaps in another shape's pair, placed after every capture: from here until the next
            # rewarm, no boot-time capture may replay (the audio traces are already off away from home).
            self._shape_moved = True
            if gemma is not None and hasattr(gemma, "defer_trace_capture"):
                gemma.defer_trace_capture()  # encode untraced
        job.set_phase("encoding")
        t0 = time.time()
        # Eager gens also take the host round-trip between the stages: the device-resident transition
        # is traced, with its buffers sized for the warmed shape.
        override = {"LTX_GEN_EAGER_STAGES": "s1,s2", "LTX_DEVICE_RESIDENT": "0"} if eager else {}
        saved = {k: os.environ.get(k) for k in override}
        os.environ.update(override)
        try:
            self.pipeline.generate(
                req.prompt,
                output_path=str(dest),
                images=images,
                num_frames=req.num_frames,
                height=req.height,
                width=req.width,
                seed=req.seed,
            )
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            for path, *_ in images or []:
                Path(path).unlink(missing_ok=True)
            if gemma is not None and hasattr(gemma, "open_trace_gate"):
                gemma.open_trace_gate()
        job.timings["total_s"] = round(time.time() - t0, 3)
        for label, seconds in getattr(self.pipeline, "last_timings", None) or []:
            key = label.lower().replace(" ", "_").replace("-", "_") + "_s"
            job.timings[key] = round(float(seconds), 3)
        job.path = str(dest)
        return {
            "url": f"/v1/videos/generations/{job.id}/download",
            "bytes": dest.stat().st_size,
            "width": req.width,
            "height": req.height,
            "num_frames": req.num_frames,
            "fps": FPS,
            "duration_s": round(req.num_frames / FPS, 3),
            "seed": req.seed,
        }

    def _serve(self, job: Job) -> None:
        with self._lock:
            self._current = job
        job.status = "in_progress"
        job.started_at = time.time()
        self.log(f"{job.id}: start {json.dumps({k: v for k, v in job.req.as_dict().items() if k != 'prompt'})}")
        try:
            try:
                job.result = self._generate(job.req, job)
            except Exception as exc:  # noqa: BLE001
                if not (_is_dram_oom(str(exc)) and self._recover_from_oom(job)):
                    raise
                self.log(f"{job.id}: retrying once after freeing device memory")
                job.result = self._generate(job.req, job)
            self.served += 1
            self._finish(job, "completed")
            self.log(f"{job.id}: completed in {job.elapsed_s} s")
        except Cancelled:
            job.error = "cancelled"
            self._finish(job, "cancelled")
        except Exception as exc:  # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"
            job.error = detail
            self.log(f"{job.id}: failed:\n{traceback.format_exc()}")
            self._finish(job, "failed")
            # A DRAM allocation failure is raised before anything is enqueued, so the device is consistent:
            # free memory and keep serving. Anything else device-side (hang, timeout, fabric) is fatal.
            if _is_dram_oom(detail):
                if not self._recover_from_oom(job):
                    self.dead = detail
            elif _is_device_fault(detail):
                self.dead = detail
        finally:
            with self._lock:
                self._current = None
            self._prune_outputs()
            if self.mesh_device is not None:
                self.log(f"{job.id}: memory after job: {self._memory_report()}")

    def _recover_from_oom(self, job: Job) -> bool:
        """Page everything off the chips after a DRAM out-of-memory. Only under dynamic load, where every
        module reloads on demand; a static (traced) profile keeps its weights where the traces baked them."""
        if not self.cfg.record.get("dynamic_load") or not hasattr(self.pipeline, "release_device_memory"):
            return False
        self.log(f"{job.id}: DRAM out of memory; {self._memory_report()}")
        try:
            self.pipeline.release_device_memory()
        except Exception:  # noqa: BLE001
            self.log(f"{job.id}: freeing device memory failed:\n{traceback.format_exc()}")
            return False
        self._traces_dirty = bool(self.cfg.record.get("traced"))  # captures point at the freed buffers
        self.log(f"{job.id}: freed device memory; {self._memory_report()}")
        return True

    def _memory_report(self) -> str:
        """One line of DRAM / host RSS / device-resident modules, logged after every job."""
        parts = []
        try:
            import ttnn

            view = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.DRAM)
            gib = view.num_banks / 2**30
            parts.append(
                f"DRAM {view.total_bytes_allocated_per_bank * gib:.2f}/{view.total_bytes_per_bank * gib:.2f} GiB per chip, "
                f"largest free {view.largest_contiguous_bytes_free_per_bank * gib:.2f} GiB"
            )
        except Exception as exc:  # noqa: BLE001
            parts.append(f"DRAM n/a ({exc})")
        try:
            rss = next(l for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmRSS"))
            parts.append(f"host RSS {int(rss.split()[1]) / 2**20:.1f} GiB")
        except Exception:  # noqa: BLE001
            pass
        report = getattr(self.pipeline, "residency_report", None)
        if report is not None:
            try:
                parts.append(report())
            except Exception as exc:  # noqa: BLE001
                parts.append(f"residency n/a ({exc})")
        return "; ".join(parts)

    def _prune_outputs(self) -> None:
        clips = sorted(Path(self.cfg.out_dir).glob("vid_*.mp4"), key=lambda p: p.stat().st_mtime)
        for path in clips[: max(len(clips) - self.cfg.out_keep, 0)]:
            path.unlink(missing_ok=True)

    # ---------------------------------------------------------------- job table
    def submit(self, req: NormalizedRequest) -> Job:
        if self.dead:
            raise RuntimeError(f"engine is down: {self.dead}")
        if self.stopping.is_set():
            raise RuntimeError("server is shutting down")
        with self._lock:
            if self._pending_locked() >= self.cfg.queue_max:
                raise queue.Full
            job = Job(req=req)
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._gc_locked()
        self._q.put(job)
        return job

    def _pending_locked(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status in ("queued", "in_progress"))

    def _gc_locked(self) -> None:
        while len(self._order) > self.cfg.job_history:
            old = self._jobs.get(self._order[0])
            if old is not None and not old.done.is_set():
                break
            self._jobs.pop(self._order.pop(0), None)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def recent(self, limit: int = 32) -> list[Job]:
        with self._lock:
            return [self._jobs[i] for i in reversed(self._order[-limit:]) if i in self._jobs]

    def queue_position(self, job: Job) -> int:
        if job.status != "queued":
            return 0
        with self._lock:
            queued = [i for i in self._order if self._jobs[i].status == "queued"]
        return queued.index(job.id) + 1 if job.id in queued else 0

    def cancel(self, job: Job) -> Job:
        job.cancel.set()
        if job.status == "queued":
            job.error = "cancelled"
            self._finish(job, "cancelled")
        return job

    def queue_depth(self) -> int:
        with self._lock:
            return self._pending_locked()

    def health(self) -> dict:
        ready = self.ready.is_set() and not self.dead
        return {
            "ready": ready,
            "status": "ok" if ready else ("dead" if self.dead else "loading"),
            "error": self.dead,
            "model": self.cfg.model_id,
            "profile": self.cfg.profile,
            "mesh": self.cfg.mesh_shape,
            "queue_depth": self.queue_depth(),
            "queue_max": self.cfg.queue_max,
            "running": self._current.id if self._current else None,
            "served": self.served,
            "uptime_s": round(time.time() - self.started, 1),
            "boot_s": self.boot_s,
        }


def _is_dram_oom(detail: str) -> bool:
    return "Out of Memory" in detail and "DRAM buffer" in detail


def _is_device_fault(detail: str) -> bool:
    markers = ("TT_FATAL", "TT_THROW", "timeout", "Timeout", "device", "Device", "fabric", "hang")
    return any(m in detail for m in markers) and "ValueError" not in detail


__all__ = ["Cancelled", "GenerationRequest", "ImagePrompt", "Job", "LTXEngine", "NormalizedRequest", "normalize"]
