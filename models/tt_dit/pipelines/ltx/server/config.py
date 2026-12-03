# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Everything the LTX-2.5 server decides before it opens a device.

One profile per (mesh shape, tier). ``config_defaults.json`` beside this file is the measured record:
the mesh layout, the precision policy, the VAE decoder, and the canvases and clip lengths each profile
was warmed and validated at. Request knobs (prompt, canvas, frames, seed, conditioning images) are
per request; build properties (quantization, decoder, mesh layout) are not overridable at runtime.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_DEFAULTS = Path(__file__).with_name("config_defaults.json")

HF_MODEL_DEFAULT = "Lightricks/LTX-2.5"

#: Exactly the files the distilled pipeline opens (~72 GB of a ~200 GB repo).
WEIGHT_ALLOW_PATTERNS: tuple[str, ...] = (
    "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "vae/ltx-2.5-video-vae-bf16.safetensors",
    "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    "model_patches/ltx-2.5-duration-head-bf16.safetensors",
)

#: tt-model writes MESH_DEVICE (P300X2, ...) or the shape env; accept both spellings.
MESH_BY_DEVICE: dict[str, str] = {
    "P150": "1x1",
    "P300": "1x2",
    "P150X2": "1x2",
    "P300X2": "2x2",
    "P150X4": "2x2",
    "QB2": "2x2",
}

FPS = 24
TEMPORAL_COMPRESSION = 8
CANVAS_MULTIPLE = 64
AUDIO_SAMPLE_RATE = 48000  # vocoder output (BWE); muxed as AAC
MAX_PROMPT_CHARS = 8000

#: (width, height) per aspect for each resolution tier. Every canvas is a multiple of 64 (stage 1
#: runs at half resolution and its latent must stay a multiple of the VAE's 32x spatial factor).
TIERS: dict[str, dict[str, tuple[int, int]]] = {
    "540p": {
        "3:2": (896, 576),
        "2:3": (576, 896),
        "16:9": (960, 576),
        "9:16": (576, 960),
        "1:1": (768, 768),
        "4:3": (832, 640),
        "3:4": (640, 832),
    },
    "720p": {
        "3:2": (1088, 704),
        "2:3": (704, 1088),
        "16:9": (1280, 704),
        "9:16": (704, 1280),
        "1:1": (960, 960),
        "4:3": (1088, 832),
        "3:4": (832, 1088),
    },
    # Upstream's default canvas (ltx_pipelines.distilled: stage 1 at 768x512, output 2x) is 1536x1024.
    "1024p": {
        "3:2": (1536, 1024),
        "2:3": (1024, 1536),
        "16:9": (1792, 1024),
        "9:16": (1024, 1792),
        "1:1": (1280, 1280),
        "4:3": (1408, 1024),
        "3:4": (1024, 1408),
    },
    "1080p": {"16:9": (1920, 1088), "9:16": (1088, 1920)},
}
#: Upstream's default output canvas aspect (1536x1024).
DEFAULT_ASPECT = "3:2"

DEFAULT_WARMUP_PROMPT = (
    "A slow cinematic tracking shot through a quiet morning market: wooden stalls stacked with fruit, steam "
    "rising from a cart of noodles, an old vendor arranging oranges while a tabby cat threads between crates, "
    "warm low sunlight cutting through canvas awnings, shallow depth of field. Distant chatter, a kettle "
    "whistling and footsteps on wet stone."
)


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


def snap_frames(num_frames: int) -> int:
    """Floor onto the 8n+1 grid the causal VAE decodes exactly, like upstream ``snap_frames_to_grid``."""
    n = max(int(num_frames), 9)
    return ((n - 1) // TEMPORAL_COMPRESSION) * TEMPORAL_COMPRESSION + 1


def frames_for_seconds(seconds: float) -> int:
    return snap_frames(round(float(seconds) * FPS) + 1)


#: Upstream ``PipelineParams.seed``: a request without a seed reproduces the reference CLI's default.
DEFAULT_SEED = 10
#: Upstream ``AutoDuration`` bounds for the duration head.
AUTO_MIN_SECONDS, AUTO_MAX_SECONDS = 1.0, 20.0


@dataclass
class ServerConfig:
    profile: str
    mesh_shape: str
    record: dict
    weights_dir: str | None
    weights_repo: str
    weights_revision: str | None
    cache_dir: str | None
    out_dir: str
    queue_max: int
    out_keep: int
    job_history: int
    warmup: bool
    api_key: str | None
    model_id: str = "ltx-2.5-distilled"
    warmup_prompt: str = DEFAULT_WARMUP_PROMPT
    extra_env: dict = field(default_factory=dict)

    @property
    def mesh_rows(self) -> int:
        return int(self.mesh_shape.split("x")[0])

    @property
    def mesh_cols(self) -> int:
        return int(self.mesh_shape.split("x")[1])

    # ---- profile record accessors
    @property
    def tiers(self) -> list[str]:
        return list(self.record["tiers"])

    @property
    def default_tier(self) -> str:
        return self.record["default_tier"]

    @property
    def max_frames(self) -> dict[str, int]:
        return dict(self.record["max_frames"])

    @property
    def default_aspect(self) -> str:
        return self.record.get("default_aspect", DEFAULT_ASPECT)

    @property
    def default_frames(self) -> int:
        return int(self.record["default_frames"])

    @property
    def warm_shapes(self) -> list[dict]:
        return list(self.record.get("warm_shapes", []))

    @property
    def precompile_shapes(self) -> list[dict]:
        """Shapes compiled on the first boot after the warm shapes (see LTXEngine._precompile_shape): every length
        the duration head can pick at the default canvas, then the profile's listed extras. Later boots skip
        them (markers beside the persistent kernel cache)."""
        if not self.record.get("precompile", False):
            return []
        shapes: list[dict] = []
        warm = {(s["width"], s["height"], s["num_frames"]) for s in self.warm_shapes}
        if self.warm_shapes and self.record.get("auto_duration", True):
            w, h = self.warm_shapes[0]["width"], self.warm_shapes[0]["height"]
            lo = int(AUTO_MIN_SECONDS * FPS)
            lo = ((lo - 1) // 8 + (1 if (lo - 1) % 8 else 0)) * 8 + 1  # snap up onto 8k+1, as the duration head does
            hi = min(self.max_frames.get(self.default_tier, self.default_frames), int(AUTO_MAX_SECONDS * FPS))
            shapes += [{"width": w, "height": h, "num_frames": f} for f in range(lo, hi + 1, 8)]
        shapes += list(self.record.get("precompile_shapes", []))
        seen, out = set(warm), []
        for s in shapes:
            key = (s["width"], s["height"], s["num_frames"])
            if key not in seen:
                seen.add(key)
                out.append(s)
        return out

    @property
    def capabilities(self) -> dict:
        return {
            "model": self.model_id,
            "profile": self.profile,
            "mesh": self.mesh_shape,
            "modes": ["t2va", "i2va", "kf2va"],
            "fps": FPS,
            "audio": {"sample_rate": AUDIO_SAMPLE_RATE, "channels": 2, "codec": "aac"},
            "tiers": {t: {a: {"width": w, "height": h} for a, (w, h) in TIERS[t].items()} for t in self.tiers},
            "default_tier": self.default_tier,
            "default_aspect_ratio": self.default_aspect,
            "frames": {
                "grid": "8n+1",
                "default": self.default_frames,
                "max_by_tier": self.max_frames,
            },
            "canvas_multiple": CANVAS_MULTIPLE,
            "image_conditioning": {"max_images": 4, "positions": ["first", "last", "<frame index>"]},
            "decoder": self.record.get("decoder", "conv"),
            "precision": self.record.get("precision", "bf16"),
            "warm_shapes": self.warm_shapes,
            "queue_max": self.queue_max,
        }


def resolve_mesh_shape() -> str:
    shape = os.environ.get("LTX_MESH_SHAPE", "").strip().lower()
    if shape:
        return shape
    device = os.environ.get("MESH_DEVICE", "").strip().upper()
    if device in MESH_BY_DEVICE:
        return MESH_BY_DEVICE[device]
    raise RuntimeError("set LTX_MESH_SHAPE (1x1, 1x2, 2x2) or MESH_DEVICE (P150, P300, P150X2, P300X2, P150X4)")


def load_records(path: Path = CONFIG_DEFAULTS) -> dict:
    return json.loads(path.read_text())


def _resolve_weights_dir(repo: str, revision: str | None) -> str | None:
    """Local snapshot holding every file the pipeline opens; offline first, then the Hub."""
    explicit = os.environ.get("LTX25_ROOT")
    if explicit and os.path.isdir(explicit):
        return explicit
    from huggingface_hub import snapshot_download

    kwargs = dict(repo_id=repo, revision=revision, allow_patterns=list(WEIGHT_ALLOW_PATTERNS))
    try:
        return snapshot_download(local_files_only=True, **kwargs)
    except Exception:  # noqa: BLE001 - fall through to a download
        if _env_flag("HF_HUB_OFFLINE", False):
            raise
        return snapshot_download(**kwargs)


def build_config(resolve_paths: bool = True) -> ServerConfig:
    mesh_shape = resolve_mesh_shape()
    records = load_records()
    profile = os.environ.get("LTX_PROFILE") or records["by_mesh"].get(mesh_shape)
    if profile is None or profile not in records["profiles"]:
        raise RuntimeError(f"no LTX-2.5 serving profile for mesh {mesh_shape} (known: {sorted(records['by_mesh'])})")
    record = records["profiles"][profile]
    if record["mesh"] != mesh_shape:
        raise RuntimeError(f"profile {profile} is measured on mesh {record['mesh']}, not {mesh_shape}")
    repo = os.environ.get("LTX_WEIGHTS_REPO", HF_MODEL_DEFAULT)
    revision = os.environ.get("HF_REVISION") or os.environ.get("LTX_WEIGHTS_REVISION") or None
    weights_dir = _resolve_weights_dir(repo, revision) if resolve_paths else None
    return ServerConfig(
        profile=profile,
        mesh_shape=mesh_shape,
        record=record,
        weights_dir=weights_dir,
        weights_repo=repo,
        weights_revision=revision,
        cache_dir=os.environ.get("TT_DIT_CACHE_DIR"),
        out_dir=os.environ.get("LTX_OUT_DIR", "/tmp/ltx25-out"),
        queue_max=_env_int("LTX_MAX_QUEUE", 4),
        out_keep=_env_int("LTX_OUT_KEEP", 32),
        job_history=_env_int("LTX_JOB_HISTORY", 256),
        warmup=_env_flag("LTX_WARMUP", True),
        api_key=os.environ.get("LTX_API_KEY") or None,
    )
