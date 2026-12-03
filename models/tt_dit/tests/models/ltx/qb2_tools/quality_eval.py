# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Reference-free quality numbers for LTX-2.5 clips served over HTTP (CPU only, no device).

  clip  <prompt> <clip.mp4> ...        mean CLIP score (x100, open_clip ViT-B/32 'openai') over 8 evenly spaced
                                       frames -- the tt_dit video tests' metric (tests/dataset_eval/clip_encoder.py)
  frame <image> <clip.mp4> first|last  PCC and PSNR between the conditioning image and the clip's first or last
                                       frame, the image fitted to the canvas the way the pipeline does it
                                       (scale to cover, centre crop, bilinear; no CRF round trip)

Run from the tt-metal root with a python that has torch, open_clip and pillow:
  python models/tt_dit/tests/models/ltx/qb2_tools/quality_eval.py clip "a red fox ..." fox.mp4
Prints one JSON object per input.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def probe(path: str) -> tuple[int, int, int]:
    out = (
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,nb_read_frames",
                "-of",
                "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .split(",")
    )
    return int(out[0]), int(out[1]), int(out[2])


def frames(path: str, indices: list[int]) -> np.ndarray:
    """RGB uint8 frames at the given indices, decoded by index (not timestamp)."""
    w, h, _ = probe(path)
    sel = "+".join(f"eq(n\\,{i})" for i in indices)
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-vf",
            f"select='{sel}'",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3)
    assert len(arr) == len(indices), f"{path}: decoded {len(arr)} of {len(indices)} frames"
    return arr


def clip_score(prompt: str, path: str, n: int = 8) -> dict:
    import importlib.util

    # Load by path: a bare `tests` package elsewhere on sys.path shadows models/tt_dit/tests.
    src = Path(__file__).resolve().parents[3] / "dataset_eval" / "clip_encoder.py"
    spec = importlib.util.spec_from_file_location("ltx_eval_clip_encoder", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    CLIPEncoder = module.CLIPEncoder

    _, _, count = probe(path)
    idx = np.linspace(0, count - 1, n).astype(int).tolist()
    enc = clip_score.encoder = getattr(clip_score, "encoder", None) or CLIPEncoder()
    scores = [enc.get_clip_score(prompt, Image.fromarray(f)).item() * 100.0 for f in frames(path, idx)]
    return {
        "clip": path,
        "mean": round(float(np.mean(scores)), 3),
        "min": round(min(scores), 3),
        "max": round(max(scores), 3),
        "frames": idx,
    }


def fit(image: Image.Image, width: int, height: int) -> np.ndarray:
    """Pipeline's _load_conditioning_image geometry: scale to cover, centre crop."""
    scale = max(height / image.height, width / image.width)
    nw, nh = math.ceil(image.width * scale), math.ceil(image.height * scale)
    img = image.resize((nw, nh), Image.BILINEAR)
    top, left = (nh - height) // 2, (nw - width) // 2
    return np.asarray(img.crop((left, top, left + width, top + height)))


def frame_fidelity(image_path: str, path: str, which: str) -> dict:
    w, h, count = probe(path)
    ref = fit(Image.open(image_path).convert("RGB"), w, h).astype(np.float64)
    got = frames(path, [0 if which == "first" else count - 1])[0].astype(np.float64)
    pcc = float(np.corrcoef(ref.ravel(), got.ravel())[0, 1])
    mse = float(np.mean((ref - got) ** 2))
    psnr = float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)
    return {"clip": path, "frame": which, "pcc": round(pcc, 4), "psnr_db": round(psnr, 2)}


def main(argv: list[str]) -> None:
    mode = argv[1]
    if mode == "clip":
        for path in argv[3:]:
            print(json.dumps(clip_score(argv[2], path)), flush=True)
    elif mode == "frame":
        print(json.dumps(frame_fidelity(argv[2], argv[3], argv[4])), flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
