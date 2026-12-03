# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""PCC of a TT LTX-2.5 generation against the upstream CPU reference, given identical noise (CPU only).

Both sides run the same prompt, seed, canvas and decoder with the reference's recorded noise draws
(TT: LTX_DEBUG_NOISE_FILE=<ref>/noise_draws.safetensors). Inputs:
  --ref DIR        reference output dir: stage2.safetensors, video_frames_u8.npy, audio_waveform.npy
  --tt-latents F   TT LTX_DUMP_LATENTS file (*.gen<N>.pt: {"video": (B, N, C), "audio": (B, N, C)})
  --tt-frames F    TT LTX_DUMP_FRAMES file ((F, H, W, C) uint8)
  --tt-audio F     TT LTX_DUMP_AUDIO file (the decoded audio object: a tensor, or .waveform / ["waveform"])
Prints one JSON object.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file


def pcc(a, b) -> float:
    a = torch.as_tensor(np.asarray(a, dtype=np.float64)).flatten()
    b = torch.as_tensor(np.asarray(b, dtype=np.float64)).flatten()
    assert a.numel() == b.numel(), f"size mismatch {a.numel()} vs {b.numel()}"
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)


def logmel(w: np.ndarray, sr: int = 48000, n_fft: int = 2048, hop: int = 480, n_mels: int = 128) -> torch.Tensor:
    """Log-mel magnitude, phase-free: a sample-level waveform PCC punishes sub-sample phase shifts that
    are inaudible, so the spectrogram is the meaningful audio comparison."""
    x = torch.as_tensor(np.atleast_2d(w), dtype=torch.float32)
    spec = torch.stft(x, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True).abs() ** 2
    freqs = torch.linspace(0, sr / 2, spec.shape[-2])
    mel = lambda f: 2595 * torch.log10(1 + f / 700)  # noqa: E731
    edges = torch.linspace(mel(torch.tensor(0.0)), mel(torch.tensor(sr / 2)), n_mels + 2)
    hz = 700 * (10 ** (edges / 2595) - 1)
    fb = torch.zeros(n_mels, spec.shape[-2])
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = torch.clamp(torch.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), min=0)
    return torch.log(fb @ spec + 1e-8)


def waveform(obj) -> np.ndarray:
    for get in (lambda o: o.waveform, lambda o: o["waveform"], lambda o: o.audio, lambda o: o[0]):
        try:
            obj = get(obj)
            break
        except Exception:  # noqa: BLE001
            continue
    w = torch.as_tensor(obj).float().squeeze().numpy()
    return w if w.ndim == 1 else w.reshape(-1, w.shape[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--tt-latents")
    ap.add_argument("--tt-frames")
    ap.add_argument("--tt-audio")
    ap.add_argument("--tt-stages", help="TT LTX_DUMP_STAGES file (text embeddings, stage-1 output, upsampled latent)")
    a = ap.parse_args()
    ref = Path(a.ref)
    out: dict = {"ref": str(ref)}

    if a.tt_stages:
        st = torch.load(a.tt_stages, map_location="cpu")
        te = load_file(ref / "text_embeddings.safetensors")
        mask = te["attention_mask"][0].bool()
        for key, ref_key in (("v_embeds", "video_encoding"), ("a_embeds", "audio_encoding")):
            if st.get(key) is None:
                continue
            r = te[ref_key][0].float()
            t = st[key].reshape(-1, r.shape[-1]).float()
            real = r[mask] if t.shape[0] != r.shape[0] else r
            t = t[-real.shape[0] :] if t.shape[0] != real.shape[0] and t.shape[0] > real.shape[0] else t
            if t.shape == real.shape:
                out[f"text_{key}_pcc"] = round(pcc(real, t), 5)
            else:
                out[f"text_{key}_shapes"] = [list(real.shape), list(t.shape)]

        def flat_video(v):  # (B, C, F, H, W) -> b (f h w) c
            v = v.float()
            return v.permute(0, 2, 3, 4, 1).reshape(v.shape[0], -1, v.shape[1])

        def flat_audio(x):  # (B, C, T, F) -> b t (c f)
            x = x.float()
            return x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)

        r1 = load_file(ref / "stage1.safetensors")
        ru = load_file(ref / "upsampled.safetensors")
        rv1, ra1 = flat_video(r1["video"]), flat_audio(r1["audio"])
        out["stage1_video_latent_pcc"] = round(pcc(rv1, st["s1_video"].reshape(1, -1, 128)[:, : rv1.shape[1]]), 5)
        out["stage1_audio_latent_pcc"] = round(pcc(ra1, st["s1_audio"].reshape(1, -1, 128)[:, : ra1.shape[1]]), 5)
        ru_v = flat_video(ru["video"] if "video" in ru else next(iter(ru.values())))
        out["upsampled_latent_pcc"] = round(pcc(ru_v, st["upsampled"].reshape(1, -1, 128)[:, : ru_v.shape[1]]), 5)

    if a.tt_latents:
        ref_s2 = load_file(ref / "stage2.safetensors")
        rv = ref_s2["video"].float()  # (B, C, F, H, W)
        rv = rv.permute(0, 2, 3, 4, 1).reshape(rv.shape[0], -1, rv.shape[1])  # b (f h w) c
        ra = ref_s2["audio"].float()  # (B, C, T, F)
        ra = ra.permute(0, 2, 1, 3).reshape(ra.shape[0], ra.shape[2], -1)  # b t (c f)
        tt = torch.load(a.tt_latents, map_location="cpu")
        tv, ta = tt["video"].float(), tt["audio"].float()
        tv = tv.reshape(1, -1, tv.shape[-1])[:, : rv.shape[1]]
        ta = ta.reshape(1, -1, ta.shape[-1])[:, : ra.shape[1]]
        out["stage2_video_latent_pcc"] = round(pcc(rv, tv), 5)
        out["stage2_audio_latent_pcc"] = round(pcc(ra, ta), 5)

    if a.tt_frames:
        rf = np.load(ref / "video_frames_u8.npy")
        tf = torch.load(a.tt_frames, map_location="cpu").numpy()
        assert rf.shape == tf.shape, f"frames {rf.shape} vs {tf.shape}"
        out["video_pcc"] = round(pcc(rf, tf), 5)
        out["video_psnr_db"] = round(psnr_u8(rf, tf), 2)
        out["video_frame_pcc_min"] = round(min(pcc(rf[i], tf[i]) for i in range(len(rf))), 5)

    if a.tt_audio:
        rw = np.load(ref / "audio_waveform.npy")
        tw = waveform(torch.load(a.tt_audio, map_location="cpu", weights_only=False))
        n = min(rw.shape[-1], tw.shape[-1])
        out["audio_samples"] = [int(rw.shape[-1]), int(tw.shape[-1])]
        out["audio_pcc"] = round(pcc(rw[..., :n], tw[..., :n]), 5)
        out["audio_logmel_pcc"] = round(pcc(logmel(rw[..., :n]), logmel(tw[..., :n])), 5)

    print(json.dumps(out))


if __name__ == "__main__":
    main()
