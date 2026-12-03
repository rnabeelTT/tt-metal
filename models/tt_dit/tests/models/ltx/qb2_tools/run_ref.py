# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU reference run of upstream LTX-2.5 distilled (ltx_pipelines.distilled.DistilledPipeline).

Needs its own venv with upstream installed (github.com/Lightricks/LTX-2 at c3a7efb, ltx-core/ltx-pipelines 1.6.3):
  uv venv venv --python 3.12
  uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
  uv pip install --no-sources -e LTX-2/packages/ltx-core -e LTX-2/packages/ltx-pipelines
768x512x41 runs in ~4 min (bf16) / ~10 min (--dit-dtype fp32) on 12 cores, 37 / 108 GB peak RSS.

Drives the unmodified upstream pipeline (stream_chunks) and only wraps its blocks to
(a) record intermediates and (b) label / record / optionally replace every torch.randn draw
made by ltx_core / ltx_pipelines code, so a later TT comparison can feed identical noise.

Outputs in --out:
  text_embeddings.safetensors   video_encoding, audio_encoding, attention_mask (post embeddings-connector)
  stage1.safetensors            video (1,128,F,H/2/32,W/2/32), audio (1,8,T,16)  final stage-1 latents
  upsampled.safetensors         video (1,128,F,H/32,W/32)  (audio passes through untouched)
  stage2.safetensors            video, audio  final stage-2 latents
  video_frames.npy              float32 (F,H,W,3) in [0,1];  video_frames_u8.npy uint8
  audio_waveform.npy            float32 (channels, samples); audio_meta.json has sampling_rate
  noise_draws.safetensors       every recorded randn draw, keyed by label (see REPORT.md)
  output.mp4, run_meta.json

Noise injection: --inject-noise FILE.safetensors. Any key present there whose label matches a
draw replaces that draw (shape must match; dtype is cast to the draw's dtype). The original draw
is still made so generator state is unchanged for the following draws.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import resource
import sys
import time
from pathlib import Path

# The LTX-2.5 split checkpoint (HF snapshot dir); LTX25_ROOT overrides.
SNAP = Path(
    os.environ.get("LTX25_ROOT")
    or os.path.expanduser(
        "~/.cache/huggingface/hub/models--Lightricks--LTX-2.5/snapshots/69ecadd4932572caf956135d41cbcdbd697aa442"
    )
)
P = {
    "transformer": SNAP / "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoder": SNAP / "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "diffvae": SNAP / "vae/ltx-2.5-video-vae-bf16.safetensors",
    "convvae": SNAP / "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "audio_vae": SNAP / "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "upsampler": SNAP / "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    "duration_head": SNAP / "model_patches/ltx-2.5-duration-head-bf16.safetensors",
}


class StopRun(Exception):
    pass


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


class NoiseTap:
    """Global torch.randn wrapper: labels every draw coming from ltx_core/ltx_pipelines code."""

    def __init__(self, torch, inject: dict | None, record: bool):
        self.torch = torch
        self.real = torch.randn
        self.inject = inject or {}
        self.used = set()
        self.record = record
        self.draws: dict[str, object] = {}
        self.log: list[dict] = []
        self.phase = "prepare"
        self.counters: dict[tuple[str, str], int] = {}

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        logging.info("[phase] %s  (peak RSS so far %.1f GB)", phase, rss_gb())

    def _label(self, fn: str) -> str:
        key = (self.phase, fn)
        k = self.counters.get(key, 0)
        self.counters[key] = k + 1
        if fn == "_sample_noise":  # GaussianNoiser: video first, then audio, per DiffusionStage call
            return f"{self.phase}.init.{['video', 'audio'][k] if k < 2 else k}"
        if fn == "_get_plain_noise":  # ancestral loop: per step, video then audio
            return f"{self.phase}.ancestral.step{k // 2}.{['video', 'audio'][k % 2]}"
        return f"{self.phase}.{fn}.{k}"

    def __call__(self, *args, **kwargs):
        out = self.real(*args, **kwargs)
        f = sys._getframe(1)
        mod = f.f_globals.get("__name__", "")
        if f.f_code.co_name == "__init__" or not (mod.startswith("ltx_core") or mod.startswith("ltx_pipelines")):
            return out
        label = self._label(f.f_code.co_name)
        gen = kwargs.get("generator")
        entry = {
            "label": label,
            "caller": f"{mod}.{f.f_code.co_name}:{f.f_lineno}",
            "shape": list(out.shape),
            "dtype": str(out.dtype),
            "generator_initial_seed": gen.initial_seed() if gen is not None else None,
        }
        if label in self.inject:
            inj = self.inject[label]
            assert tuple(inj.shape) == tuple(out.shape), f"inject {label}: {tuple(inj.shape)} != {tuple(out.shape)}"
            out = inj.to(dtype=out.dtype, device=out.device).clone()
            self.used.add(label)
            entry["injected"] = True
        self.log.append(entry)
        logging.info("[randn] %s", entry)
        if self.record:
            self.draws[label] = out.detach().clone().contiguous()
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prompt", default="A red fox trots across a snowy meadow at sunrise, its breath visible in the cold air."
    )
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--decoder", choices=["diffvae", "conv"], default="diffvae")
    ap.add_argument("--inject-noise", type=Path, default=None)
    ap.add_argument("--no-record-noise", action="store_true")
    ap.add_argument("--stop-after", choices=["text", "stage1", "upsample", "stage2", "full"], default="full")
    ap.add_argument("--stage1-sigmas", type=str, default=None, help="comma list override (smoke tests only)")
    ap.add_argument(
        "--dit-dtype", choices=["bf16", "fp32"], default="bf16", help="fp32: build only the 22B DiT in float32"
    )
    ap.add_argument("--dump-steps", type=Path, default=None, help="per-step transformer I/O dump dir")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--auto-tiling",
        action="store_true",
        help="upstream AUTO_TILING (fails on CPU: queries accelerator free memory); default untiled",
    )
    ap.add_argument("--out", type=Path, default=Path("ref_out"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(args.threads)

    from ltx_core.model.video_vae import AUTO_TILING
    from ltx_pipelines import distilled as D
    from ltx_pipelines.utils.blocks import VideoDecoder
    from ltx_pipelines.utils.constants import DISTILLED_SIGMAS, STAGE_2_DISTILLED_SIGMAS
    from ltx_pipelines.utils.model_paths import ModelPaths

    inject = load_file(str(args.inject_noise)) if args.inject_noise else None
    tap = NoiseTap(torch, inject, record=not args.no_record_noise)
    torch.randn = tap  # global: upstream calls torch.randn via the module attribute

    t0 = time.time()
    timings: dict[str, float] = {}
    meta: dict = {"args": {k: str(v) for k, v in vars(args).items()}}

    def save(name, tensors):
        save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items() if v is not None}, str(args.out / name))
        logging.info("saved %s", args.out / name)

    model_paths = ModelPaths.from_split(
        transformer_path=str(P["transformer"]),
        text_encoder_path=str(P["text_encoder"]),
        video_vae_path=str(P["diffvae"]),
        audio_vae_path=str(P["audio_vae"]),
        duration_head_path=str(P["duration_head"]),
    )
    device = torch.device("cpu")
    pipe = D.DistilledPipeline(
        model_paths=model_paths,
        spatial_upsampler_path=str(P["upsampler"]),
        loras=(),
        device=device,
    )
    if args.decoder == "conv":
        pipe.video_decoder = VideoDecoder(str(P["convvae"]), torch.bfloat16, device)
    meta["use_ancestral_sampler"] = pipe.use_ancestral_sampler
    logging.info("pipeline built in %.1fs; ancestral=%s", time.time() - t0, pipe.use_ancestral_sampler)

    # ---- wrappers (record + phase labels) ----
    pe = pipe.prompt_encoder

    def prompt_encoder(*a, **kw):
        tap.set_phase("text")
        ts = time.time()
        outs = pe(*a, **kw)
        timings["text_encoder"] = time.time() - ts
        o = outs[0]
        save(
            "text_embeddings.safetensors",
            {
                "video_encoding": o.video_encoding,
                "audio_encoding": o.audio_encoding,
                "attention_mask": o.attention_mask,
            },
        )
        if args.stop_after == "text":
            raise StopRun
        return outs

    pipe.prompt_encoder = prompt_encoder

    stage = pipe.stage
    calls = {"n": 0}

    class StageWrap:
        def __getattr__(self, name):
            return getattr(stage, name)

        def __call__(self, *a, **kw):
            calls["n"] += 1
            name = f"stage{calls['n']}"
            tap.set_phase(name)
            ts = time.time()
            v, au = stage(*a, **kw)
            timings[name] = time.time() - ts
            save(f"{name}.safetensors", {"video": v.latent, "audio": au.latent if au is not None else None})
            if args.dump_steps is not None:
                mods = kw.get("modalities")
                fps = mods.video.conditioning_fps if mods is not None and mods.video is not None else args.fps
                fin = {
                    "video": v.latent.detach().float().flatten(2).transpose(1, 2).contiguous()
                }  # b c f h w -> b (f h w) c
                if au is not None:
                    fin["audio"] = (
                        au.latent.detach().float().permute(0, 2, 1, 3).flatten(2).contiguous()
                    )  # b c t f -> b t (c f)
                flush_steps(name, fps, fin)
            if args.stop_after == name:
                raise StopRun
            return D.VideoAudio(v, au) if hasattr(D, "VideoAudio") else (v, au)

    pipe.stage = StageWrap()

    # ---- optional per-step dump (patchified token layout, fp32) ----
    step_buf: list[dict] = []
    if args.dump_steps is not None:
        args.dump_steps.mkdir(parents=True, exist_ok=True)
        from ltx_core.model.transformer import model as _tm

        def _f32(t):
            return t.detach().float().cpu().contiguous()

        def x0_forward(self, video, audio, perturbations):
            # Same three lines as upstream X0Model.forward, plus captures.
            vx, ax = self.velocity_model(video, audio, perturbations)
            dv = _tm.to_denoised(video.latent, vx, video.timesteps.per_token()) if vx is not None else None
            da = _tm.to_denoised(audio.latent, ax, audio.timesteps.per_token()) if ax is not None else None
            rec: dict = {"phase": tap.phase}
            for tag, m, vel, den in (("video", video, vx, dv), ("audio", audio, ax, da)):
                if m is None:
                    continue
                rec[f"x_in.{tag}"] = _f32(m.latent)
                rec[f"denoised.{tag}"] = _f32(den)
                rec[f"velocity.{tag}"] = _f32(vel)
                rec[f"sigma.{tag}"] = _f32(m.sigma.reshape(-1))  # Modality.sigma, shape (B,)
                rec[f"timestep_per_token.{tag}"] = _f32(m.timesteps.per_token().reshape(m.latent.shape[0], -1))
                rec[f"positions.{tag}"] = _f32(m.positions)
                rec[f"_x0_model_dtype.{tag}"] = den.to(m.latent.dtype)  # terminal-step x_out per upstream
                meta.setdefault("dump_dtypes", {})[tag] = {
                    "latent": str(m.latent.dtype),
                    "denoised": str(den.dtype),
                    "velocity": str(vel.dtype),
                    "positions": str(m.positions.dtype),
                    "timesteps_values_shape": list(m.timesteps.values.shape),
                    "timesteps_indexed": m.timesteps.indices is not None,
                    "attention_mask_is_none": m.attention_mask is None,
                }
            step_buf.append(rec)
            return dv, da

        _tm.X0Model.forward = x0_forward

    # ---- optional fp32 DiT (only the transformer; everything else unchanged) ----
    if args.dit_dtype == "fp32":
        import dataclasses

        from ltx_core.model.transformer import model as _tm2

        # Weights: DiffusionStage's non-streaming build passes no dtype (checkpoint bf16 is kept),
        # so ask the builder for float32. stage._dtype (latent-state dtype) stays bf16.
        _orig_build = stage._build_transformer
        stage._build_transformer = lambda **kw: _orig_build(dtype=torch.float32, **kw)
        # Inputs: upstream never casts Modality tensors to the weight dtype (it assumes they match),
        # so cast latent + text context to fp32 at the X0Model boundary. X0Model then returns fp32
        # x0 (to_denoised returns the sample dtype). The ancestral loop does its step math in fp32
        # and stores the state as the pipeline's hard-coded model_dtype=bf16, as upstream does.
        _inner_fwd = _tm2.X0Model.forward

        def _fp32_fwd(self, video, audio, perturbations):
            def up(m):
                if m is None:
                    return None
                return dataclasses.replace(
                    m, latent=m.latent.float(), context=m.context.float() if m.context is not None else None
                )

            return _inner_fwd(self, up(video), up(audio), perturbations)

        _tm2.X0Model.forward = _fp32_fwd
        meta[
            "dit_dtype"
        ] = "fp32 weights+activations; inputs cast at X0Model; x0 fp32; loop state bf16 (upstream model_dtype)"

    def flush_steps(stage_name: str, fps: float, final_latents: dict) -> None:
        recs = [r for r in step_buf if r["phase"] == stage_name]
        if not recs:
            return
        for i, r in enumerate(recs):
            out = {k: v for k, v in r.items() if k != "phase" and not k.startswith(("_x0_model_dtype", "positions."))}
            for tag in ("video", "audio"):
                if f"x_in.{tag}" not in r:
                    continue
                # x_out(i) is exactly what the loop hands the transformer at step i+1; on the
                # terminal step upstream sets latent = denoised.to(model_dtype).
                out[f"x_out.{tag}"] = (
                    recs[i + 1][f"x_in.{tag}"] if i + 1 < len(recs) else _f32(r[f"_x0_model_dtype.{tag}"])
                )
            save_file(
                {k: v.clone() for k, v in out.items()}, str(args.dump_steps / f"{stage_name}_step{i}.safetensors")
            )
        inputs = {k: v for k, v in recs[0].items() if k.startswith("positions.")}
        for k in list(inputs):  # positions are fixed within a stage; check it
            assert all(torch.equal(r[k], inputs[k]) for r in recs), k
        inputs["fps"] = torch.tensor([fps], dtype=torch.float32)
        inputs["sigmas_schedule"] = torch.tensor(meta[f"{stage_name}_sigmas"], dtype=torch.float32)
        for tag, lat in final_latents.items():
            inputs[f"final_patchified.{tag}"] = lat
        save_file({k: v.clone() for k, v in inputs.items()}, str(args.dump_steps / f"{stage_name}_inputs.safetensors"))
        logging.info("dumped %d steps for %s to %s", len(recs), stage_name, args.dump_steps)
        step_buf[:] = [r for r in step_buf if r["phase"] != stage_name]

    up = pipe.upsampler

    class UpWrap:
        def __getattr__(self, name):
            return getattr(up, name)

        def __call__(self, latent):
            tap.set_phase("upsample")
            ts = time.time()
            out = up(latent)
            timings["upsample"] = time.time() - ts
            save("upsampled.safetensors", {"video": out})
            if args.stop_after == "upsample":
                raise StopRun
            return out

    pipe.upsampler = UpWrap()

    vd, ad = pipe.video_decoder, pipe.audio_decoder

    # Upstream CPU bug: AudioDecoder builds the vocoder in bf16 and relies on
    # torch.autocast(device_type="cpu", dtype=float32), which CPU autocast does not support
    # (silently disabled) -> "Input type (float) and bias type (BFloat16)". Build the vocoder in
    # fp32 instead, which is what upstream does on MPS and documents as bit-identical.
    _voc_builder = ad._vocoder_builder

    class _Fp32VocoderBuilder:
        def __getattr__(self, name):
            return getattr(_voc_builder, name)

        def build(self, device, dtype):
            return _voc_builder.build(device=device, dtype=torch.float32)

    ad._vocoder_builder = _Fp32VocoderBuilder()

    class VDWrap:
        def __getattr__(self, name):
            return getattr(vd, name)

        def __call__(self, *a, **kw):
            tap.set_phase("video_decode")
            meta["video_decoder_class_ckpt"] = vd.checkpoint_path
            meta["video_decode_tiling"] = repr(a[1] if len(a) > 1 else kw.get("tiling_config"))
            return vd(*a, **kw)

    class ADWrap:
        def __getattr__(self, name):
            return getattr(ad, name)

        def __call__(self, *a, **kw):
            tap.set_phase("audio_decode")
            ts = time.time()
            out = ad(*a, **kw)
            timings["audio_decode"] = time.time() - ts
            return out

    pipe.video_decoder = VDWrap()
    pipe.audio_decoder = ADWrap()

    s1 = (
        DISTILLED_SIGMAS
        if args.stage1_sigmas is None
        else torch.tensor([float(x) for x in args.stage1_sigmas.split(",")])
    )
    meta["stage1_sigmas"] = s1.tolist()
    meta["stage2_sigmas"] = STAGE_2_DISTILLED_SIGMAS.tolist()

    status = "full"
    segments = []
    try:
        with torch.inference_mode():
            chunks, num_frames, tiling = pipe.stream_chunks(
                prompt=args.prompt,
                seed=args.seed,
                height=args.height,
                width=args.width,
                frame_rate=args.fps,
                images=[],
                num_frames=args.num_frames,
                tiling_config=AUTO_TILING if args.auto_tiling else None,
                stage_1_sigmas=s1,
            )
            meta["resolved_num_frames"] = num_frames
            meta["tiling_config"] = repr(tiling)
            ts = time.time()
            for seg in chunks:  # lazily runs stage1 -> upsample -> stage2 -> decode
                segments.append(seg)
            timings["decode_total_incl_audio(after stage2)"] = (
                time.time() - ts - sum(timings.get(k, 0) for k in ("stage1", "upsample", "stage2"))
            )
    except StopRun:
        status = f"stopped after {args.stop_after}"

    if segments:
        video = torch.cat([s.video for s in segments], 0).float().cpu()
        np.save(args.out / "video_frames.npy", video.numpy())
        np.save(args.out / "video_frames_u8.npy", (video.clamp(0, 1) * 255).round().to(torch.uint8).numpy())
        auds = [s.audio for s in segments if s.audio is not None]
        if auds:
            wav = torch.cat([a.waveform for a in auds], -1).float().cpu()
            np.save(args.out / "audio_waveform.npy", wav.numpy())
            json.dump(
                {"sampling_rate": auds[0].sampling_rate, "shape": list(wav.shape)},
                open(args.out / "audio_meta.json", "w"),
            )
        meta["video_shape"] = list(video.shape)
        try:
            from ltx_pipelines.utils.media_io import encode_media_segments

            encode_media_segments(
                iter(segments), fps=args.fps, output_path=str(args.out / "output.mp4"), video_chunks_number=None
            )
        except Exception as e:  # mp4 is a nice-to-have
            logging.warning("mp4 encode failed: %r", e)
            meta["mp4_error"] = repr(e)

    if tap.draws:
        save("noise_draws.safetensors", tap.draws)
    if inject:
        meta["injected_used"] = sorted(tap.used)
        meta["injected_unused"] = sorted(set(inject) - tap.used)
    meta.update(status=status, timings_s=timings, wall_s=time.time() - t0, peak_rss_gb=rss_gb(), randn_log=tap.log)
    json.dump(meta, open(args.out / "run_meta.json", "w"), indent=1)
    logging.info(
        "DONE status=%s wall=%.1fs peak_rss=%.1fGB timings=%s", status, meta["wall_s"], meta["peak_rss_gb"], timings
    )


if __name__ == "__main__":
    main()
