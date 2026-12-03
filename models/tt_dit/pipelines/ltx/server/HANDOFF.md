# LTX-2.5 on QB2 — handoff (updated 2026-12-03)

Where the LTX-2.5 (Lightricks/LTX-2.5, distilled) bring-up on QuietBox 2 stands, and how to pick it up on another machine.

## State

- **Branch** `raahem/ltx-2.5` (= `origin/ltx-rt` + `origin/ttp/t48-ltx25-integrated` + this work). Port notes: `models/tt_dit/models/LTX2_5_PORT.md`.
- **Live** `raahemnabeel/ltx-2.5` on HF: public and listed in the tt-model catalog (2026-12-03). Container package
  (tt-model v5.1, kind `tt-dit-server`), image `tt-model/ltx-2.5:3e460296bb2c` built from tag `published/ltx-2.5`
  (go-live fixes + the Gemma-trace fix + demo/samples card, republished 2026-12-03; first release was `6ecbf759e9f4`).
  Visibility: `HfApi().update_repo_settings(repo, private=False)` (the `hf repos settings --no-private` form errors). Profiles `p300x2` (default) and `p300x2-fast`.
  - Release gate on the built image: cold first boot 2322 s (precompile 1347 s), warm boot 280 s, fast boot 251 s;
    byte-identical repeats after canvas churn and after I2V; fast off-shape requests 422; a fresh Hub pull reproduces
    the gate's bytes.
- **Original machine wiped** of everything LTX. The second QB2 re-gated the first package from scratch and found and
  fixed the issues under "Go-live fixes" below; they are in the live image.
- Only p300x2 (2x2 mesh) is supported. p150 / p150x2 were not attempted: the bf16 DiT alone is ~22 GB per chip on 4 chips.

## Serving code

`models/tt_dit/pipelines/ltx/server/`: `app.py` (FastAPI job API), `engine.py`, `config.py`, `config_defaults.json`
(profiles), `tt-model.yaml` (package + model card with measured numbers). Pipeline:
`models/tt_dit/pipelines/ltx/pipeline_ltx25_distilled.py`. Duration head: `models/tt_dit/models/duration_head_ltx.py`.

Profiles (`config_defaults.json`):

| profile | what | measured (warm, with audio, HTTP job time) |
| --- | --- | --- |
| `p300x2` | upstream recipe: bf16, 8+3 steps, ancestral Euler on both stages, 1536x1024 default, duration head, seed 10, untraced, dynamic load + host offload | 1536x1024 auto 19-22 s; 1536x1024 5 s 28 s; 1080p 5 s 36 s; 720p 5 s 24 s; i2v 22-39 s |
| `p300x2-fast` | bf8 DiT, 6+1 steps, everything resident, traced at 1280x704x121, which is the only canvas it accepts | 7.1 s t2v, 9.0 s i2v |

Deviations from upstream `ltx_pipelines.distilled` (both from 4-chip memory):
1. DiffVAE decoder only up to 1280x704x121 (`LTX25_DIFFVAE_MAX_VOLUME`); larger clips use the conv VAE.
2. Duration head capped at 5 s (10 s at 540p) instead of 20 s.

## Resume on a new machine

```bash
git clone -b raahem/ltx-2.5 <fork> && cd tt-metal && ./build_metal.sh && ./create_venv.sh
hf auth login                      # Lightricks/LTX-2.5 is gated
# Name the files positionally: `--include a b c` makes hf treat b and c as filenames and
# silently drop the include filter, which skips the 42 GB DiT.
hf download Lightricks/LTX-2.5 --revision 69ecadd4932572caf956135d41cbcdbd697aa442 \
  diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors vae/ltx-2.5-video-vae-conv-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
  model_patches/ltx-2.5-duration-head-bf16.safetensors
```

- **Packaged server:** `tt-model serve raahemnabeel/ltx-2.5 [--profile p300x2-fast]` → `localhost:20000`.
- **Dev server from the checkout:** `models/tt_dit/tests/models/ltx/qb2_tools/` — edit the paths in `env.sh`, then
  `serve.sh <log>` (resets the board, port 20001), `wait_ready.sh <log>`, `LTX_URL=http://127.0.0.1:20001 req.sh requests/auto.json out.mp4`.
- **Repackage:** `tt-model package --container models/tt_dit/pipelines/ltx/server/tt-model.yaml --out ~/tt-model-builds`, then push;
  move tag `published/ltx-2.5` to the build commit.
- **Pytest path:** `models/tt_dit/tests/models/ltx/test_pipeline_ltx25_distilled.py` (mesh param `qb2_2x2sp1tp0nl2_line_is_fsdp1`;
  `LTX_DYNAMIC_LOAD`, `LTX_IS_FSDP` overrides).

Host needs: 1 GB hugepages, ~75 GB disk for weights, ~125 GB host RAM (host offload keeps paged weights in RAM).
Run without `TT_DIT_CACHE_DIR` unless disk is plentiful (converted cache ~70 GB).

## Go-live fixes (2026-12-02/03, second QB2)

- **Shape-bank host-RAM leak**: every canvas/length kept its upsampler + conv decoder (and host copies) forever, also
  pinned via ever-growing coresident-exclusion sets. Now LRU (`LTX_SHAPE_BANK_MAX`, default 2) plus the pinned
  boot-warmed shapes; stale modules are pruned from the exclusion sets. Server RSS levels off at ~120 GB.
- **Device DRAM leak -> OOM**: DiffVAE instance plan/RoPE caches, NA gather indices and the audio zero / tril caches
  grew per canvas (only the module-level plan cache was cleared). Dropped on shape change under dynamic load. Not per
  job: that cost ~11 s at 720p and, for the CCL buffers, broke byte-reproducibility.
- **One DRAM OOM killed the engine**: it now pages everything off, retries once, and keeps serving.
- **Upstream recipe drift**: ltx-pipelines >= 1.4 samples both distilled stages with ancestral Euler (stage 2 at
  seed + 20000). `LTX25_S2_ANCESTRAL=1` in `p300x2`. A/B: CLIP 30.8 vs 31.2 (5 prompts), visually indistinguishable.
- **Fast profile, pre-existing, root-caused**: an I2V after an off-canvas request decoded to noise and corrupted every
  traced gen after it. Cause: the Gemma encode trace, captured at boot, was never released by `rewarm()`. The
  off-canvas gen reloads the home upsampler/decoder elsewhere on its way back; the next *new* prompt replayed the stale
  Gemma capture, whose activations now covered the decoder weights (a cached prompt skips Gemma, which is why an
  earlier I2V with the same prompt "protected" later ones). Fix: `reset_traces()` releases the Gemma trace too
  (`release_trace()` on both Gemma pairs), the engine rewarms before the first home-shape gen after an off-shape one
  (I2V included), and off-shape gens encode untraced. Verified with `only_shape` lifted (540p round trips, I2V right
  after, new prompts on both canvases): all byte-identical to the clean runs, except the first 540p gen after a
  return, which differed at 43.7 dB PSNR (not corruption; not chased). `p300x2-fast` still serves only its traced
  canvas: other ones run eager, no faster than the default profile, and cost a re-capture on the way back.
  `LTX_DEBUG_RESIDENCY=1` logs every module load/eviction with its first weight's address.
- **First-boot compile of every auto length** (`precompile: true`, 13 lengths at 1536x1024) with markers under
  `TT_METAL_CACHE/ltx25-precompiled/<ttnn version>/<profile>/` so later boots skip it.
- `LTX_API_KEY`, per-job memory line in the log, `runtime.lock` pinned to the published lock.
- **Demo**: `server/demo_gradio.py` (Gradio client for the HTTP API; follows `/v1/capabilities`). The card embeds
  seven sample clips from `samples/` in the HF repo, uploaded separately (`tt-model push` only replaces `code/` and
  `image/`, so they persist across republishes).

## Quality evaluation (done)

Tools in `models/tt_dit/tests/models/ltx/qb2_tools/` (README has the parity recipe): `quality_eval.py` (CLIP,
first/last-frame fidelity), `run_ref.py` (upstream CPU reference with noise record/inject, per-step dumps, fp32 DiT),
`ref_parity.py`. Numbers are on the card. Key result: against an fp32-DiT reference with the same noise, TT frames
are at PCC 0.934 / 22.4 dB while upstream's own bf16 run is at 0.840 / 18.5 dB; teacher-forced per step the DiT
matches at >= 0.9956. Video PCC end to end is bounded by the sampler's sensitivity, not by the port.

## Traps already hit (don't re-debug)

- Kernel 7.0: pinning mmapped files livelocked in `__split_huge_pmd` → `MADV_NOHUGEPAGE` (pinned_memory.cpp, tensor serialization).
- 2x2 with `sp_axis=0` gives quadrant-transposed frames → use sp_axis=1 / tp_axis=0 (asserted in vae_ltx.py).
- Traces are single-shape: eager runs (other shapes, i2v, DiffVAE plan caches) move weights and corrupt traces →
  `rewarm()` after eager in traced profiles; default profile is untraced.
- Per-shape state must be released on shape change: CCL ping-pong buffers, DiffVAE NA plans, transition IO, L1_SMALL
  conv configs (`_release_shape_buffers`), and DiffVAE plans + halo buffers after every DiffVAE decode.
- `from_device` duplicates replicated shards → host OOM; dedup is opt-in (`mark_offload_dedup`) for DiT and Gemma only
  (VAE has per-device masks).
- Sweep-winning blockings can overflow in-model L1: cap matmul CBs ~800 KB, conv3d halo shard ~78 KB at s4_res
  (`qb2_tools/emit_*.py` apply the caps; raw sweeps in `qb2_tools/sweeps/`).
- Container exit 139 on stop (UMD mutex EPERM) → `atexit` `os._exit(0)` in app.py.
- JIT cache + sweeps fill disk fast; `~/.cache/tt-metal-cache` is safe to clear.
- Traced static profile: do not free tensors a captured trace may hold (e.g. the audio zero cache) on shape change.
- Reproducibility checks: compare back-to-back repeats *and* a repeat after canvas churn. Reallocating the CCL /
  fused-norm buffers every job broke even back-to-back repeats (PCC 0.9999 drift).
