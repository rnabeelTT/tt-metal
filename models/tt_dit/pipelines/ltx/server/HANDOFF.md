# LTX-2.5 on QB2 — handoff (2026-12-02)

Where the LTX-2.5 (Lightricks/LTX-2.5, distilled) bring-up on QuietBox 2 stands, and how to pick it up on another machine.

## State

- **Branch** `raahem/ltx-2.5` (= `origin/ltx-rt` + `origin/ttp/t48-ltx25-integrated` + this work). Port notes: `models/tt_dit/models/LTX2_5_PORT.md`.
- **Published** `raahemnabeel/ltx-2.5` on HF, **still private**, container package (tt-model v5.1, kind `tt-dit-server`),
  image built from tag `published/ltx-2.5` = `57053b98f7e`. Profiles `p300x2` (default) and `p300x2-fast`.
  - Make it public: `hf repos settings raahemnabeel/ltx-2.5 --no-private`; catalog: `tt-model publish raahemnabeel/ltx-2.5`.
- **Original machine wiped** of everything LTX (weights, image, caches, scratch). Nothing exists outside git + HF.
- Only p300x2 (2x2 mesh) is supported. p150 / p150x2 were not attempted: the bf16 DiT alone is ~22 GB per chip on 4 chips.

## Serving code

`models/tt_dit/pipelines/ltx/server/`: `app.py` (FastAPI job API), `engine.py`, `config.py`, `config_defaults.json`
(profiles), `tt-model.yaml` (package + model card with measured numbers). Pipeline:
`models/tt_dit/pipelines/ltx/pipeline_ltx25_distilled.py`. Duration head: `models/tt_dit/models/duration_head_ltx.py`.

Profiles (`config_defaults.json`):

| profile | what | measured (warm, with audio, HTTP job time) |
| --- | --- | --- |
| `p300x2` | upstream recipe: bf16, 8+3 steps, 1536x1024 default, duration head, seed 10, untraced, dynamic load + host offload | 1536x1024 auto 20.6-29 s; 1536x1024 5 s 30 s; 1080p 5 s 36 s; 720p 5 s 24 s; i2v 34-53 s |
| `p300x2-fast` | bf8 DiT, 6+1 steps, everything resident, traced at 1280x704x121, 540p/720p only | 7.1 s t2v, 9.0 s i2v |

Deviations from upstream `ltx_pipelines.distilled` (both from 4-chip memory):
1. DiffVAE decoder only up to 1280x704x121 (`LTX25_DIFFVAE_MAX_VOLUME`); larger clips use the conv VAE.
2. Duration head capped at 5 s (10 s at 540p) instead of 20 s.

## Resume on a new machine

```bash
git clone -b raahem/ltx-2.5 <fork> && cd tt-metal && ./build_metal.sh && ./create_venv.sh
hf auth login                      # Lightricks/LTX-2.5 is gated
hf download Lightricks/LTX-2.5 --revision 69ecadd4932572caf956135d41cbcdbd697aa442 \
  --include "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors" \
  "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" "vae/*-bf16.safetensors" \
  "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors" \
  "model_patches/ltx-2.5-duration-head-bf16.safetensors"
```

- **Packaged server:** `tt-model serve raahemnabeel/ltx-2.5 [--profile p300x2-fast]` → `localhost:20000`.
- **Dev server from the checkout:** `models/tt_dit/tests/models/ltx/qb2_tools/` — edit the paths in `env.sh`, then
  `serve.sh <log>` (resets the board, port 20001), `wait_ready.sh <log>`, `LTX_URL=http://127.0.0.1:20001 req.sh requests/auto.json out.mp4`.
- **Repackage:** `tt-model package --container models/tt_dit/pipelines/ltx/server/tt-model.yaml --out ~/tt-model-builds`, then push;
  move tag `published/ltx-2.5` to the build commit.
- **Pytest path:** `models/tt_dit/tests/models/ltx/test_pipeline_ltx25_distilled.py` (mesh param `qb2_2x2sp1tp0nl2_line_is_fsdp1`;
  `LTX_DYNAMIC_LOAD`, `LTX_IS_FSDP` overrides).

Host needs: 1 GB hugepages, ~75 GB disk for weights, ~110 GB host RAM (host offload keeps paged weights in RAM).
Run without `TT_DIT_CACHE_DIR` unless disk is plentiful (converted cache ~70 GB).

## Next step: quality evaluation (not done)

The card has no end-to-end quality numbers. Target what `jashansinghTT/minimax-h3-blackhole` publishes:
video PCC and audio PCC vs the PyTorch reference, CLIP score (mean over ~5 prompts), first-frame fidelity for i2v.

Plan:
1. Install upstream reference (`ltx_core` / `ltx_pipelines` from github.com/Lightricks/LTX-2) in a separate venv.
2. Fix prompt, seed and *initial noise*: dump the TT pipeline's stage-1/stage-2 noise and prompt embeddings
   (or feed the same torch-generated noise to both) so the comparison is deterministic.
3. Run the reference on CPU (fp32 or bf16) for small shapes first — e.g. 768x512 output, 33-49 frames — 22B on CPU is
   hours per clip. Compare per stage: Gemma embeddings, stage-1 latents, upsampled latents, stage-2 latents, decoded
   frames, audio. Then end-to-end PCC.
4. CLIP score (e.g. open_clip ViT-L/14, mean over sampled frames) on 5 prompts for `p300x2` and `p300x2-fast`.
5. Add an `eval` table to `tt-model.yaml` card `performance`, repackage, push.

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
