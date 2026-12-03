# LTX-2.5 QB2 bring-up tools

Dev helpers used to bring up and tune LTX-2.5 on a QuietBox 2 (2x p300c, 2x2 mesh), kept with the branch.

- `env.sh` – venv + `LTX25_ROOT` (HF snapshot of `Lightricks/LTX-2.5`); edit paths for your checkout.
- `serve.sh <log>` / `wait_ready.sh <log>` – reset the board and run the server bare-metal on :20001.
- `req.sh <request.json> <out.mp4>` – submit a job, poll, download (`LTX_URL` defaults to the container port 20000).
- `requests/` – the request bodies used for the card's measurements.
- `emit_conv_blockings.py <sweep dir>` – turn `bruteforce_conv3d_sweep_ltx.py` results into `utils/conv3d.py` `_BLOCKINGS` rows.
- `emit_mm.py <dir>` – turn `sweep_mm_qb2.py` results into `utils/matmul.py` rows (L1-capped).
- `sweeps/` – raw conv3d sweep results at 720p (`qb2_720p`), 1536x1024 (`qb2_1536`) and 1080p (`qb2_1080`).
- `quality_eval.py` – reference-free numbers from served clips (CPU): `clip <prompt> <mp4>...` (mean CLIP x100 over
  8 frames, the tt_dit video tests' metric) and `frame <image> <mp4> first|last` (conditioning-frame PCC / PSNR).
- `run_ref.py` – upstream CPU reference with noise record/inject and per-step dumps (own venv, see its docstring).
- `ref_parity.py` – PCC against the upstream CPU reference (`ltx_pipelines.distilled`) given identical noise.

## Parity against upstream

The TT pipeline has env-gated debug hooks (all off by default) for a like-for-like comparison:

| env | effect |
| --- | --- |
| `LTX_DEBUG_NOISE_FILE=<f>` | use the reference's recorded noise draws (`stage{1,2}.init.*`, `stage{1,2}.ancestral.step{i}.*`) |
| `LTX_DUMP_STAGES=<f>` | text embeddings, stage-1 output and upsampled latent (needs `LTX_DEVICE_RESIDENT=0`) |
| `LTX_DUMP_STEPS=<dir>` | running latents after every denoise step |
| `LTX_DEBUG_FORCE_XIN=<dir>` | with `<dir>/ENABLE` present, start every step from the reference's per-step input (teacher forcing) |
| `LTX_DUMP_LATENTS` / `LTX_DUMP_FRAMES` / `LTX_DUMP_AUDIO` | stage-2 latents, raw uint8 frames, decoded waveform |
| `LTX_DEBUG_RESIDENCY=1` | log every top-level module load / eviction with its first weight's device address |

Recipe: run the reference with `--decoder conv --dump-steps` (it records its noise), then serve with
`LTX_DEBUG_NOISE_FILE`, the dumps, `LTX25_DIFFVAE_MAX_VOLUME=0` (conv decoder, which draws no noise),
`LTX_DEVICE_RESIDENT=0` and `LTX_WARMUP=0`, request the same prompt/seed/canvas, and run `ref_parity.py`.
Use a length whose stage-1 grid needs no SP padding (e.g. 41 frames at 768x512).
