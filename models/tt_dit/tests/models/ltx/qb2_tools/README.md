# LTX-2.5 QB2 bring-up tools

Dev helpers used to bring up and tune LTX-2.5 on a QuietBox 2 (2x p300c, 2x2 mesh), kept with the branch.

- `env.sh` – venv + `LTX25_ROOT` (HF snapshot of `Lightricks/LTX-2.5`); edit paths for your checkout.
- `serve.sh <log>` / `wait_ready.sh <log>` – reset the board and run the server bare-metal on :20001.
- `req.sh <request.json> <out.mp4>` – submit a job, poll, download (`LTX_URL` defaults to the container port 20000).
- `requests/` – the request bodies used for the card's measurements.
- `emit_conv_blockings.py <sweep dir>` – turn `bruteforce_conv3d_sweep_ltx.py` results into `utils/conv3d.py` `_BLOCKINGS` rows.
- `emit_mm.py <dir>` – turn `sweep_mm_qb2.py` results into `utils/matmul.py` rows (L1-capped).
- `sweeps/` – raw conv3d sweep results at 720p (`qb2_720p`), 1536x1024 (`qb2_1536`) and 1080p (`qb2_1080`).
