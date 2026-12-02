#!/bin/bash
# Stop any running dev server, reset the board, start the server; log to $1.
LOG=${1:-/home/raahem/ltx25/logs/server.log}
for p in $(pgrep -f "python -m uvicorn --host 127.0.0.1 --port 20001"); do kill $p; done
for i in $(seq 90); do pgrep -f "python -m uvicorn --host 127.0.0.1 --port 20001" >/dev/null || break; sleep 1; done
pkill -9 -f "python -m uvicorn --host 127.0.0.1 --port 20001"
tt-smi -r >/dev/null 2>&1
source /home/raahem/ltx25/env.sh
export LTX_MESH_SHAPE=${LTX_MESH_SHAPE:-2x2} LTX_OUT_DIR=/home/raahem/ltx25/server-out
exec python -m uvicorn --host 127.0.0.1 --port 20001 --lifespan on --timeout-keep-alive 75 models.tt_dit.pipelines.ltx.server.app:app > "$LOG" 2>&1
