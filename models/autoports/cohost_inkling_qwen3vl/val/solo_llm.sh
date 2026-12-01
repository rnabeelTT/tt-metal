#!/bin/bash
# Inkling alone: the published raahemnabeel/inkling-2-mini, profile p300x2 (its own 1.7M KV pool, 1M context); greedy
# outputs and the card benchmarks into <out_dir>. Run under the chips lock.
set -x
V=$(cd "$(dirname "$0")" && pwd); OUT=${1:?out_dir}; mkdir -p "$OUT"; cd "$OUT"
t0=$(date +%s)
tt-model serve raahemnabeel/inkling-2-mini --local-only --no-update-check --profile p300x2 --port 18000 > serve.log 2>&1
echo "serve rc $? after $(( $(date +%s) - t0 )) s"
M=$(curl -s localhost:18000/v1/models | python3 -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")
LLM_MODEL=$M python3 $V/probe.py llm 18000 solo_llm.json
MODEL=$M python3 $V/realtext.py 18000 1,0 > realtext_solo.txt 2>&1
MODEL=$M python3 $V/bench_card.py 18000 128:128:1,128:128:8,128:128:32 > bench_solo.txt 2>&1
tt-model stop raahemnabeel/inkling-2-mini
