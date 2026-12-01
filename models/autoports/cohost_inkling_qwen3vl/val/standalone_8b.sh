#!/bin/bash
# Standalone references: raahemnabeel/qwen3-vl-embedding-8b (chip 0) and -reranker-8b (chip 2), p150 profiles, their
# own defaults; dumps probe outputs into <out_dir>. Run under the chips lock (flock ~/.cache/ttdr-chips.lock ...).
set -x
V=$(cd "$(dirname "$0")" && pwd); OUT=${1:?out_dir}; mkdir -p "$OUT"; cd "$OUT"
t0=$(date +%s)
tt-model serve raahemnabeel/qwen3-vl-embedding-8b --local-only --no-update-check --profile p150 --device-id 0 --port 18005 --detach
tt-model serve raahemnabeel/qwen3-vl-reranker-8b --local-only --no-update-check --profile p150 --device-id 2 --port 18004 --detach
for i in $(seq 1 240); do
  e=$(curl -s -o /dev/null -w '%{http_code}' localhost:18005/health); r=$(curl -s -o /dev/null -w '%{http_code}' localhost:18004/health)
  [ "$e" = 200 ] && [ "$r" = 200 ] && break; sleep 10
done
echo "ready after $(( $(date +%s) - t0 )) s (embed $e rerank $r)"
python3 $V/probe.py embed 18005 solo_embed.json
python3 $V/probe.py rerank 18004 solo_rerank.json
tt-model stop raahemnabeel/qwen3-vl-embedding-8b
tt-model stop raahemnabeel/qwen3-vl-reranker-8b
