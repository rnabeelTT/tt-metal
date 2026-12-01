#!/bin/bash
# Hardware session: standalone embedder (chip 0) + reranker (chip 2), dump outputs, stop. Run under the chips lock.
set -x
V=~/cohost-g120-build/val
cd $V
t0=$(date +%s)
tt-model serve raahemnabeel/qwen3-vl-embedding-8b --local-only --no-update-check --profile p150 --device-id 0 --port 18005 --detach
tt-model serve raahemnabeel/qwen3-vl-reranker-8b --local-only --no-update-check --profile p150 --device-id 2 --port 18004 --detach
for i in $(seq 1 240); do
  e=$(curl -s -o /dev/null -w '%{http_code}' localhost:18005/health); r=$(curl -s -o /dev/null -w '%{http_code}' localhost:18004/health)
  [ "$e" = 200 ] && [ "$r" = 200 ] && break; sleep 10
done
echo "ready after $(( $(date +%s) - t0 )) s (embed $e rerank $r)"
python3 probe8b.py embed http://localhost:18005 solo_embed.json
python3 probe8b.py rerank http://localhost:18004 solo_rerank.json
python3 probe8b.py embed http://localhost:18005 solo_embed2.json
python3 probe8b.py cmp-embed solo_embed.json solo_embed2.json
tt-model logs raahemnabeel/qwen3-vl-embedding-8b 2>&1 | tail -5
tt-model stop raahemnabeel/qwen3-vl-embedding-8b
tt-model stop raahemnabeel/qwen3-vl-reranker-8b
docker ps --format '{{.Names}} {{.Status}}'
