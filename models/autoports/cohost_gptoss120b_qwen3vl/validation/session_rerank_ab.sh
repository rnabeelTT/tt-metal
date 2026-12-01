#!/bin/bash
# Hardware session: VL-8B reranker (chip 2) and Qwen3-Reranker-4B (chip 3), 30-question labelled set. Under the chips lock.
set -x
cd ~/cohost-g120-build/val
tt-model serve raahemnabeel/qwen3-vl-reranker-8b --local-only --no-update-check --profile p150 --device-id 2 --port 18004 --detach
tt-model serve raahemnabeel/qwen3-reranker-4b --local-only --no-update-check --profile p150 --device-id 3 --port 18014 --detach
for i in $(seq 1 180); do
  a=$(curl -s -o /dev/null -w '%{http_code}' localhost:18004/health); b=$(curl -s -o /dev/null -w '%{http_code}' localhost:18014/health)
  [ "$a" = 200 ] && [ "$b" = 200 ] && break
  docker ps --format '{{.Names}}' | grep -q reranker-4b || break
  sleep 10
done
echo "health vl8b $a r4b $b"
python3 rerank_ab.py run http://localhost:18004 Qwen/Qwen3-VL-Reranker-8B rerank_set.json ab_vl8b.json
python3 rerank_ab.py run http://localhost:18014 Qwen/Qwen3-Reranker-4B rerank_set.json ab_r4b.json
python3 rerank_ab.py cmp rerank_set.json ab_vl8b.json ab_r4b.json
docker logs tt-model-qwen3-reranker-4b-p150 2>&1 | grep -v DEBUG | tail -5
tt-model stop raahemnabeel/qwen3-vl-reranker-8b
tt-model stop raahemnabeel/qwen3-reranker-4b
