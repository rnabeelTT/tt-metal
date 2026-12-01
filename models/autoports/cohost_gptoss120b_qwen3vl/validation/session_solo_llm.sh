#!/bin/bash
# Hardware session: gpt-oss-120b package alone (p150x4 profile = the group's LLM settings), all 4 chips. Under the chips lock.
set -x
cd ~/cohost-g120-build/val
R=~/cohost-g120-build/val/recipe-g120.toml
t0=$(date +%s)
tt-model serve jashansinghTT/gpt-oss-120b-blackhole-fast --local-only --no-update-check --profile p150x4 --port 18000 --detach
for i in $(seq 1 540); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:18000/v1/models)" = 200 ] && break
  docker ps --format '{{.Names}}' | grep -q gpt-oss-120b || { echo CONTAINER_DIED; break; }
  sleep 10
done
echo "SOLO ready after $(( $(date +%s) - t0 )) s"
C=$(docker ps --format '{{.Names}}' | grep gpt-oss-120b)
docker logs -f $C > solo_full.log 2>&1 &
sleep 2
grep -v DEBUG solo_full.log | grep -i -E "capacity|GiB|kv|blocks" | tail -15
python3 llm_probe.py greedy http://localhost:18000 solo_greedy.json
python3 llm_probe.py greedy http://localhost:18000 solo_greedy2.json
python3 llm_probe.py cmp solo_greedy.json solo_greedy2.json
python3 llm_probe.py tools http://localhost:18000
(cd ~/tt-deep-research && uv run ttdr bench decode -c 1 -c 8 -c 32 --tokens 256 --recipe $R)
python3 llm_probe.py greedy http://localhost:18000 solo_greedy3.json
python3 llm_probe.py cmp solo_greedy.json solo_greedy3.json
grep -v DEBUG solo_full.log | tail -5
tt-model stop jashansinghTT/gpt-oss-120b-blackhole-fast
