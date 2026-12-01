#!/bin/bash
# Hardware session: the cohost group (gpt-oss-120b + embed + rerank), all 4 chips. Under the chips lock.
set -x
cd ~/cohost-g120-build/val
R=~/cohost-g120-build/val/recipe-g120.toml
M=~/cohost-g120-build/build/cohost-gptoss-120b-qwen3vl/tt_kernel_manifest.json
PROFILE=${PROFILE:-p300x2}
t0=$(date +%s)
tt-model serve $M --local-only --no-update-check --profile $PROFILE --port 18000 --detach
C=""
for i in $(seq 1 720); do
  C=$(docker ps --format '{{.Names}}' | grep cohost-gptoss | head -1)
  [ -z "$C" ] && { echo CONTAINER_DIED; break; }
  docker logs $C 2>&1 | grep -q "cohost: all members ready" && break
  sleep 10
done
echo "GROUP ready after $(( $(date +%s) - t0 )) s"
C=$(docker ps -a --format '{{.Names}}' | grep cohost-gptoss | head -1)
docker logs -f $C > group_full.log 2>&1 &
sleep 2; cp group_full.log group_boot.log
grep -v DEBUG group_boot.log | grep -i -E "capacity|kv|blocks|qwen3vl-cohost|cohost:|mesh|Error|Traceback|TT_THROW|TT_FATAL" | tail -40
[ -n "$(docker ps -q --filter name=cohost-gptoss)" ] || { tt-model stop $M; exit 1; }
curl -s localhost:18006/ > status_boot.json; head -c 3000 status_boot.json; echo
# sequential: each member alone
python3 llm_probe.py greedy http://localhost:18000 grp_greedy_idle.json
python3 llm_probe.py cmp solo_greedy.json grp_greedy_idle.json
python3 probe8b.py embed http://localhost:18005 grp_embed.json
python3 probe8b.py cmp-embed solo_embed.json grp_embed.json
python3 probe8b.py rerank http://localhost:18004 grp_rerank.json
python3 probe8b.py cmp-rerank solo_rerank.json grp_rerank.json
# interleaved: LLM greedy while embed/rerank run the whole time
rm -f stop.busy; python3 busy8b.py 18000 stop.busy > busy1.log 2>&1 & BP=$!
sleep 3
python3 llm_probe.py greedy http://localhost:18000 grp_greedy_busy.json
python3 probe8b.py embed http://localhost:18005 grp_embed_busy.json
python3 probe8b.py rerank http://localhost:18004 grp_rerank_busy.json
touch stop.busy; wait $BP; cat busy1.log
python3 llm_probe.py cmp solo_greedy.json grp_greedy_busy.json
python3 probe8b.py cmp-embed grp_embed.json grp_embed_busy.json
python3 probe8b.py cmp-rerank grp_rerank.json grp_rerank_busy.json
python3 llm_probe.py tools http://localhost:18000
# reranker labelled set through the group
python3 rerank_ab.py run http://localhost:18004 Qwen/Qwen3-VL-Reranker-8B rerank_set.json grp_ab_vl8b.json
python3 rerank_ab.py cmp rerank_set.json ab_vl8b.json grp_ab_vl8b.json
# load: LLM alone, then with the 8B members busy
(cd ~/tt-deep-research && uv run ttdr bench decode -c 1 -c 8 -c 32 --tokens 256 --recipe $R)
rm -f stop.busy; python3 busy8b.py 18000 stop.busy > busy2.log 2>&1 & BP=$!
sleep 3
(cd ~/tt-deep-research && uv run ttdr bench decode -c 1 -c 8 -c 32 --tokens 256 --recipe $R)
touch stop.busy; wait $BP; cat busy2.log
# after load: greedy again
python3 llm_probe.py greedy http://localhost:18000 grp_greedy_after.json
python3 llm_probe.py cmp solo_greedy.json grp_greedy_after.json
curl -s localhost:18006/ > status_after.json; head -c 3000 status_after.json; echo
grep -c "compiled .* program(s) after trace capture" group_full.log
grep -v DEBUG group_full.log | grep -i -E "after trace capture|error|TT_THROW" | tail -10
ts=$(date +%s); tt-model stop $M; echo "stop took $(( $(date +%s) - ts )) s"
sleep 2; tail -15 group_full.log
