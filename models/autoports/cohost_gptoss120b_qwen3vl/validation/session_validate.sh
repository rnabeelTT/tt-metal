#!/bin/bash
# Validation on a running group (serve port 18000). Logs to group_full.log are followed separately.
set -x
cd ~/cohost-g120-build/val
R=~/cohost-g120-build/val/recipe-g120.toml
curl -s localhost:18006/ > status_boot.json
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
python3 llm_probe.py long http://localhost:18000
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
grep -c "Out of Memory" group_full.log
