#!/bin/bash
# The group's checks against a served group on <base> (default 20000); outputs into <out_dir>.
# Run while the chips lock is held by the serving session.
set -x
V=$(cd "$(dirname "$0")" && pwd); OUT=${1:?out_dir}; B=${2:-20000}; mkdir -p "$OUT"; cd "$OUT"
curl -s localhost:$((B+6))/ > status_ready.json
python3 $V/probe.py group $B group1.json
python3 $V/probe.py sizes $B sizes.json
python3 $V/realtext.py $B 1,0 > realtext_alone.txt 2>&1
python3 $V/bench_card.py $B 128:128:1,128:128:8,128:128:32,1024:256:1 > bench_alone.txt 2>&1
rm -f side.stop; python3 $V/sideload.py $B side.stop > side.txt 2>&1 & SP=$!
sleep 5
python3 $V/realtext.py $B 1 > realtext_busy.txt 2>&1
python3 $V/bench_card.py $B 128:128:1,128:128:8,128:128:32 > bench_busy.txt 2>&1
touch side.stop; wait $SP
python3 $V/probe.py group $B group2.json
curl -s localhost:$((B+6))/ > status_end.json
python3 $V/probe.py cmp llm group1.json group2.json > cmp_llm.txt
python3 $V/probe.py cmp embed group1.json group1.json > cmp_embed_self.txt
python3 $V/probe.py cmp embed group1.json group2.json > cmp_embed_after.txt
python3 $V/probe.py cmp rerank group1.json group2.json > cmp_rerank_after.txt
echo done
