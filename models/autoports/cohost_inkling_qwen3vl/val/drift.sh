#!/bin/bash
# Inkling sequential (B=1) greedy: idle x2, while embed+rerank are busy x2, idle x2 again; prints agreement with the first.
V=$(cd "$(dirname "$0")" && pwd); OUT=${1:?out}; B=${2:-20000}; mkdir -p "$OUT"; cd "$OUT"
python3 $V/probe.py llm $B d_idle1.json >/dev/null; python3 $V/probe.py llm $B d_idle2.json >/dev/null
rm -f s.stop; python3 $V/sideload.py $B s.stop > side.txt 2>&1 & SP=$!; sleep 3
python3 $V/probe.py llm $B d_busy1.json >/dev/null; python3 $V/probe.py llm $B d_busy2.json >/dev/null
touch s.stop; wait $SP
python3 $V/probe.py llm $B d_idle3.json >/dev/null; python3 $V/probe.py llm $B d_idle4.json >/dev/null
for f in d_idle2 d_busy1 d_busy2 d_idle3 d_idle4; do echo -n "$f: "; python3 $V/probe.py cmp llm d_idle1.json $f.json | grep "llm vs llm:"; done
tail -1 side.txt; curl -s localhost:$((B+6))/ | python3 -c "import json,sys;print('late compiles', json.load(sys.stdin)['compiles_after_capture'])"
