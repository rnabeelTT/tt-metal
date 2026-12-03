#!/bin/bash
# usage: req.sh <json file> <out.mp4>
B=${LTX_URL:-http://127.0.0.1:20000}
AUTH=(); [ -n "$LTX_API_KEY" ] && AUTH=(-H "Authorization: Bearer $LTX_API_KEY")
R=$(curl -s "${AUTH[@]}" $B/v1/videos/generations -H 'Content-Type: application/json' -d @"$1")
ID=$(echo "$R" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("id",""))' 2>/dev/null)
[ -z "$ID" ] && { echo "submit failed: $R" | head -c 400; echo; exit 1; }
echo "id=$ID"
for i in $(seq 900); do
  S=$(curl -s "${AUTH[@]}" $B/v1/videos/generations/$ID) || exit 1
  st=$(echo "$S" | python3 -c 'import json,sys; print(json.load(sys.stdin)["status"])' 2>/dev/null) || { echo "bad poll: $S" | head -c 300; exit 1; }
  case $st in completed|failed|cancelled) break;; esac; sleep 2
done
echo "$S" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["status"], d["elapsed_s"], (d["error"] or "")[:300], json.dumps(d["timings"]))'
[ "$st" = completed ] && curl -s "${AUTH[@]}" $B/v1/videos/generations/$ID/download -o "$2" && ls -la "$2"
