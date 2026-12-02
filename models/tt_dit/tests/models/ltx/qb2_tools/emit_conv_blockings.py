"""Print _BLOCKINGS entries from bruteforce conv3d sweep JSONs (only winners that beat the table).

For the full-resolution s4 sites the halo prefetch shard ((T+2)(H+2)(W+2) * C_in_block * 2 bytes) must fit the
~78 KB of L1 the decoder leaves free, so pick the fastest top-20 entry under that cap there.
"""

import glob
import json
import os
import sys

S4_SHARD_CAP = 78 * 1024
out = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    d = json.load(open(f))
    if not d.get("best_blocking") or d["best_us"] >= d["table_us"]:
        continue
    best, best_us = d["best_blocking"], d["best_us"]
    note = ""
    if os.path.basename(f).startswith("s4_res"):
        ok = [
            r
            for r in d["top_20"]
            if r["status"] == "ok"
            and (r["blocking"][2] + 2) * (r["blocking"][3] + 2) * (r["blocking"][4] + 2) * r["blocking"][0] * 2
            <= S4_SHARD_CAP
        ]
        if ok and ok[0]["blocking"] != best:
            note = f" (winner {tuple(best)} {best_us:.0f}us exceeds the in-model halo shard)"
            best, best_us = ok[0]["blocking"], ok[0]["us"]
    t, h, w = d["table_key"]
    key = (d["h_factor"], d["w_factor"], d["C_in"], d["C_out"], tuple(d["kernel"]), t, h, w)
    pcc = (d.get("output_check") or {}).get("pcc")
    out.append(
        f"    {key}: {tuple(best)},  # {best_us:.0f}us, {d['table_us'] / best_us:.1f}x vs fallback, pcc {pcc:.5f}{note}"
    )
print("\n".join(out))
