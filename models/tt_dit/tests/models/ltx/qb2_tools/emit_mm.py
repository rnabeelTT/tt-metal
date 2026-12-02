"""Print grid_11_10 matmul entries from sweep_mm_qb2 JSONs: fastest top-5 pick within 2.5% of the winner whose
CBs stay <= ~800 KB (the DiT keeps L1 buffers the isolated sweep does not), kept only if >= 2% faster than 8x8x8."""
import glob
import json
import sys


def l1(mb, kb, nb):
    return 2 * mb * kb * 2 + 2 * kb * nb * 2 + mb * nb * 2 + mb * nb * 4


rows = []
for f in sorted(glob.glob(sys.argv[1] + "/part*.json")):
    for k, v in json.load(open(f)).items():
        best = v["top5"][0][0]
        ok = [r for r in v["top5"] if l1(*r[1:4]) <= 800 and r[0] <= best * 1.025]
        if not ok or ok[0][0] >= 0.98 * v["default_us"]:
            continue
        r = ok[0]
        M, K, N = (int(x) for x in k.split(","))
        rows.append(
            (
                -M,
                K,
                N,
                f"    ({M}, {K}, {N}): ({r[1]}, {r[2]}, {r[3]}, ({r[4]}, {r[5]})),  # {r[0]:.0f} us vs {v['default_us']:.0f} us default",
            )
        )
print("\n".join(r[3] for r in sorted(rows)))
