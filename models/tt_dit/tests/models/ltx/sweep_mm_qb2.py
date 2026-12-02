# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Wall-clock blocking sweep for the LTX-2.5 DiT minimal_matmuls at QuietBox 2 (2x2, TP=2) shapes.

The 2x2 per-chip token counts (M=7040 stage 2 / 1760 stage 1 at 720p 121f) had no entry on the 11x10
grid, so every DiT linear ran the 8x8x8 default. One chip per process; run four in parallel with
TT_METAL_VISIBLE_DEVICES=<n> and --part n/4:

    python models/tt_dit/tests/models/ltx/sweep_mm_qb2.py --part 0/4 --out sweeps/mm_part0.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time

import torch

import ttnn

# (M, K, N, fused activation) per DiT linear, per chip. ff1 carries the fused GELU.
SHAPES = [
    (M, K, N, act)
    for M in [int(m) for m in os.environ.get("QB2_SWEEP_M", "7040,1760").split(",")]
    for (K, N, act) in (
        (4096, 6144, None),  # attn1 qkv
        (4096, 8192, "gelu"),  # ff1
        (8192, 4096, None),  # ff2
        (4096, 2048, None),  # attn2 q / a2v
        (2048, 2048, None),  # to_out
        (4096, 1024, None),  # audio cross projections
        (128, 2048, None),  # proj_in
        (4096, 128, None),  # proj_out
    )
]

L1_BUDGET_KB = 1250


def l1_kb(mb, kb, nb, out_bytes=2, fp32_acc=True):
    tile = 2  # KB per bf16 tile
    in0 = 2 * mb * kb * tile
    in1 = 2 * kb * nb * tile
    out = mb * nb * tile * out_bytes / 2
    interm = mb * nb * (4 if fp32_acc else 2)
    return in0 + in1 + out + interm


def candidates(M, K, N):
    mt, kt, nt = math.ceil(M / 32), math.ceil(K / 32), math.ceil(N / 32)
    for mb, kb, nb in itertools.product((2, 4, 6, 8, 10, 12, 16), (2, 4, 8, 16), (1, 2, 4, 6, 8, 10, 12, 16)):
        if mb > mt or kb > kt or nb > nt or kt % kb:
            continue
        if l1_kb(mb, kb, nb) > L1_BUDGET_KB:
            continue
        for sh, sw in ((2, 2), (1, 4), (4, 1), (1, 2), (2, 1), (1, 1)):
            if mb % sh == 0 and nb % sw == 0:
                yield mb, kb, nb, (sh, sw)
                break  # largest legal subblock first; subblock is a secondary knob


def run_one(device, x, w, cfg, act, compute, iters=8):
    def call():
        return ttnn.experimental.minimal_matmul(
            input_tensor=x, weight_tensor=w, config=cfg, fused_activation=act, compute_kernel_config=compute
        )

    out = call()
    ttnn.synchronize_device(device)
    ttnn.deallocate(out)
    t0 = time.perf_counter()
    outs = [call() for _ in range(iters)]
    ttnn.synchronize_device(device)
    dt = (time.perf_counter() - t0) / iters
    for o in outs:
        ttnn.deallocate(o)
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weight-dtype", default="bf16", choices=("bf16", "bf8"))
    args = ap.parse_args()
    idx, n = (int(v) for v in args.part.split("/"))
    shapes = SHAPES[idx::n]

    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    grid = device.compute_with_storage_grid_size()
    wdt = ttnn.bfloat16 if args.weight_dtype == "bf16" else ttnn.bfloat8_b
    fidelity = ttnn.MathFidelity.HiFi2 if args.weight_dtype == "bf16" else ttnn.MathFidelity.LoFi
    compute = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    results = {}
    try:
        for M, K, N, act_name in shapes:
            act = ttnn.UnaryOpType.GELU_TANH if act_name == "gelu" else None
            x = ttnn.from_torch(torch.randn(1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
            w = ttnn.from_torch(torch.randn(K, N) * 0.02, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device)
            rows = []
            default = ttnn.MinimalMatmulConfig(
                M_block_size=8,
                K_block_size=8,
                N_block_size=min(8, math.ceil(N / 32)),
                subblock_h=2,
                subblock_w=2 if min(8, math.ceil(N / 32)) % 2 == 0 else 1,
                compute_with_storage_grid_size=grid,
            )
            base = run_one(device, x, w, default, act, compute)
            for mb, kb, nb, (sh, sw) in candidates(M, K, N):
                cfg = ttnn.MinimalMatmulConfig(
                    M_block_size=mb,
                    K_block_size=kb,
                    N_block_size=nb,
                    subblock_h=sh,
                    subblock_w=sw,
                    compute_with_storage_grid_size=grid,
                )
                try:
                    dt = run_one(device, x, w, cfg, act, compute)
                except Exception as exc:  # noqa: BLE001 - an L1 overflow is a skipped candidate
                    print(f"  skip {mb},{kb},{nb},{sh}x{sw}: {str(exc).splitlines()[0][:80]}", flush=True)
                    continue
                rows.append((dt, mb, kb, nb, sh, sw))
            rows.sort()
            best = rows[0]
            key = f"{M},{K},{N}"
            results[key] = {
                "best": list(best[1:]),
                "best_us": round(best[0] * 1e6, 1),
                "default_us": round(base * 1e6, 1),
                "top5": [[round(r[0] * 1e6, 1), *r[1:]] for r in rows[:5]],
            }
            print(f"{key}: best {best[1:]} {best[0]*1e6:.1f} us vs default {base*1e6:.1f} us", flush=True)
            ttnn.deallocate(x)
            ttnn.deallocate(w)
            with open(args.out, "w") as f:
                json.dump(results, f, indent=1)
    finally:
        ttnn.close_mesh_device(device)


if __name__ == "__main__":
    main()
