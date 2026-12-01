#!/bin/bash
# Stage the `code:` tree tt-model.yaml copies onto /opt/tt-metal of the Inkling-2-Mini image:
#   ./stage.sh <out_dir>
# Same Qwen3-VL code, shims and patches as the Ornith co-host images (../cohost_ornith_qwen3vl): the Inkling image's
# tt-metal is v0.79.0-dev20260909 (+986), the same release as Ornith's, with identical models/common/tensor_utils.py
# and models/common/modules/tt_ccl.py, so the v0.82 helper shim and the link-count edit carry over unchanged.
set -euo pipefail
OUT=${1:?usage: stage.sh <out_dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
ORN=$HERE/../cohost_ornith_qwen3vl
BASE=${BASE:-tt-model/inkling-2-mini:6342b70a70a6}
QWEN3VL=${QWEN3VL:-tt-model/qwen3-vl-embedding-8b:03461ae75cdb}
rm -rf "$OUT"; mkdir -p "$OUT/models/autoports" "$OUT/models/common"

# 1. Qwen3-VL model code + helpers the base image does not have (nothing it ships is replaced, except tensor_utils.py,
#    which gets the v0.82 helper appended)
c=$(docker create "$QWEN3VL")
for p in models/autoports/qwen_qwen3_vl_reranker_8b models/autoports/qwen_qwen3_vl_embedding_8b models/ttt_compat \
         models/tt_dit models/common/tt_ccl.py; do
  docker run --rm --entrypoint test "$BASE" ! -e "/opt/tt-metal/$p" || { echo "base already has $p" >&2; exit 1; }
  docker cp -q "$c:/opt/tt-metal/$p" "$OUT/$(dirname $p)/"
done
docker rm "$c" >/dev/null
sed -i 's/^    return ttnn.get_num_links(mesh_device, cluster_axis)$/    from models.common.modules.tt_ccl import get_num_links as v079_num_links\n\n    return v079_num_links(mesh_device, cluster_axis)/' \
  "$OUT/models/common/tt_ccl.py"
grep -q "ttnn.get_num_links" "$OUT/models/common/tt_ccl.py" && { echo "tt_ccl patch failed" >&2; exit 1; }
c=$(docker create "$BASE"); docker cp -q "$c:/opt/tt-metal/models/common/tensor_utils.py" "$OUT/models/common/"; docker rm "$c" >/dev/null
grep -q "def with_dram_sharded_cores_per_bank" "$OUT/models/common/tensor_utils.py" && { echo "base already has the v0.82 helper" >&2; exit 1; }
cat "$ORN/compat/tensor_utils_v082.py" >> "$OUT/models/common/tensor_utils.py"
for p in "$ORN"/patches/*.patch; do patch -p1 --forward --silent -d "$OUT" < "$p"; done
rm -rf "$OUT/models/autoports/qwen_qwen3_vl_reranker_8b/demo"   # gradio demo: not served here

# 2. the co-host adapter (embedder + reranker app members)
cp -r "$ORN/cohost_qwen3vl" "$OUT/"
# 3. the Inkling frontend's rpc shim (cohost_inkling_front/sitecustomize.py: why, in its docstring)
cp -r "$HERE/cohost_inkling_front" "$OUT/"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
find "$OUT" -name '*.orig' -delete
echo "$OUT"
