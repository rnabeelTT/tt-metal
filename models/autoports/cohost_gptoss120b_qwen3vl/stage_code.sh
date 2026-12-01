#!/bin/bash
# Stage the `code:` tree of the gpt-oss-120b + Qwen3-VL co-host package:  ./stage_code.sh <out-dir>
# Same recipe as ../cohost_ornith_qwen3vl/build.sh step 1, on the gpt-oss-120b image's tree:
#   - Qwen3-VL-Embedding-8B / -Reranker-8B model code + helpers from the qwen3-vl-embedding-8b package image
#     (only packages the base lacks; nothing the base ships is replaced, except models/common/tensor_utils.py,
#     which is the BASE's own file with the v0.82 helpers appended)
#   - the chip-sharded adapter cohost_qwen3vl (../cohost_ornith_qwen3vl/cohost_qwen3vl)
set -euo pipefail
OUT=${1:?usage: stage_code.sh <out-dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$HERE/../cohost_ornith_qwen3vl
BASE=${BASE:-tt-model/gpt-oss-120b-fast:42f539e33e0c}
QWEN3VL=${QWEN3VL:-tt-model/qwen3-vl-embedding-8b:03461ae75cdb}
rm -rf "$OUT"; mkdir -p "$OUT/models/autoports" "$OUT/models/common"
c=$(docker create "$QWEN3VL")
for p in models/autoports/qwen_qwen3_vl_reranker_8b models/autoports/qwen_qwen3_vl_embedding_8b models/ttt_compat \
         models/tt_dit; do
  docker run --rm --entrypoint test "$BASE" ! -e "/opt/tt-metal/$p" || { echo "base already has $p" >&2; exit 1; }
  docker cp -q "$c:/opt/tt-metal/$p" "$OUT/$(dirname $p)/"
done
docker cp -q "$c:/opt/tt-metal/models/common/tt_ccl.py" "$OUT/models/common/"
docker rm "$c" >/dev/null
sed -i 's/^    return ttnn.get_num_links(mesh_device, cluster_axis)$/    from models.common.modules.tt_ccl import get_num_links as base_num_links\n\n    return base_num_links(mesh_device, cluster_axis)/' \
  "$OUT/models/common/tt_ccl.py"
grep -q "ttnn.get_num_links" "$OUT/models/common/tt_ccl.py" && { echo "tt_ccl patch failed" >&2; exit 1; }
b=$(docker create "$BASE"); docker cp -q "$b:/opt/tt-metal/models/common/tensor_utils.py" "$OUT/models/common/"; docker rm "$b" >/dev/null
cat "$SRC/compat/tensor_utils_v082.py" >> "$OUT/models/common/tensor_utils.py"
for p in "$SRC"/patches/*.patch; do patch -p1 --forward --silent -d "$OUT" < "$p"; done
cp -r "$SRC/cohost_qwen3vl" "$OUT/"
for p in "$HERE"/patches/*.patch; do [ -e "$p" ] && patch -p1 --forward --silent -d "$OUT" < "$p"; done
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$OUT/models/autoports/qwen_qwen3_vl_reranker_8b/demo"
echo "staged $OUT"
