#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OUT:?set OUT to a fresh shared output directory}"
# Each invocation performs forward, backward, optimizer update, validation and a checkpoint.
for recipe in bf16 nvfp4 sar awr sar_awr quartet_ii tetrajet_v2 strong_no_residual dense_residual shared_residual; do
  bash h200/launch.sh --model smoke --recipe "$recipe" --synthetic --steps 2 --stop-after 1 \
    --out "$OUT/$recipe" --eval-batches 1 "$@"
  bash h200/launch.sh --model smoke --recipe "$recipe" --synthetic --steps 2 --resume \
    --out "$OUT/$recipe" --eval-batches 1 "$@"
done
