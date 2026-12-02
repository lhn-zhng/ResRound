#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OUT:?set OUT to a fresh shared directory}"
for recipe in bf16 nvfp4 sar quartet_ii tetrajet_v2 strong_no_residual dense_residual shared_residual; do
  args=(--model smoke --recipe "$recipe" --synthetic --steps 2 --eval-every 1 --eval-batches 1 --out "$OUT/$recipe")
  bash ascend910b/launch.sh "${args[@]}" --stop-after 1 "$@"
  bash ascend910b/launch.sh "${args[@]}" --resume "$@"
done
