#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GPUS_PER_NODE=${NPUS_PER_NODE:-1}
exec bash h200/launch.sh --weight-cache-mib "${ASCEND_WEIGHT_CACHE_MIB:-512}" "$@" --device npu
