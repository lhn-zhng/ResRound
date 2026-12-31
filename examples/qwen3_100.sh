#!/usr/bin/env bash
# Run this command once on each node with shared DATA_ROOT and OUT.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OUT:?Set a new shared output directory for this recipe}"
: "${DATA_ROOT:?Set the indexed Qwen3-4B 40B data directory}"
mode=run
if (( $# )) && [[ "$1" != -* ]]; then mode=$1; shift; fi
if (( $# )); then
    [[ "$1" == --qii-variant && $# == 2 && -n "${2:-}" && -z "${QII_VARIANT:-}" ]] ||
        { echo "Use [quick|run|replay] [--qii-variant chon|metis]" >&2; exit 2; }
    export QII_VARIANT="$2"
fi
export RECIPE=${RECIPE:-${recipe:-bf16}}
[[ "$RECIPE" != qii ]] || export RECIPE=quartet_ii
if [[ -n "${QII_VARIANT:-}" ]]; then
    export RECOMPUTE=${RECOMPUTE:-36}
fi
[[ "$RECIPE" == bf16 || "$RECIPE" == quartet_ii ]] || exit 2
if (( ${NNODES:-1} > 1 )) && [[ -z "${NODE_RANK:-${SLURM_NODEID:-}}" ]]; then
    echo "Missing NODE_RANK" >&2; exit 2
fi
export NODE_RANK=${NODE_RANK:-${SLURM_NODEID:-0}}
export NNODES=${NNODES:-1} GPUS_PER_NODE=${GPUS_PER_NODE:-8}
if (( NNODES > 1 )) && [[ -z "${MASTER_ADDR:-}" ]]; then
    echo "Set MASTER_ADDR, MASTER_PORT and a unique NODE_RANK on every node" >&2; exit 2
fi
export MICRO_BATCH=3 RECOMPUTE=${RECOMPUTE:-20} ATTENTION=sdpa
export SAVE_INTERVAL=50 KEEP_LAST=2 STOP_AFTER=100 BENCHMARK=0 TUNE=0 SYNTHETIC=0
export H200_ACCEL=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
case "$mode" in
  run) export RESUME=0 ;;
  quick) export RESUME=0 STOP_AFTER=50 ;;
  replay)
    export RESUME=1 STOP_AFTER=52
    base="$OUT"
    export OUT="${OUT%/}-replay"
    if (( ${DRY_RUN:-0} == 0 )); then
        test -f "$base/step-000050/state.json"
        mkdir -p "$OUT"
        if (( NODE_RANK == 0 )); then
            ln -s "$(cd "$base/step-000050" && pwd)" "$OUT/step-000050"
        fi
        for i in {1..120}; do
            [[ -f "$OUT/step-000050/state.json" ]] && break
            sleep 1
        done
        test -f "$OUT/step-000050/state.json"
    fi ;;
  *) echo "Expected run, quick or replay" >&2; exit 2 ;;
esac
bash examples/qwen3_qii_4b_40b_h200.sh --reference-100 --init-file "${INIT_FILE:-$DATA_ROOT/qwen3-4b-step0.pt}"
if (( NODE_RANK == 0 && ${DRY_RUN:-0} == 0 )); then
    if [[ "$mode" == replay ]]; then
        "${PYTHON:-python}" -m h200.qwen_compare "$base" --replay "$OUT"
    else
        "${PYTHON:-python}" -m h200.qwen_compare "$OUT" --steps "$STOP_AFTER"
    fi
fi
