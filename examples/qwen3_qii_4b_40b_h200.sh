#!/usr/bin/env bash
# One launcher per node. The training job uses torch.distributed, torch and Triton.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-${SLURM_NODEID:-}}
if (( NNODES > 1 )); then
    : "${NODE_RANK:?provide NODE_RANK or SLURM_NODEID on every node}"
    : "${MASTER_ADDR:?provide MASTER_ADDR on every node}"
fi
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29571}
RECIPE=${RECIPE:-${recipe:-bf16}}
[[ "$RECIPE" != qii ]] || RECIPE=quartet_ii
QII_VARIANT=${QII_VARIANT:-}
extra=()
while (( $# )); do
    case "$1" in
        --qii-variant)
            [[ -n "${2:-}" && -z "$QII_VARIANT" ]] || { echo "Expected a single QII variant" >&2; exit 2; }
            QII_VARIANT=$2; shift 2 ;;
        --qii-variant=*)
            [[ -n "${1#*=}" && -z "$QII_VARIANT" ]] || exit 2
            QII_VARIANT=${1#*=}; shift ;;
        *) extra+=("$1"); shift ;;
    esac
done
set -- ${extra[@]+"${extra[@]}"}
if [[ -n "$QII_VARIANT" ]]; then
    [[ "$RECIPE" == quartet_ii && ( "$QII_VARIANT" == chon || "$QII_VARIANT" == metis ) ]] ||
        { echo "Set RECIPE=qii and QII_VARIANT=chon or metis" >&2; exit 2; }
    RECOMPUTE=${RECOMPUTE:-36}
fi
TUNE=${TUNE:-0}
SYNTHETIC=${SYNTHETIC:-0}
DRY_RUN=${DRY_RUN:-0}
RESUME=${RESUME:-0}
BENCHMARK=${BENCHMARK:-0}
DATA_ROOT=${DATA_ROOT:-/workspace/respair_qwen3_4b_refinedweb_40b_20261217}
OUT=${OUT:-$PWD/runs/qwen3-4b-$RECIPE${QII_VARIANT:+-$QII_VARIANT}}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export H200_ACCEL=${H200_ACCEL:-1}
export PYTHONUNBUFFERED=1
fail() { echo "$*" >&2; exit 2; }
(( NNODES > 0 && GPUS_PER_NODE > 0 && NODE_RANK >= 0 && NODE_RANK < NNODES )) || fail "Invalid node configuration"
world=$((NNODES * GPUS_PER_NODE))
(( 192 % world == 0 )) || fail "World size must divide 192"
if (( TUNE )); then
    (( BENCHMARK )) || BENCHMARK=20
    [[ $# == 0 ]] || fail "TUNE uses environment options only"
fi
(( BENCHMARK == 0 || RESUME == 0 )) || fail "Benchmarks start fresh"
data=(--data "$DATA_ROOT")
if (( SYNTHETIC )); then
    (( BENCHMARK > 0 )) || fail "Use real samples for long runs"
    data=(--synthetic)
elif (( ! DRY_RUN )); then
    [[ -f "$DATA_ROOT/data/ready.json" && -d "$DATA_ROOT/train_cache" && -d "$DATA_ROOT/val_cache" ]] ||
        fail "Need original data, train_cache and val_cache under DATA_ROOT"
fi

run_index=0
launch() {
    local recipe=$1 micro=$2 attention=$3 recompute=$4 out=$5
    shift 5
    [[ "$recipe" == bf16 || "$recipe" == quartet_ii ]] || fail "Unknown recipe $recipe"
    [[ "$attention" == sdpa || "$attention" == fa3 ]] || fail "Unknown attention $attention"
    (( micro > 0 && 192 % (world * micro) == 0 )) || fail "WORLD_SIZE * MICRO_BATCH must divide 192"
    local cmd=("$PYTHON" -m torch.distributed.run --nnodes="$NNODES" --node-rank="$NODE_RANK"
        --nproc-per-node="$GPUS_PER_NODE" --master-addr="$MASTER_ADDR" --master-port="$((MASTER_PORT+run_index))"
        -m h200.qwen --recipe "$recipe" --micro "$micro" --out "$out" --attention "$attention"
        --recompute "$recompute" "${data[@]}" --stop-after "${STOP_AFTER:-50863}"
        --save-every "${SAVE_INTERVAL:-500}" --keep-last "${KEEP_LAST:-2}"
        --benchmark "$BENCHMARK" --warmup "${WARMUP:-5}" "$@")
    if [[ "$recipe" == quartet_ii && -n "$QII_VARIANT" ]]; then
        cmd+=(--qii-variant "$QII_VARIANT")
    fi
    (( RESUME == 0 )) || cmd+=(--resume)
    run_index=$((run_index+1))
    echo "world=$world micro=$micro accumulation=$((192/(world*micro))) global=192"
    printf '%q ' "${cmd[@]}"; printf '\n'
    if (( ! DRY_RUN )); then "${cmd[@]}"; fi
}

if (( ! TUNE )); then
    launch "$RECIPE" "${MICRO_BATCH:-3}" "${ATTENTION:-sdpa}" "${RECOMPUTE:-0}" "$OUT" "$@"
    exit
fi
# All hosts execute the same ordered candidates. A failed trial stops the sweep.
if [[ -n "$QII_VARIANT" ]]; then
    TUNE_RECIPES=quartet_ii
    RECOMPUTES=${RECOMPUTES:-36}
fi
for recipe in ${TUNE_RECIPES:-bf16 quartet_ii}; do
    variants=fast
    [[ "$recipe" == bf16 || -n "$QII_VARIANT" ]] || variants="${EDEN_VARIANTS:-fast separate}"
    for attn in ${ATTENTIONS:-sdpa}; do
        for rc in ${RECOMPUTES:-0}; do
            for m in ${MICROS:-1 2 3}; do
                (( m > 0 && 192 % (m*world) == 0 )) || continue
                for variant in $variants; do
                    flags=()
                    case "$variant" in
                        fast) ;;
                        separate) flags+=(--separate-eden) ;;
                        standard) flags+=(--standard-qdq --separate-eden) ;;
                        *) fail "Unknown variant" ;;
                    esac
                    launch "$recipe" "$m" "$attn" "$rc" "$OUT/$recipe-$attn-m$m-r$rc-$variant" ${flags[@]+"${flags[@]}"}
                done
            done
        done
    done
done
(( run_index > 0 )) || fail "No compatible microbatch"
if (( NODE_RANK == 0 && ! DRY_RUN )); then
    "$PYTHON" -m h200.qwen_results "$OUT"
fi
