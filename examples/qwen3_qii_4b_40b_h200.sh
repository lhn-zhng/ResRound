#!/usr/bin/env bash
# Qwen3-4B-Base, 40B-token schedule for the ResRound H200 branch.
# RECIPE=bf16 uses the unchanged local BF16 linear path.
# RECIPE=quartet_ii uses the branch's software Quartet-II/MS-EDEN simulation,
# with BF16 GEMM on Hopper. It does not claim native NVFP4 hardware execution.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MEGATRON_SRC=${MEGATRON_SRC:-$ROOT}
DATA_DIR=${DATA_DIR:-/workspace/respair_qwen3_4b_refinedweb_40b_20261217/data}
DATA_PREFIX=${DATA_PREFIX:-$DATA_DIR/refinedweb}
DATA_CACHE=${DATA_CACHE:-/workspace/respair_qwen3_4b_refinedweb_40b_20261217/h200_megatron_cache}
OUT=${OUT:-/workspace/respair_qwen3_4b_refinedweb_40b_20261217/h200_runs/${RECIPE:-bf16}}
RECIPE=${RECIPE:-bf16}
if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /opt/conda/envs/transformer_engine/bin/python ]]; then
  PYTHON=/opt/conda/envs/transformer_engine/bin/python
else
  PYTHON=python
fi
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29571}
MICRO_BATCH=${MICRO_BATCH:-6}
GLOBAL_BATCH=${GLOBAL_BATCH:-192}
TRAIN_ITERS=${TRAIN_ITERS:-50863}
EVAL_INTERVAL=${EVAL_INTERVAL:-1000}
EVAL_ITERS=${EVAL_ITERS:-20}
SAVE_INTERVAL=${SAVE_INTERVAL:-500}
SEED=${SEED:-42}
WORLD_SIZE=$((NNODES * GPUS_PER_NODE))

if (( GLOBAL_BATCH % (WORLD_SIZE * MICRO_BATCH) != 0 )); then
  echo "GLOBAL_BATCH must be divisible by NNODES*GPUS_PER_NODE*MICRO_BATCH" >&2
  exit 2
fi

case "$RECIPE" in
  bf16|quartet_ii) ;;
  *) echo "RECIPE must be bf16 or quartet_ii" >&2; exit 2 ;;
esac
[[ -f "$DATA_PREFIX.bin" && -f "$DATA_PREFIX.idx" ]] || {
  echo "Missing indexed data at $DATA_PREFIX.{bin,idx}" >&2; exit 2;
}
[[ -f "$MEGATRON_SRC/pretrain_gpt.py" ]] || {
  echo "MEGATRON_SRC must contain pretrain_gpt.py: $MEGATRON_SRC" >&2; exit 2;
}

export PYTHONPATH="$ROOT:$MEGATRON_SRC${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export H200_ACCEL=${H200_ACCEL:-1}
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
mkdir -p "$OUT" "$DATA_CACHE"

args=(
  --source "$MEGATRON_SRC" --recipe "$RECIPE" --
  --num-layers 36
  --hidden-size 2560
  --ffn-hidden-size 9728
  --num-attention-heads 32
  --kv-channels 128
  --num-query-groups 8
  --seq-length 4096
  --max-position-embeddings 32768
  --position-embedding-type rope
  --rotary-base 1000000
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --init-method-std 0.02
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --make-vocab-size-divisible-by 1
  --transformer-impl local
  --bf16
  --no-gradient-accumulation-fusion
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --micro-batch-size "$MICRO_BATCH"
  --global-batch-size "$GLOBAL_BATCH"
  --seed "$SEED"
  --train-iters "$TRAIN_ITERS"
  --lr 3e-4
  --min-lr 1.5e-5
  --lr-decay-style cosine
  --optimizer adam
  --adam-beta1 0.9
  --adam-beta2 0.95
  --adam-eps 1e-8
  --weight-decay 0.1
  --clip-grad 1.0
  --tokenizer-type NullTokenizer
  --vocab-size 151643
  --padded-vocab-size 151936
  --data-cache-path "$DATA_CACHE"
  --num-workers 1
  --log-interval 1
  --eval-interval "$EVAL_INTERVAL"
  --eval-iters "$EVAL_ITERS"
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --distributed-timeout-minutes 30
  --swiglu
  --disable-bias-linear
  --group-query-attention
  --no-create-attention-mask-in-dataloader
  --no-masked-softmax-fusion
  --no-bias-gelu-fusion
  --no-bias-dropout-fusion
  --no-rope-fusion
  --use-distributed-optimizer
  --data-path "$DATA_PREFIX"
  --split 99,1,0
  --qk-layernorm
  --lr-decay-iters "$TRAIN_ITERS"
  --lr-warmup-iters 1000
  --save "$OUT/checkpoints"
  --save-interval "$SAVE_INTERVAL"
  --save-retain-interval 10000
  --exit-signal-handler
  --ckpt-format torch_dist
  --dist-ckpt-optim-fully-reshardable
  --ckpt-fully-parallel-load
  --auto-detect-ckpt-format
)

if [[ "${RESUME:-0}" == 1 ]]; then
  [[ -d "$OUT/checkpoints" ]] || { echo "No checkpoint directory under $OUT" >&2; exit 2; }
  args+=(--load "$OUT/checkpoints")
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "$PYTHON" -m torch.distributed.run
  if [[ "$NNODES" == 1 ]]; then
    printf '%q ' --standalone --nproc-per-node "$GPUS_PER_NODE"
  else
    printf '%q ' --nnodes "$NNODES" --nproc-per-node "$GPUS_PER_NODE" --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT"
  fi
  printf '%q ' -m h200.megatron_entry "${args[@]}"
  printf '\n'
  exit 0
fi

if [[ "$NNODES" == 1 ]]; then
  exec "$PYTHON" -m torch.distributed.run --standalone \
    --nproc-per-node "$GPUS_PER_NODE" -m h200.megatron_entry "${args[@]}"
fi
exec "$PYTHON" -m torch.distributed.run \
  --nnodes "$NNODES" --nproc-per-node "$GPUS_PER_NODE" \
  --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  -m h200.megatron_entry "${args[@]}"
