#!/usr/bin/env bash
# Run once per node. Rank zero's address and port must be reachable on all nodes.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PYTHON:-python}
nodes=${NNODES:-1}
per_node=${GPUS_PER_NODE:-1}
rank=${NODE_RANK:-${SLURM_NODEID:-0}}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ "$nodes" == 1 ]]; then
  exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node "$per_node" -m h200.train "$@"
fi
: "${MASTER_ADDR:?set MASTER_ADDR to the address of node rank zero}"
: "${MASTER_PORT:?set the same unused rendezvous port on every node}"
exec "$python_bin" -m torch.distributed.run --nnodes "$nodes" --nproc-per-node "$per_node" --node-rank "$rank" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" -m h200.train "$@"
