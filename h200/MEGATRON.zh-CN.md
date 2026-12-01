# 用原 Megatron 读取训练数据与接管训练循环

需要保留原训练服务器上的 Megatron `.bin/.idx` 数据读取、样本/打乱索引、tokenizer、学习率调度和优化器时，用 `h200.megatron_entry` 启动服务器版 `pretrain_gpt.py`。准备好离线交付中的 Megatron 源码快照与兼容的 **Linux Megatron 运行环境**，将原 tokenizer、数据前缀和原始索引缓存映射到挂载目录。独立的 `h200.train` 用不同的数据格式与训练循环。两种入口各自管理检查点。

## 训练配置

本入口支持稠密 GPT、TP=1、PP=1、CP=1，节点间使用数据并行，禁用序列并行与梯度累积融合。每个 DP rank 应能容纳完整模型副本。可以使用原 Megatron 支持的 distributed optimizer 做优化器状态分片。仅训练时接管 QKV、注意力输出投影、FC1、FC2 的线性乘法；构建阶段核对每个角色的层数。其他层、参数名称、Megatron 的 bias 和 DDP 梯度处理、checkpoint 写入及验证流程沿用原入口。eval 使用原始 BF16 linear。

将原先的 `torchrun ... pretrain_gpt.py` 替换成下列命令开头，传入完整的原模型/数据参数，并确保只有一种量化后端。旧命令中激活 TE-FP4、FP8、quartet kernel、SAR 原生实现和 TE transformer spec 的选项需从该次启动参数中移除。在 32 个 DP rank 上，固定原始 global batch，并让其可被 `32 × micro batch` 整除，保证每步总 tokens、优化器步数和 LR 时间轴匹配。原来 TP 或 PP 大于 1 的 checkpoint 要先确认 Megatron checkpoint 格式和并行布局支持重分片。

```bash
export MEGATRON_SRC=/mnt/project/server-megatron
export PACKAGE_ROOT=/mnt/project/ResRound
export PYTHONPATH="$PACKAGE_ROOT:$MEGATRON_SRC:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
# 每个节点各执行一次。NODE_RANK、MASTER_ADDR、MASTER_PORT 来自调度系统。
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m h200.megatron_entry --source "$MEGATRON_SRC" --recipe shared_residual -- \
  --transformer-impl local --bf16 --no-gradient-accumulation-fusion \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  "${ORIGINAL_GPT_ARGS[@]}"
```

`ORIGINAL_GPT_ARGS` 是公司侧按原协议设置的 Bash 数组。它应包含模型结构、`--data-path` 的数据前缀（去掉 `.bin` 和 `.idx` 后缀）、`--data-cache-path`、tokenizer 路径及类型、`--split`、seed、序列长度、global/micro batch、训练/验证步数、学习率、优化器设置及本实验自己的 `--save` 目录。保留生成目标样本序列的原始参数和数据文件，验证 index/cache 身份。7B 原实验的数据切分为 `949,50,1`、序列长度 2048；模拟或改换开源数据版本时记录新的数据与索引指纹。若做历史同样本比较，应确认相同 consumed samples 位置上的各 rank 样本，而不能仅凭 seed 判定等同。

可选 recipe 包括 `bf16`、`nvfp4`、`sar`、`quartet_ii`、`strong_no_residual`、`shared_residual`、`dense_residual` 和分组/尺度/反向消融，完整列表见 `python -m h200.megatron_entry --help`。AWR 和 TetraJet-v2 的状态化对照在独立训练器 `h200.train` 中实现。比较时将要比较的条件统一在同一入口和相同数据序列下执行。切换 recipe 请用独立输出目录；恢复同一实验时按原训练参数添加 `--load`、原始保存路径与 Megatron 支持的 checkpoint 格式。

## 单卡验收

下列命令用离线 mock tokenizer 和数据创建一层小模型，验证依赖、投影覆盖、反向和保存。设置 `MEGATRON_SRC`、`PACKAGE_ROOT` 和 `PYTHONPATH` 后执行。

```bash
torchrun --standalone --nproc-per-node=1 -m h200.megatron_entry \
  --source "$MEGATRON_SRC" --recipe shared_residual -- \
  --num-layers 1 --hidden-size 128 --num-attention-heads 4 --ffn-hidden-size 256 \
  --seq-length 128 --max-position-embeddings 128 \
  --transformer-impl local --bf16 --no-gradient-accumulation-fusion \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --micro-batch-size 1 --global-batch-size 1 --train-iters 1 --lr .0003 --lr-decay-iters 1 \
  --tokenizer-type NullTokenizer --vocab-size 512 --mock-data --data-cache-path ./bridge-cache \
  --num-workers 0 --log-interval 1 --eval-interval 1 --eval-iters 1 \
  --no-masked-softmax-fusion --no-bias-gelu-fusion --no-bias-dropout-fusion --no-rope-fusion \
  --save ./bridge-smoke-checkpoint --save-interval 1 --ckpt-format torch
```

已在原训练服务器的 RTX PRO 6000 Blackwell 上，用同一 PyTorch 数值仿真代码和上述单层输入跑过一次。启动日志报告四个角色各一层、训练 loss 6.483113、梯度范数 2.060、当步验证 loss 6.503205、零次 NaN 或跳过更新，并写出第 1 步 Megatron checkpoint。测试使用 torch 2.8.0、Transformer Engine 2.12.0.dev0+af5cb431、NumPy 1.26.4 与可导入的 Apex。Megatron 扩展和 tokenizer 依赖应按公司 Linux/Python/torch ABI 制备；旧服务器的二进制扩展只在 ABI 与设备目标匹配时可用。跨节点通信、真实 `.bin/.idx` 样本和目标 H200 的层级误差需现场验收。

核对本次服务器源码的 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `pretrain_gpt.py` | `0ba7a6e296029209c883a849993fd407daf092c75ef7037747112433e16ac754` |
| `gpt_builders.py` | `7fe61a168f8c07fda9ee37006de390f9b7f5ef3808e2d514096b278854d08c1b` |
| `megatron/core/tensor_parallel/layers.py` | `7f809e9a7b5f34dabf9088c5b612c19c02158f3a2460150193d919831fe4bf9d` |

## MS-EDEN 舍入与断点恢复

桥接在第一次训练前向读取 Megatron 已恢复的 `consumed_train_samples`，为各 rank 重建私有舍入计数器。自起点以来，每消耗一组 `DP × microbatch` 样本，每个 rank 完成四类投影、各层一次反向。保持相同 DP、microbatch、层数和 recipe 才能恢复此序列。该换算假设每个已消耗 microbatch 完成一轮反向；若发现 Megatron 检错重放或跳过更新，需核对实际反向次数。首次从别的方法的中途 checkpoint 新开强配方时，若希望实验从新的舍入序列开始，设置 `H200_MEGATRON_COUNTER_ORIGIN_SAMPLES` 为旧 checkpoint 已消耗的样本数，并在以后每次恢复时保持这个值。默认起点为 0。原生检查点的旧 CUDA 内核随机数流与本后端的等价性需逐项验收。
