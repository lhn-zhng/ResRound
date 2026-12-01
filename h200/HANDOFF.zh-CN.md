# ResRound 在 H200 离线集群上的交接

## 给接手机器上的同事或 AI

目标是用同一数据顺序、同一初始化、同一 token 预算比较 BF16、NVFP4 和有无共享权重残差的训练曲线。最多可使用 4 节点 × 8 张 H200。本目录提供单卡至多节点训练、验证、检查点恢复和对比方法的完整入口。原服务器上 345M 长训和 7B 测速的实际源码、配置依据及 SHA 记录在 [native_reference](native_reference/README.md)，数据准备见 [数据说明](DATA.zh-CN.md)。

H200 运行前向和两个反向的数值仿真，以 BF16 GEMM 计算解码后的操作数。原始 Blackwell 运行采用原生 NVFP4 Tensor Core。H200 的 tokens/s 用于此集群上的预算；论文中的原生 NVFP4 效率需在 Blackwell 上测。执行栈采用 PyTorch SDPA、数据并行和分片 AdamW。量化随机流、归约、数据采样及计算内核相对旧 Megatron/TE 运行有差异，旧曲线可作参照，同期对照请在相同新后端重新跑。

## 1. 在计算节点确认环境

记录 `uname -m`、`ldd --version`、`nvidia-smi -L`、`nvidia-smi`、`nvidia-smi topo -m`、共享路径的 `df -h` 以及调度器提供的一条多机作业样例。随包环境面向 Linux x86_64、glibc ≥ 2.28、PyTorch 2.8.0/cu128。由现场集群提供兼容 CUDA 12.8 的驱动。原服务器使用相同主次版本的 Torch/CUDA。若公司镜像已带兼容的 PyTorch，可以先跑小样本。容器内要能看到作业分配到的 GPU 和公司提供的跨机通信设备。集群若是 ARM，应依目标架构重建 wheelhouse。

旧环境已经安装的集群可以沿用同一份 Linux Python 和 wheelhouse，更新代码压缩包、交接文档、提交号及校验清单；没有系统编译器的节点另取编译器包。在新目录解包代码后，让所有计算节点使用同一提交。

把交付文件放到所有节点可读的共享目录。在交付目录校验 SHA、解包并安装。以下变量均为示例，由现场 AI 替换路径。大量文件解包建议预留至少 20 GiB，另为数据和 checkpoint 留空间。

```bash
if test -f resround-h200-compiler.tar.xz; then
  sha256sum -c SHA256SUMS
else
  sed '/  resround-h200-compiler.tar.xz$/d' SHA256SUMS | sha256sum -c -
fi
tar -xf resround-h200-code.tar.gz
tar -xf resround-h200-runtime.tar
tar -xzf runtime/linux-python311.tar.gz -C runtime
cd ResRound
export PYTHON="$(cd ../runtime/python/bin && pwd)/python3.11"
bash h200/env/install.sh ../runtime/wheelhouse ../runtime/venv
. ../runtime/venv/bin/activate
export PYTHON="$(cd ../runtime/venv/bin && pwd)/python"
# 若计算镜像缺少 gcc/clang，先按下方环境说明设置随包 Zig。
export H200_ACCEL=1
"$PYTHON" -m h200.preflight
```

如果只想先在一张卡上复测性能，可运行 `H200_ACCEL=1 python -m h200.diagnostics.time_microbatch --model 7b --recipe shared_residual --micro-batch 4`，得到完整单微批前反向的预热和稳定耗时。

随包 PyTorch 2.8 在 `H200_ACCEL=1` 下自动启用融合 AdamW。多卡 `overlap` 和 `inplace` 模式按更新分片广播权重，原有 checkpoint 可以继续恢复。源机上的配对结果包含八种完整 7B 配方的双卡整步时间。公司 32 卡步时以现场测量为准。[移植验收记录](VALIDATION.zh-CN.md#第八轮优化训练整步)

正式作业在每个节点设置 `H200_ACCEL=1`。检查预检 JSON 中的 `quantization_kernels` 为 `triton`。首次运行会为当前 GPU 和张量形状生成本地内核，测速时单独记录首次编译开销。初次编译需要宿主 C 编译器；没有 GCC/Clang 的镜像可解包随附的 `resround-h200-compiler.tar.xz`，按[离线编译器配置](env/README.md)设置 `CC` 后重跑预检。默认 `auto` 在检测到不兼容设备或不可用工具链时会提示并使用参考后端。`H200_ACCEL=0` 可强制使用 PyTorch 参考实现进行数值对照。逐位核查时，两边都加 `--deterministic`，用同一随机种子、微批和同步方式，并在恢复时保留该选项。常规 CUDA 注意力反向的归约顺序会影响舍入，即使重跑原实现也会造成梯度差异。

节点只有容器时，将交付盘挂载到容器，在该容器内执行同一流程。单独从 GitHub 克隆分支的机器可按 [环境说明](env/README.md) 在联网外侧准备相同 wheel。训练的正常入口使用本地文件，不需要 Hub 登录、git 拉取或在线指标服务。

如果公司已有相容的 Megatron、Apex、TE 训练环境，而且要复用旧索引和原调度，可从交付目录运行 `tar -xzf resround-server-megatron.tar.gz`，令 `MEGATRON_SRC` 指向解出的 `server-megatron`。这个独立归档还含原实验选定的运行文件、参数及校验清单。桥接前提和使用方法见 [Megatron 入口](MEGATRON.zh-CN.md)。上面的离线环境直接支持 `h200.train`。

## 2. 先验收一条完整链路

跳板机交付目录带有 `resround-smoke-data.tar.gz` 和 `SMOKE-DATA.zh-CN.md`。数据包内有从原索引导出的 345M、1.24B、7B 训练和验证样本。现场可以直接用它核对真实 token 的读入、一次更新和 BF16 验证。长训所需的完整语料另按数据说明准备。

先用 `"$PYTHON" -m h200.tests.test_core --device cuda` 对照随包 Blackwell 样本，记录舍入结果、前向和两种梯度的误差；参考范围见[验收记录](VALIDATION.zh-CN.md)。然后在一张卡上运行小模型，命令分别保存一步并恢复到第二步。合成数据只用于检查执行和通信，实验结果依赖真实 token 数据。每个新实验使用独立输出目录。

```bash
export OUT=/shared/resround/smoke-v1
GPUS_PER_NODE=1 bash h200/launch.sh --model smoke --recipe shared_residual \
  --synthetic --steps 2 --stop-after 1 --eval-batches 1 --out "$OUT/pair"
GPUS_PER_NODE=1 bash h200/launch.sh --model smoke --recipe shared_residual \
  --synthetic --steps 2 --resume --eval-batches 1 --out "$OUT/pair"
OUT="$OUT/all" GPUS_PER_NODE=1 bash h200/smoke_all.sh
```

观察 `metrics.jsonl` 中的 `train`、`validation` 和恢复时的 `start`。验证采用 BF16 前向和固定样本窗口。种子、方法、训练步数、微批、全局批和 world size 写入 checkpoint。一个完整保存点含模型、各 rank 的 optimizer/RNG 和样本位置（由已完成步数乘以全局批得到）。恢复应看到连续步数。每个输出目录由一个作业写入，停止的短跑可用 `--resume` 接着跑。指定总步数后用 `--stop-after` 截取短跑，学习率仍依原训练计划推进。

## 3. 4 × 8 张卡的启动方式

每个节点只启动 **一个** launcher，由它启动 8 个本地进程。四个节点使用相同代码、Python、MASTER_ADDR、MASTER_PORT 和共享输出目录，NODE_RANK 分别为 0、1、2、3。若用 Slurm，可让一个四节点 allocation 中的 `srun --ntasks-per-node=1` 启动下面的脚本；启动器自动识别 `SLURM_NODEID`。其他平台由作业模板注入 NODE_RANK。先对单节点、再对跨节点做 NCCL 验证。

```bash
# 所有节点上取相同的地址、端口、路径。MASTER_ADDR 使用 rank 0 的内网地址。
export NNODES=4 GPUS_PER_NODE=8 MASTER_ADDR=rank0-hostname MASTER_PORT=29520
export DATA=/shared/data/resround-7b
export RUNS=/shared/resround/7b
# 每节点各执行一次。节点 0..3 由调度器注入 NODE_RANK 或 SLURM_NODEID。
"$PYTHON" -m torch.distributed.run --nnodes=4 --nproc-per-node=8 \
  --node-rank="${NODE_RANK:-$SLURM_NODEID}" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" -m h200.preflight
bash h200/launch.sh --model 7b --recipe shared_residual --data "$DATA" \
  --global-batch 512 --micro-batch 4 --grad-sync inplace --steps 4000 --stop-after 5 --out "$RUNS/pair"
```

32 卡、全局 batch 512 时，建议先测每卡微批 4，每步累积 4 次；峰值显存紧张时可用 2 或 1，并使所有比较组保持一致。示例的 `--grad-sync inplace` 在累积后逐参数归约，节省一份 DDP 梯度桶。集群显存充足时，可另开短作业与默认 `--grad-sync ddp` 比较跨节点通信耗时。恢复训练时沿用原同步方式和微批。7B 的序列长度为 2048，每步共 1,048,576 tokens。示例 4000 步和初始 5 步短测沿用旧计划的量级，正式 token 总数由公司实测预算决定。每个 rank 保留完整权重与梯度，多卡时按 rank 分片保存 AdamW 状态，默认按层重计算。先记录峰值显存、稳定的整步 tokens/s、节点通信与一次 checkpoint 写盘耗时。7B 每个完整保存点仅 FP32 参数和两份 Adam 状态就约 75 GiB，按保存次数预留空间。比如每 200 步保存、共 4000 步，单方法约需 1.5 TiB 以上；TetraJet 追踪窗口还会增加状态量。用 `--save-every` 配合配额设置。同一保存点恢复使用相同 world size。H200 实机验收完成后方可引用该机的数字。

### 用公司 H200 确定每步耗时

32 卡、全局批 512 时，每卡每步处理 16 条序列。先固定这 16 条，用同一模型配方对照微批 4、8、16，对应累积 4、2、1 次。在源机上，7B 共享残差以微批 16、全层重算和重叠归约稳定完成了三次更新与验证。正式对比使用相同的微批大小、数据和学习率。切换微批会改变随机舍入分组，应为不同配置使用独立输出目录。

```bash
for micro in 4 8 16; do
  H200_ACCEL=1 "$PYTHON" -m h200.diagnostics.time_microbatch \
    --model 7b --recipe shared_residual --micro-batch "$micro" --accumulation "$((16 / micro))"
done
H200_ACCEL=1 "$PYTHON" -m h200.diagnostics.time_microbatch \
  --model 7b --recipe tetrajet_v2 --micro-batch 16 --tetra-phase mixed
```

TetraJet 的 `mixed` 测试使用固定种子的通道排列复现冻结通道后的算子形状，正式训练根据各层实测统计选择通道。微批测试包含训练前向、重算和反向。记录 optimizer 状态创建后各 rank 的实际峰值显存，并跑一次 BF16 验证。新版本在验证前释放训练梯度，验证前向也关闭 BF16 权重副本缓存。

默认重算每层的注意力与 MLP。显存充足时可先在选定的微批上试 `--recompute-layers 32 --recompute-attention-layers 24`，即前 24 层重算整个块，后 8 层只重算 MLP。训练和时间诊断都接受这两个参数。`--recompute-attention-layers` 的范围为 0 到启用重算的层数。尾部未重算的层保留完整激活。

按 `metrics.jsonl` 的 `train.tokens_per_second` 换算每步秒数。7B、全局批 512 时为 `1048576 / tokens_per_second`。排期可取预热后 20 步的整步中位数和 P90，另计验证、写盘及 TetraJet 校准和重置窗口的开销。4000 步训练的 GPU 小时为 `4000 × 整步秒数 × 32 / 3600`。[源机实测](VALIDATION.zh-CN.md)

比较通信时，沿用相同的 32 卡、数据、全局批和重算层数，分别跑 `--grad-sync inplace` 与 `--grad-sync overlap`。后者在最后一个微批反向时按固定参数顺序启动 NCCL 归约，等所有梯度归约完成后再裁剪和更新。恢复训练时沿用同一同步方式。

`--weight-cache-mib` 控制每卡在一个优化器步内可复用的确定性权重，默认 0。可以先试 `4096`，再按实测吞吐和每个 rank 的峰值显存尝试 `16384`。对照测量示例覆盖 4 个微批及其中的重算。

```bash
for mib in 0 4096 16384; do
  H200_ACCEL=1 "$PYTHON" -m h200.diagnostics.time_microbatch \
    --model 7b --recipe shared_residual --micro-batch 4 --accumulation 4 --weight-cache-mib "$mib"
done
```

### 用显存换 FC1 重算时间

`--replay-output-cache-mib` 控制每卡当前微批可保留的 FC1 输出，默认 0。保留从最后一个参与重算的块开始，反向时依次释放。7B、微批 16、序列长 2048 时，每层 FC1 输出约 1.34 GiB，24 GiB 的预算可保留 17 层。这个预算按输出大小计算，整步峰值还包含参数、AdamW、梯度及其他激活。BF16 也支持保留输出，梯度仍沿用 PyTorch 原生线性层。

```bash
for mib in 0 8192 16384 24576; do
  H200_ACCEL=1 "$PYTHON" -m h200.diagnostics.time_microbatch \
    --model 7b --recipe shared_residual --micro-batch 16 --replay-output-cache-mib "$mib"
done
```

可同时保留注意力的 QKV 投影输出。7B、微批 16、序列长 2048 时，每层 QKV 输出为 0.75 GiB，`--replay-qkv-cache-mib 8192` 可覆盖 10 层。只在参与注意力重算的层中保留，反向重放时按层释放。

```bash
H200_ACCEL=1 "$PYTHON" -m h200.diagnostics.time_microbatch \
  --model 7b --recipe shared_residual --micro-batch 16 \
  --replay-output-cache-mib 24576 --replay-qkv-cache-mib 8192
```

现场先固定微批和重算层数，再改变缓存预算。用训练入口复核峰值，覆盖至少三次优化器更新和一次验证。24 GiB 档通过现场验证后，可试 `44032`（43 GiB），在全层重算和上述微批下能保留全部 32 层 FC1 输出。FC1 输出、QKV 输出与 `--weight-cache-mib` 是独立预算，同时打开会叠加显存占用。保留的是同一次前向已计算的 BF16 张量，可用 `--deterministic` 对照 loss 和梯度。

## 4. 配方和正式对比

| 标识 | 用途 |
|---|---|
| `bf16`，`nvfp4`，`sar` | 同期 BF16、基础 NVFP4 数值仿真、旧稿 SAR |
| `quartet_ii`，`tetrajet_v2` | AAAI 主表的外部训练对手 |
| `strong_no_residual`，`shared_residual`，`dense_residual` | 同一后期 SAR、Quartet-II、逐行 16 和联合尺度配方下，只改变权重残差 |
| `sar_qii_{2d,row16,wscale,joint}_corrected` | 报告早期收敛消融：原分组、逐行 16、权重搜尺度、联合搜尺度，采用带 SAR 掩码修正的反向 |
| `sar_qii_{2d,row16,wscale,joint}_full` | 后期消融采用完整输入计算 WGRAD；joint 对应后期无残差组 |

优先在 7B 跑 `bf16`、`strong_no_residual` 和 `shared_residual`，同期覆盖 `quartet_ii`、`tetrajet_v2` 两个外部基线。保持数据、学习率、并行设置和验证位置相同。每条配置可由一个完整独占作业运行。公开基座继续预训练可加 `--init-hf /shared/models/llama2-7b`（本地 HF safetensors，含 config 和全部分片），标明继续预训练。原 7B 协议从零初始化，只需 tokenizer 和训练数据。345M 使用单独 GPT-2 词表及 OpenWebText 数据路径。1.24B 选 `--model 1p24b`，原实验为 22 层、2048 隐藏维、RefinedWeb、JetMoE tokenizer、全局 batch 256 和 47,684 步。不同模型的 token IDs 不能混用。

TetraJet-v2 包含校准窗口和较晚启动的 OsciReset。短 smoke 验证代码通路；要据此复现正式配方，须检查训练时长是否覆盖其阶段并记录设置。`H200_TETRA_RESET_START` 控制重置策略的开始步，345M 默认 11000、1.24B 默认 30400，0 关闭；7B 如改动要在所有报告中注明。用 `python -m h200.train --help` 查看训练参数。

OCC、HCP、CHON 和 BF16-FC2 在旧 rebuttal 中比较的是冻结块的重建误差。对应代码独立运行：

```bash
"$PYTHON" -m h200.diagnostics.frozen --synthetic
"$PYTHON" -m h200.diagnostics.frozen --sample /shared/probes/real_block.pt
```

真实块文件包含 `x` 与独立校准输入 `calibration`（形状 B × S × H），以及 `weights`（BF16 张量字典，键为 qkv、proj、fc1、fc2、norm1、norm2）。沿用源端 Llama 7B 每头 128 维、按头分组 QKV、SwiGLU 布局。HCP 按校准样本或当前输入选择通道，CHON-style 采用原对照的 HCP 校准通道及 BF16 V 投影。

## 5. 结果回传

保留 git commit、整包和数据 manifest 的摘要、每个方法的完整命令、种子、节点数、Torch/CUDA 版本、实际 token 数和 metrics。若小模型上 native 对照偏差与待测方法的收益处于同一量级，应先定位量化/舍入/反向差异，再投入 32 卡长训。遇到集群插件或网络接口问题，请现场 AI 连同 `h200.preflight` 的各 rank 输出及调度器日志一起检查。
