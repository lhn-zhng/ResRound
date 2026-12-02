# ResRound 昇腾 910B 离线训练交接

本分支以可运行的 H200 交付提交 `74518a4` 为起点。训练入口共用模型、数据窗口、学习率日程和八种方法的前反向定义。在 910B 上，权重、激活和梯度按各自配方量化，再解码为 BF16 做矩阵乘。基础 NVFP4、SAR、Quartet-II、TetraJet-v2、强无残差、全宽残差、两权重共享残差和 BF16 均有入口。报告 910B 的结果时请注明 BF16 GEMM 数值模拟。

## 带进内网的文件

直接传输成品时，按宿主机 `uname -m` 从交付目录选 arm64 或 amd64 子目录，整目录上传并进入该目录执行命令。aarch64 带 `910b-arm64.oci.tar`，x86_64 带 `910b-amd64.oci.tar`。另带 `resround-910b-code.tar.gz`、`resround-smoke-data.tar.gz`、所选架构的 `SHA256SUMS-ARCH` 及 `wheels/` 下对应架构的 safetensors wheel。正式数据使用交接好的小端 uint32 的 train.bin 和 val.bin；完整语料、授权模型权重需另行上传。正式训练支持从零初始化，或为 7B 指定匹配的 Llama-2 本地权重目录。[数据来源与转换](../h200/DATA.zh-CN.md)

交付镜像来自官方 Triton-Ascend 镜像仓库，固定 910B、Ubuntu 24.04、Python 3.11、PyTorch 2.7.1、torch_npu 2.7.1.post8、CANN 9.1.0。宿主机使用现场已部署且与镜像兼容的 Ascend 驱动、固件及容器设备配置。每个 CPU 架构的上游 manifest digest 固定在 images.sh 中。[官方镜像版本表](https://github.com/triton-lang/triton-ascend/blob/main/docker/OVERVIEW.md) · [torch_npu 与 CANN 配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)

在交付目录下执行以下命令。最后一条在每台宿主机导入镜像并标记为 `resround-910b:offline`。集群由调度平台管理镜像时，使用平台的本地导入功能。

```bash
case "$(uname -m)" in aarch64|arm64) arch=arm64 ;; x86_64) arch=amd64 ;; esac
sha256sum -c "SHA256SUMS-$arch"
tar -xzf resround-910b-code.tar.gz
tar -xzf resround-smoke-data.tar.gz
bash ResRound/ascend910b/images.sh load "$arch"
```

使用这个镜像创建 NPU 训练作业，挂载调度器分配的 910B 设备、驱动、共享数据及输出目录。启动后先运行 `npu-smi info`，再在容器内执行以下命令。示例假设交付目录挂载在 /work。可选的本地 HF 初始化依赖可用 `python3 -m pip install --no-index --find-links=/work/wheels safetensors==0.5.3` 安装。

```bash
cd /work/ResRound
export PYTHON="$(command -v python3)"
python3 -m ascend910b.check --device npu
OUT=/work/runs/910b-smoke NPUS_PER_NODE=1 bash ascend910b/smoke.sh
```

设备检查覆盖 E4M3 边界、量化代码、尺度搜索、共享残差拟合、TetraJet 随机舍入、Hadamard 与 EDEN，还会比较 Blackwell 固定张量的前反向结果以及融合 SwiGLU、因果注意力和交叉熵的输出与梯度。smoke 训练会对八种方法逐一保存和恢复。首次 8 卡 HCCL 验收把 NPUS_PER_NODE 改为 8、OUT 改成新目录。

## 用真实样本跑训练入口

```bash
NPUS_PER_NODE=1 bash ascend910b/launch.sh --model 345m --recipe shared_residual \
  --data /work/smoke-data/345m --steps 2 --micro-batch 1 --global-batch 1 \
  --eval-every 1 --eval-batches 1 --out /work/runs/345m-real-smoke
```

正式训练换入完整训练集。1.24B 选择 `--model 1p24b`，7B 选择 `--model 7b`。多节点在各节点运行同一个命令，设置相同的 NNODES、NPUS_PER_NODE、MASTER_ADDR、MASTER_PORT，以及各不相同的 NODE_RANK。节点共享输出目录，HCCL 网络使用平台分配的通信接口。恢复时沿用原 world size、微批、优化设置与日程，添加 `--resume`。训练入口保存每个 rank 的 CPU 和 NPU RNG。

默认数据并行每张卡保存全量 FP32 主权重和梯度，多卡分片 AdamW 状态；7B 仅主权重和梯度就约 50 GiB/卡，另需激活、工作区和分片状态。32 GiB 卡优先运行 345M 或 1.24B；这版入口的 7B 需要更大的单卡显存。64 GiB 卡也要用目标配方和微批验收峰值，无法仅凭卡数保证可运行。显存紧张可先把 `ASCEND_WEIGHT_CACHE_MIB=0`、微批设为 1，并保留重计算。

## 哪些计算已减掉

| 路径 | 实现与现场可调项 |
| --- | --- |
| 八种方法的注意力 | 默认调用 torch_npu 的因果融合注意力，复用设备上的因果掩码，按训练配置传递 dropout。Llama 的 MLP 使用融合 SwiGLU。 |
| 重复量化与配对拟合 | 复用同一优化器步内的确定性权重，跨微批、激活重计算共享。缓存按权重版本校验，步尾清空。默认上限 512 MiB/卡，可用 `--weight-cache-mib` 改大小。共享残差的九种配对复用左右各三组候选值。 |
| 两权重共享残差 | 每次在一个行块内完成尺度搜索、九种配对拟合和尾部量化。FC2 重放遇到缓存未命中时只生成反向需要的等效权重。7B 的 FC2 权重形状为 4096 × 11008，由此省去一份 129 MiB 的 BF16 拼接矩阵。这个数值按张量尺寸计算，整步峰值看测速日志。 |
| 基础 NVFP4 与 SAR | 16 × 16 的权重量化在转置前后等价。若前向权重仍在缓存，反向直接读取其转置视图，在该层少做一次整张权重量化。缓存未命中时按原布局重新量化。 |
| 全宽残差 | 直接用 BF16 做权重残差的减法和等效权重的加法，避免在这两步把整张 BF16 权重转换为 FP32。 |
| TetraJet-v2 | 反向按行块完成符号旋转、分组随机量化并直接写出 BF16 GEMM 输入。每块最多处理约 104 万个元素，适用于初始阶段与混合通道冻结阶段。 |
| 训练交叉熵 | 八种方法的训练 token 均有有效标签。每微批至多 20 万个 token 时使用 Ascend 融合交叉熵，logits 和损失按 FP32 计算。设备验收比较 512、32000 和 50304 三个词表大小的 loss 和梯度。[昇腾接口](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_cross_entropy_loss.md) |
| 重计算 | 对符合条件的无 dropout 低比特模型，跳过反向重放中没有消费者的 FC2 输出投影。可通过 `--recompute-layers` 调整重计算层数，或分别设置 `--replay-output-cache-mib` 与 `--replay-qkv-cache-mib` 保留一部分投影输出。 |
| 参数更新与多卡通信 | 加速模式使用 foreach AdamW。DDP 在梯度累积的前几个微批跳过同步，默认使用梯度桶视图。另有 `--grad-sync inplace` 和 `overlap`，供目标集群测试通信和显存差异。 |
| FP4 尺度和反向 | 910B 以 FP32/整数实现 E4M3 及相邻尺度搜索。可选 TorchAir 图覆盖行/块量化、配对拟合、TetraJet 的分组量化和 EDEN。在图模式下，RHT16/128 分解为 4/7 级蝶形加减，Quartet 族按块连接旋转和 EDEN 首遍估计，省去完整 FP32 旋转矩阵结果的写回。 |

`ASCEND_ACCEL=1` 为默认。额外的 `ASCEND_GRAPH=1` 需先以相同环境运行 `ASCEND_GRAPH=1 python3 -m ascend910b.check --device npu`，再比较计时。图首次编译会增加预热时间，计算顺序也会影响 FP32 末位。图编译报错时错误会直接显示。可用 `ASCEND_GRAPH=0` 单独使用默认加速。参考组使用 `ASCEND_ACCEL=0 ASCEND_GRAPH=0`。[融合注意力接口](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/80RC1alpha003/apiref/fmkadptapi/ptaoplist_000442.html)

## 测完整训练步

下面的命令在一节点 8 卡上测试全部八种配方，每种先测参考，再测加速。基准默认使用从固定种子生成的数据；想把数据拷贝也按实际负载计入，就传正式 `--data`。例子使用 345M，现场有余量时再换正式目标模型和微批。rank 0 按各步最慢 rank 的耗时记录，预热后取中位数。每个完整步含梯度累积、同步、裁剪和 AdamW 更新。为节省时间和存储，测速跳过验证与落盘，输出到独立目录。

```bash
NPUS_PER_NODE=8 python3 -m ascend910b.bench --model 345m --global-batch 32 \
  --micro-batch 1 --warmup 5 --measure 10 --out /work/runs/bench-345m
```

结果在 `summary.json` 和每条轨迹的 `metrics.jsonl`，含秒/整步、tokens/s、各 rank 的最高显存与结束训练 loss。图模式通过数值检查后加 `--modes reference fast graph`。TetraJet 默认测训练起始阶段；为单独测冻结混合通道后的开销，增加 `--recipes tetrajet_v2 --tetra-phase frozen` 并换新目录。该选项仅在测速时使用固定随机通道排列，正式实验仍按训练数据完成校准。

## 交付前验证

本地 CPU 检查跑通八种方法的前向、反向、更新、验证、保存及恢复。三步连续运行与一步后恢复再跑两步的训练和验证 loss 逐点相同。两层、两微批的小模型中，配对拟合调用从 32 次降到 8 次；在缓存容纳测试权重时，八种方法开启缓存与重放优化前后的参数梯度逐元素一致。单独对照了 E4M3 中点、随机舍入、配对结果、旋转及 EDEN，并通过已有 Blackwell 固定张量的 CPU 数值回归。使用 PyTorch 2.7.1 和 NumPy 1.26.4 在 CPU 上通过数值检查和 13 项回归测试。新对照包含跨块、补齐、全零输入、缓存命中和未命中，以及冻结后的 TetraJet 混合通道梯度。共享残差和 TetraJet 的新行块函数也通过 PyTorch Dynamo 整图捕获。另在两个 CPU rank 上执行了 DDP、inplace、overlap 三种同步模式的整步训练和验证。设备端的 CANN 编译、八卡 HCCL、显存上限和真实整步速度待公司 910B 现场测定。

在本机单独测量 Quartet 系列反向用于生成 EDEN 随机阈值的主机函数，CPU 目标、相同种子，每批调用 100 次，共 9 批，取中位数。22,016 通道（1,376 组）由 1,134.3 微秒降至 109.2 微秒，11,008 通道（688 组）由 571.0 微秒降至 99.8 微秒。此项只计主机生成，卡上数据传输和整步训练耗时由现场基准记录。

## 7B 反向与重计算的新版对照

默认 512 MiB 的步内权重缓存现在可以覆盖 7B 的 32 层。两权重共享残差、强无残差和全宽残差按每 16 个权重 1 字节记录最优 E4M3 尺度，同时编码初始尺度是否胜出，以保留原始舍入。32 层四个投影合计约 386 MiB，另有 128 个 FP32 标量。相同优化器步内的重计算和后续微批直接按记录解码，省去六个邻近尺度的比较。共享残差仍完成九种配对。基础 NVFP4 和 SAR 按 16×16 块保留尺度，全部记录约 24.1 MiB。参数更新后记录失效。

在检查点的初次前向中，若展开后的权重不会进入步内缓存，共享和全宽残差都把等效反向权重延后到重放时生成。以 7B 的 FC1（22016×4096）为例，前向少写一张 172 MiB 的 BF16 张量。TetraJet 冻结通道时同样推迟拼装只供反向使用的 FP32 权重，该形状对应 344 MiB。两处均按单张张量计算。

对于 Quartet-II、强无残差、全宽残差和两权重共享残差，默认 eager 路径将大矩阵的旋转及 EDEN 首遍处理按行块衔接。TetraJet-v2 的大矩阵量化直接写入输出；冻结通道的 MXFP8 反向分块生成 BF16 矩阵乘输入。重放只要求反向权重时省去相应的前向 BF16 副本。

八种方法都支持 `--projection-checkpoint-layers N`。选中的最后 N 个完整检查点块保留注意力、归一化与 MLP 激活的反向状态，仅对四个线性投影建检查点。反向重建所需操作数，省去整块重放时的 QKV、注意力输出和 FC1 投影矩阵乘。选更多块会让更多激活同时驻留。7B 新作业的默认值是 1 层，条件为加速开启、每卡微批为 1、有完整块重计算且未指定 FC1/QKV 输出缓存；其他配置默认 0 层。显存紧张时显式传 0 继续使用紧凑尺度缓存。恢复训练默认沿用断点内的层数。

在相同随机种子和输入上，本机 PyTorch 2.7.1 的 14 项回归与数值检查通过。4096×4096 的 BF16 权重为 7B 注意力输出投影的实际尺寸。单线程 CPU、缓存已命中、预热后交替测 3 次取中位数，共享残差仅重建反向等效权重由 2.56 秒降至 0.98 秒，强无残差的主权重由 2.00 秒降至 0.26 秒，输出逐元素相同。此计时只含该张权重的处理。

下表是本机 PyTorch 算子计数。两层 smoke 模型在一个优化器步内累计两个微批，均启用 8 MiB 步内缓存。记录前向和反向的 mm 与 addmm 调用数，两层都从整块检查点切换为逐投影检查点。TetraJet 在该表中处于初始阶段，融合注意力内部的矩阵乘不计入此表。

| 方法 | 上一版 | 逐投影检查点 |
| --- | ---: | ---: |
| BF16 | 66 | 54 |
| 基础 NVFP4 | 98 | 86 |
| SAR | 126 | 102 |
| Quartet-II | 130 | 118 |
| TetraJet-v2 | 66 | 54 |
| 强无残差 | 158 | 134 |
| 全宽残差 | 186 | 150 |
| 两权重共享残差 | 158 | 134 |

先运行 `python3 -m ascend910b.check --device npu`。现场验收现已包含八种方法在相同种子、两个微批下的梯度对照，TetraJet 包含冻结混合通道；另对紧凑尺度、跨块 EDEN 和 MXFP8 路径做数值对照。随后每个节点运行以下命令。示例为单节点 8 卡，每卡每步累计四个微批；四节点需沿用上文集群设置，并将 global batch 设成 128 才能保持同样的梯度累积次数。

```bash
NPUS_PER_NODE=8 python3 -m ascend910b.bench --model 7b --global-batch 32 \
  --micro-batch 1 --modes previous fast --phase-timing --warmup 3 --measure 8 \
  --out /work/runs/7b-replay-ab
```

`previous` 保留上一版的融合算子和 512 MiB 缓存，关闭本轮优化。`fast` 使用本轮默认值。若要只测权重路径，可传 `--projection-checkpoint-layers 0`；若有显存余量，换新目录后传 4 或 8。单测冻结后的 TetraJet 使用 `--recipes tetrajet_v2 --tetra-phase frozen`。比较 summary.json 中的 `seconds`、`backward_seconds`（含重计算）、`tokens_s`、`peak_gib` 与 `speedup_vs_previous`。`forward_seconds` 和 `backward_seconds` 是计算流事件按微批累加、跨 rank 取最大值，再取预热后的中位数。整步另按墙钟时间计入数据准备、同步、裁剪和优化器。910B 的实际收益与可容纳的层数以这些现场数据为准。
