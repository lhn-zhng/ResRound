# ResRound 昇腾 910B 离线训练交接

本分支以可运行的 H200 交付提交 `74518a4` 为起点。训练入口共用模型、数据窗口、学习率日程和八种方法的前反向定义。在 910B 上，权重、激活和梯度按各自配方量化，再解码为 BF16 做矩阵乘。基础 NVFP4、SAR、Quartet-II、TetraJet-v2、强无残差、全宽残差、两权重共享残差和 BF16 均有入口。报告 910B 的结果时请注明 BF16 GEMM 数值模拟。

## 8×910B、31.05 秒一步后第三步 OOM

现场口径为 7B NVFP4、全局批 32、每卡微批 1，每卡累积 4 次。Triton 的 31.05 秒/步对应 2110 tokens/s，反向（含重计算）25.19 秒，占整步约 81%。现场报告峰值 62.9 GiB，第三步 OOM 提示还差约 752 MB。记录没有给出 OOM 所在阶段，前两步的结果暂作短测。代码已合入现场三处兼容改动：tile16 的列块宽度为 128，int8 先转 int32 再取 sign，验收用的 uint8 arange 在 CPU 创建后拷到设备。

**先验证持续训练。** 下列 8 卡短测完成 8 次真实 AdamW 更新，前 2 步预热，后 6 步计算中位数。启动时核对同步方式、数据、种子和权重缓存与原作业一致，示例沿用 bench 默认 DDP 和合成 token。FC1/QKV 主机缓存保持零。以下命令均在新的代码目录、相同容器中运行。

```bash
NPUS_PER_NODE=8 python3 -m ascend910b.bench --model 7b --recipes nvfp4 \
  --modes triton --global-batch 32 --micro-batch 1 --weight-cache-mib 512 \
  --stage-adam-mib 2048 --te-rht mm --warmup 2 --measure 6 --phase-timing \
  --out /work/runs/7b-nvfp4-8step-mm
```

`--stage-adam-mib 2048` 给每个 rank 最多 2 GiB 锁页主机内存保存本地 ZeRO 分片的一部分 FP32 AdamW 一阶、二阶矩。8 卡合计最多 16 GiB 主机内存。两次参数更新之间，这些矩只占用主机内存。更新时每次只调回一个已选参数的矩，仍用原设备上的 AdamW 更新，随后拷回主机。驻留设备的其余参数分批更新以控制 foreach 临时张量。rank 0 的启动记录含实际所选矩的字节数 `staged_adam_bytes`。实际步时包含传输，实际峰值还取决于故障所在阶段。默认值为零。正式训练可向 `ascend910b/launch.sh` 传相同的选项，`--te-rht` 对应训练环境变量 `ASCEND_TE_RHT`。

**再测反向。** Triton 路径的大矩阵 absmax 改为分块归约，NVFP4/SAR 在 dX 完成后释放本次构建的临时权重和量化梯度。对于 dW 的 RHT16，候选内核直接从转置视图读取 BF16 数据；普通指数范围内用四级加减计算，指数跨度过大或极端的组走原 FP32 矩阵乘。随机舍入仍由原 PyTorch 分块随机数驱动。在现场先运行单卡验收，它检查八次暂存 AdamW 更新、两条 RHT 路径的输出、量化结果和下一组随机数，并分别报告两个 7B 尺寸的局部耗时。

```bash
python3 -m ascend910b.bench_backward --repeat 3
```

若 2048×22016 在目标机的反向操作数准备耗时下降，复用上面的八步命令，改 `--te-rht butterfly` 并换输出目录。在两个目录的 `summary.json` 比较 `seconds`、`backward_seconds` 和 `peak_gib`。默认旋转方式仍为 mm。新内核仅用于大于 2²⁴ 个元素且对齐的转置 BF16 操作数。两个版本都可用 2 GiB 暂存预算，便于单独比较旋转收益。

若仍 OOM，同一配置另开新目录，加 `--trace-memory`。每个 rank 的 `memory-rank-XXXX.jsonl` 会记录步号、微批、最近进入的阶段、已分配和保留的设备内存及进程峰值。保留出错 rank 的末尾记录和原始 OOM 栈；这比逐项增加缓存更能确定下一步要削减哪个阶段的峰值。首次八步验证先关闭 `--profile-qdq`，以排除额外剖析步和事件对临界显存的影响。

本机双进程 Gloo 用正式训练入口运行 NVFP4 小模型，每步累积四个微批，第四步保存并恢复到第八步，最终权重、两个 rank 的 AdamW 状态和 RNG 均与连续训练逐项一致。NVIDIA 源机另测了真实锁页传输的八次 AdamW 更新，以及 RHT16 在转置、尾块、零值和宽指数范围上的数值。对 2048×22016，单独旋转加峰值归约的临时显存峰值在源机由 344 MiB 降至 90 MiB，中位耗时由 1.19 ms 降至 0.68 ms。2048×4096 上候选内核较慢，因此保留矩阵乘。以上局部数字来自 NVIDIA；持续训练与实际整步收益需在 910B 验收。

## 针对现场 203.5 秒一步的排查和更新

现场记录中，7B 基础 NVFP4 为 227.9 秒/步，开启 512 MiB 权重缓存后为 203.5 秒/步，BF16 为 7.95 秒/步。若三组的 token 数和计时口径一致，开缓存减少 24.4 秒，即步时下降 10.7%，仍是 BF16 的 25.6 倍。截图没有给出软件提交号、卡数、累积次数或预热方法。下面的 50cdb3c 对照用来在同一台机器上重新建立基准。

**第一步只用一张卡。** 在训练使用的同一 Python 环境和代码根目录运行。默认的 direct 实现只依赖现有的 torch 和 torch_npu。byte 尺度解码改用 256 项查表；常见的 E4M3 编码后立即解码直接舍入到最终值。基础 NVFP4 和 SAR 的 16×16 权重按每个方块计算一次尺度，行量化直接生成 BF16 操作数。共享残差系列的尺度搜索先比较解码值，再编码胜者，紧凑 EDEN 直接生成解码值。

```bash
python3 -m ascend910b.bench_qdq --backend direct
```

命令先对照边界、尺度、量化结果及随机数状态，再做设备同步计时，输出 reference 和 direct 的中位毫秒数。报告分别列出 22016×4096 个元素的 uint8/int32 解码、真实权重的 352256 个 uint8 尺度解码、无缓存量化、首次建缓存、缓存命中，以及 2048×22016 梯度的随机行量化。整张权重的单算子耗时不能直接当作一步内尺度解码的耗时。

**有 Triton-Ascend 时同时测融合内核。** 已交付的两种架构镜像均核到 Triton-Ascend 包。公司自建环境可以先运行下列导入检查。两种实现均不需要 TorchAir，无需访问内部 pip 源。triton 模式对连续的 16×16 权重将尺度、E2M1 舍入和 BF16 写回融合为一次内核启动；命中缓存时直接读取尺度。对行量化，随机数仍按原分块由 PyTorch 生成，交给内核作舍入。其余路径沿用 direct 或已有实现。

```bash
python3 -c 'import torch_npu, triton, triton.backends.ascend; print(triton.__version__)'
python3 -m ascend910b.bench_qdq --backend triton
```

**只让通过验收的版本进入整步对照。** 以下示例假定单节点 8 卡、全局批 32、每卡微批 1。复测截图时要换成现场原有的卡数、全局批、序列长度、同步方式、初始化与数据。bench 默认使用合成 token；要测现场训练数据，追加 `--data /work/data`。有 Triton 时将命令里的 `fast` 换为 `triton` 即可和同一基线比较。先只跑 NVFP4，在实际整步有收益后用新目录换成 `--recipes shared_residual`。两种方法的热点可以不同。新作业可用 `ASCEND_QDQ=reference` 复用上版量化路径。

```bash
NPUS_PER_NODE=8 python3 -m ascend910b.bench --model 7b --recipes nvfp4 \
  --modes 50cdb3c fast --global-batch 32 --micro-batch 1 --weight-cache-mib 512 \
  --warmup 1 --measure 2 --phase-timing --profile-qdq --out /work/runs/7b-nvfp4-qdq
```

`summary.json` 中的 `seconds` 和 `speedup_vs_50cdb3c` 对比稳定整步。`--profile-qdq` 会在每组末尾额外执行一步，写入 `nvfp4/<模式>/qdq_profile.json`，该步从基准中排除。文件按 rank 0 计算流上的耗时排序，给出前向和反向（含重计算）各类量化的调用次数、累计秒数，并区分权重尺度缓存命中与未命中。外层已计时的操作会包含其子操作。矩阵乘、多卡通信、优化器等仍计入整步，两份文件可用来判断下一轮应优化的部分。

本机 PyTorch 跑通了八种方法的小模型更新对照。融合内核在 NVIDIA 源机做了数值交叉验证，含完整 7B FC1 尺寸；910B 上的编译、数值一致性和吞吐以以上现场验收为准。精确除法使用 Triton 的 div_rn。[Triton-Ascend 数学算子文档](https://triton-ascend.readthedocs.io/en/latest/python-api/triton.language/math_ops.html)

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

## 与 e915879 对照 7B 整步

两权重共享残差现在每对权重用 4 位保存九种配对中的胜者。在同一优化器步内，后续微批及检查点重放直接重建已选的主权重和偏移，仍按原先的舍入规则生成尾部；参数版本变化会使记录失效。以本仓库的 7B 模型为例，128 个投影的配对记录共 1544 MiB，尺度记录约 386 MiB。默认先为全部尺度留足空间，再按投影的前向顺序分配配对记录。

| 每卡权重缓存 | 设备保存配对的投影数 | 按权重元素计的配对覆盖率 |
| ---: | ---: | ---: |
| 512 MiB | 11 / 128 | 8.0% |
| 1024 MiB | 54 / 128 | 41.1% |
| 2048 MiB | 128 / 128 | 100% |

显存受限时，保留默认 512 MiB，增加 `--host-pair-cache-mib 1536`，设备存下的 11 个投影仍在设备上，其余配对占用约 1421 MiB 锁页主机内存/rank。该配置覆盖全部配对，每次从主机命中都需要传输，整步时间取决于机器的主机到 NPU 带宽。主机缓存默认 0 MiB。

八种方法均支持独立选项 `--host-fc1-cache-mib`。每卡微批 1、序列长 2048 的 7B 单层 FC1 输出是 86 MiB 的 BF16 张量。前向异步拷到锁页主机内存，反向进入该块时预取到设备，执行 FC1 前等待传输完成。已使用逐投影检查点或设备输出缓存的层会跳过。默认布局下，31 个整块检查点可用 2666 MiB/rank 覆盖；8 rank 节点合计约 20.8 GiB 主机内存，另有传输缓冲和训练进程自身开销。建议单独测这个开关，再判断是否和主机配对缓存一起用。

Quartet-II、共享残差、强无残差和全宽残差的 EDEN 在首遍保留 BF16 尺度及精确的二倍 E2M1 数值；末遍缩放时直接使用它们。NVFP4 和 SAR 在反向命中 16×16 尺度时按块转换主权重。共享残差和强无残差的只重建反向权重路径也按块转换。冻结通道的 TetraJet-v2 在仅重建反向权重时按行块拼装 FP32 权重。BF16 使用现有权重缓存预算保留部分大投影的 BF16 副本，每次使用仍向原始 FP32 参数传回梯度；它可能比上一版占用更多实际显存，`--weight-cache-mib 0` 可关闭。

在本机单线程 CPU 上，`python3 -m ascend910b.bench_pair --device cpu` 测得 4096×4096 共享残差投影的一次反向权重重建从 0.976 秒降到 0.525 秒。计入首次搜索和记录，模拟 4 个微批的 4 次前向权重准备与 4 次重建，合计从 9.36 秒降到 6.19 秒。首次准备两组均约 2.6 秒。每项预热一轮，再交替测三轮取中位数，逐元素核对权重；计时不包含投影矩阵乘、通信或优化器。可以用 `--device npu` 在现场复核。两层小模型两微批中，给一个整块检查点复用 FC1 后，八种方法均减少矩阵乘调用，共享残差从 146 次降至 142 次，全宽残差从 168 次降至 162 次。

本机 CPU 数值检查和 15 项针对性回归已通过。八种方法在小模型上各做两次 AdamW 更新、每次累积两个微批，使用相同输入与种子，逐点 loss、更新后的参数和 CPU RNG 状态完全一致。主机缓存的 CPU 测试使用内存副本，设备间传输须在目标机上验收。

先在容器中运行 `python3 -m ascend910b.check --device npu`，其中包含真实的锁页主机内存往返、跨流预取与模型梯度检查。8 卡上先用相同的设备缓存对比两个提交的默认设置。

```bash
NPUS_PER_NODE=8 python3 -m ascend910b.bench --model 7b --global-batch 32 \
  --micro-batch 1 --modes e915879 fast --phase-timing --warmup 3 --measure 8 \
  --out /work/runs/7b-step-default
```

若要测共享残差全覆盖，再用同样的全局批量、种子和步数，只跑 fast，并复用上一次的对照数据。

```bash
NPUS_PER_NODE=8 python3 -m ascend910b.bench --model 7b --recipes shared_residual \
  --global-batch 32 --micro-batch 1 --modes fast --host-pair-cache-mib 1536 \
  --phase-timing --warmup 3 --measure 8 --out /work/runs/7b-shared-host-pairs
```

单测 FC1 主机缓存可在第一条命令中添加 `--host-fc1-cache-mib 2666`，使用新输出目录。冻结的 TetraJet 另加 `--recipes tetrajet_v2 --tetra-phase frozen`。四节点 32 卡若要维持每卡累计 4 个微批，改用 global batch 128，并按前文在各节点设置节点号和 rendezvous 地址。比较 summary.json 中的 `seconds`、`backward_seconds`、`tokens_s` 和 `peak_gib`。同批运行两种模式还会给出 `speedup_vs_e915879`。

若内网已有上一版镜像，可只传 `resround-910b-update.tar`。在原架构交付目录解包，按该架构的 SHA256SUMS 验证，再将新的代码包解到训练使用的位置。

## 7B 反向和重计算，与 9a04f7c 对照

**先测整步。** 在相同的卡、数据、批量和梯度同步方式下比较八种方法。以下命令以单节点 8 卡、每卡每步 4 个微批为例。在容器的代码根目录运行。正式数据测速可加 `--data /work/data` 指向已分词的数据目录。四节点沿用前文的 rendezvous 环境，在每个节点执行同一条 bench 命令并将全局批量改为 128。

```bash
python3 -m ascend910b.check --device npu
NPUS_PER_NODE=8 python3 -m ascend910b.bench --model 7b --global-batch 32 \
  --micro-batch 1 --modes 9a04f7c fast --grad-sync overlap --phase-timing \
  --warmup 3 --measure 8 --out /work/runs/7b-backward-ab
```

`9a04f7c` 在同一代码和环境里运行上一版路径。先看各方法预热后整步中位数 `seconds`、`speedup_vs_9a04f7c` 和 `peak_gib`，再看包含重计算的 `backward_seconds`。步时包含通信、裁剪和优化器更新。TetraJet 初始阶段和冻结混合通道应分别计时，冻结阶段另开目录并加 `--recipes tetrajet_v2 --tetra-phase frozen`。本地没有 910B 实机整步数据。

**减少重放的投影。** 八种方法均可用 `--split-checkpoint-layers N` 在 N 层保留注意力后的 BF16 残差，把注意力和 MLP 分开重算。7B 每卡微批 1、序列长 2048 时，每选一层多保留 16 MiB 激活。新作业在此配置且加速开启时默认最多 4 层，约 64 MiB/rank；从旧断点恢复沿用原布局。默认另有 1 层逐投影检查点，另外 31 层均可拆分。要测更大的计算收益，沿用前一条命令的批量和同步方式，在新目录单跑 `--modes fast --split-checkpoint-layers 31`，额外保留 496 MiB/rank。显存不足可逐步减少层数。启用拆分的层仍然重算注意力内核及反向所需的线性层操作数。

**复用 QKV。** `--host-qkv-cache-mib 1488` 在默认 7B 布局下可覆盖剩余 31 层，每层 48 MiB/rank。单节点 8 卡的 QKV 锁页内存预算合计 11.625 GiB；每个微批每卡须写出和读回各 1488 MiB。默认预算为零。可在选定拆分层数后单独加这个选项，并与同层数结果比较。原有 FC1 缓存另用 `--host-fc1-cache-mib 2666`；两者同时启用时每节点预算合计约 32.45 GiB。每个微批在自己的反向消费并释放缓存。

以下是本机两层 smoke 模型、两个微批的 `aten.mm/addmm` 总调用数，含前向与反向。两组均保留一层逐投影检查点，只改变另一层；最后一列同时复用该层 QKV 和 FC1。TetraJet 使用冻结通道。各矩阵形状和耗时不同。

| 方法 | 9a04f7c | 仅拆分 | 拆分，加 QKV 和 FC1 缓存 |
| --- | ---: | ---: | ---: |
| BF16 | 60 | 58 | 54 |
| 基础 NVFP4 | 92 | 90 | 86 |
| SAR | 114 | 110 | 102 |
| Quartet-II | 124 | 122 | 118 |
| TetraJet-v2 | 68 | 66 | 62 |
| 强无残差 | 146 | 142 | 134 |
| 全宽残差 | 168 | 162 | 150 |
| 两权重共享残差 | 146 | 142 | 134 |

**直接优化反向。** 两权重共享残差、强无残差、全宽残差和 Quartet-II 的 EDEN 解码直接消费首遍量化生成的 int8 分块，并根据原随机阈值直接生成舍入后的 E4M3 尺度。仅统计 7B 的 128 张投影权重，每卡每微批省去 6.03 GiB 编码的一次整张复制。CPU 单线程对转置的 4096×4096 BF16 权重做旋转加 EDEN，两版本交替测 5 轮，预热另计，中位数为 0.344 和 0.333 秒。NVFP4 和 SAR 的权重梯度对超过 2²⁴ 元素的大操作数复用旋转工作区，例如 2048×22016 的 FC1 梯度少申请一份 86 MiB BF16 张量。本机该尺寸的旋转加随机量化中位数为 1.082 和 1.072 秒。两处均已核对输出。上述计时仅涵盖对应算子。

**单测多卡同步。** 新增的 `--grad-sync owner` 在最后一个微批反向时，将每个参数的累积梯度归约给实际负责更新它的 ZeRO rank。各 rank 交换每个参数的范数，按原有参数顺序计算全模型裁剪系数，仅扫描和缩放本地分片。先用两卡验证目标 HCCL 环境，再在相同拆分层数、缓存和批量下对比。以下两次 bench 分别使用新目录，直接比较 `seconds`。

```bash
torchrun --standalone --nproc-per-node 2 -m ascend910b.check_owner --device npu
for sync in overlap owner; do
  NPUS_PER_NODE=8 python3 -m ascend910b.bench --model 7b --global-batch 32 \
    --micro-batch 1 --modes fast --fast-grad-sync "$sync" --phase-timing \
    --warmup 3 --measure 8 --out "/work/runs/7b-sync-$sync"
done
```

在本机 PyTorch 2.7.1，两种重算配置的小模型对照覆盖了八种方法。每种各更新两步、每步累积两个微批，逐微批 loss、更新后的权重和 CPU RNG 一致。双进程 Gloo 上的 owner 与 overlap 对照也覆盖八种方法，各 rank 使用不同输入，两步后的权重、loss 和本地 AdamW 状态逐项一致。共享残差还用正式训练入口进行了两步保存、恢复至第三步的检查，最终权重、两个 rank 的优化器与 RNG 状态均与连续训练一致。
