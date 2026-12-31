# 在 H200 上运行 CHON 和 Metis 对照

保留 `RECIPE=qii`。不指定变体时，Qwen3-4B 继续使用原 Quartet II（4/6）。指定 `QII_VARIANT=chon` 或 `QII_VARIANT=metis` 后，四种投影改用所选方法。两种方法都不叠加 Quartet II 的 4/6 和 MS-EDEN。旧写法 `RECIPE=quartet_ii` 仍有效。

## Qwen3-4B

沿用[跨机核对](QWEN3_100.md)的数据、初始化文件和节点变量。所有节点同时运行同一条命令，各节点单独设置 NODE_RANK。两组任务依次启动，每组使用独立的共享输出目录。

```bash
export NNODES=2 GPUS_PER_NODE=8 NODE_RANK=0
export MASTER_ADDR=node0 MASTER_PORT=29571
export DATA_ROOT=/shared/qwen3-4b-refinedweb-40b
export INIT_FILE=/shared/qwen3-4b-step0.pt
export RECIPE=qii

OUT=/shared/runs/chon-50  bash examples/qwen3_100.sh quick --qii-variant chon
OUT=/shared/runs/metis-v2-50 bash examples/qwen3_100.sh quick --qii-variant metis
```

16 卡和 32 卡分别设置 NNODES 为 2 和 4。GBS 192、MBS 3、序列长 4096，分别累积 4 和 2 次。默认重算 36 层。可用 DRY_RUN=1 检查启动参数。快速模式在第 50 步执行统一 BF16 验证。两种方法尚无实测参考轨迹，`STRUCTURAL ONLY` 仅表示配置、起点、数据、日程和日志覆盖检查通过。禁止拿原 Quartet II 的数值当作它们的目标曲线。

继续同一条 50,863 步日程时保持节点数、配方和输出目录不变。以下以 CHON 为例。Metis 同时修改 QII_VARIANT 与 OUT。已有断点由签名区分变体、并行规模、数据和模型配置。

```bash
RECIPE=qii QII_VARIANT=chon OUT=/shared/runs/chon-50 RESUME=1 MICRO_BATCH=3 RECOMPUTE=36 \
  SAVE_INTERVAL=500 bash examples/qwen3_qii_4b_40b_h200.sh --reference-100
```

## GPT-2 345M 与 Llama 1.24B

在独立训练器 `bash h200/launch.sh` 原有的模型、数据和 batch 参数之外，传入 `--recipe qii --qii-variant chon` 或 `--recipe qii --qii-variant metis`。该入口仍使用各自的训练数据与初始化。不要传入 Qwen 的权重文件。这里没有改 Megatron 桥接入口。

## 数值口径

这两套是独立实现的实验对照，按 NVFP4 量化后解码到 BF16 做乘法。不能据此报告原生 FP4 吞吐。两套都使用 BF16 attention core、嵌入和输出头。没有在 H200 上验证过端到端收敛、性能和峰值显存。

### CHON

依据[论文图 9、§4 及附录 C.3](https://arxiv.org/pdf/2602.02047#page=20)，HCP 只在前向使用，RHT 只在权重梯度乘法中使用。最后四层及其余层的 V 投影保留 BF16 前反向。对其余线性层采用以下配置。

| 乘法 | 操作数与量化方式 |
| --- | --- |
| FPROP | X 按 1×16，W 按 16×16，均最近舍入。按双方逐通道平均绝对误差之和选取 9.09% 的列，按算法 1 拼接交叉补偿项后重新编码。 |
| DGRAD | dY 逐行 1×16 随机舍入，原 W 的转置按 16×16 最近舍入，不做 RHT。 |
| WGRAD | 对 dYᵀ 和原 Xᵀ 的归约维应用同一组带符号 RHT16。两者均逐行 1×16，前者随机舍入，后者最近舍入。 |

这是动态 HCP 移植版。每个微批重新选列，Q、K 合并打分，反向不对掩码求导。未找到可核验的 CHON 官方训练源码。附录 C.3 的前向一维、反向二维描述针对 GLA。对 Softmax Qwen，逐操作数的分块、舍入及固定符号向量沿用本仓库的 TE 风格实现。

### SVD-Metis v2

对照作者的 [Qwen3-0.6B 启动脚本](https://github.com/sii-research/Metis/blob/21bcea3c362024d69849a22c2799e144f0341f2b/run_qwen_nvfp4_svdmetis.sh#L48-L67)、[线性层](https://github.com/sii-research/Metis/blob/21bcea3c362024d69849a22c2799e144f0341f2b/Metis/bitlinear.py)和[量化器](https://github.com/sii-research/Metis/blob/21bcea3c362024d69849a22c2799e144f0341f2b/Metis/quant.py#L200-L278)。这是该脚本在 4B 上的移植。更新前的 Metis v1 检查点与本版不兼容，请从同一份 step0 在新目录启动。

- 每层分别处理 Q、K、V、O、gate、up、down。以步骤 0 的权重做一次完整 FP32 SVD，截断至秩 16，训练残差 R、U、奇异值向量 s 和 Vᵀ。训练中不执行周期性合并。Qwen3-4B 共 4,055,502,272 个参数。
- 低秩分支使用原始 X、dY 做常规前反向。残差分支对 X、dY 独立做微批 SVD（q=16，niter=2）。Uᵀ、Vᵀ、剩余矩阵分别编码，奇异值保持高精度。无跨步缓存。
- X 和 R 前向最近舍入，反向对 dY 随机舍入，复用前向已重建的 X 和 R。按行 1×16，用原始块尺度选 E2M1 编码，解码才将尺度舍入为 E4M3。
- 沿用本仓库的 BF16 参数存储与 GEMM、FP32 优化器主权重、统一的 40B 日程和 BF16 合并权重验证。SVD 与量化计算使用 FP32。秩 16 来自作者 0.6B 示例，未在 4B 上调参。初始化比普通 QII 慢。
- CPU 单层 FP32 核对覆盖 128→128、128→256、256→128 和 128→32。固定相同输入、权重与随机状态，输出及 X、R、U、s、Vᵀ 的梯度与上述作者代码逐位相同。该检查不代表完整 BF16 轨迹相同。

### 加速路径和回退

`H200_VARIANT_FAST=1`（默认）启用下列优化。设为 `0` 可对照同一算法的逐操作实现。此开关独立于 `H200_ACCEL`。两种模式的权重格式相同。

- CHON 保留按原尺度编码的 16 对齐前缀，只对拼接的补偿列重新编码。仍按当前输入独立选择热点。
- Metis 把块尺度、E2M1 编码和 E4M3 尺度还原融合到现有 Triton 路径。随机舍入仍由 PyTorch 产生相同形状的噪声。Qwen 激活重算时复用同一微批、同一层、同一投影第一次前向的 SVD 因子，反向输出梯度单独分解。各层和各投影之间不共享因子。这个优化利用了 Qwen 层中没有 dropout 的条件。

可运行 `python -m unittest h200.tests.test_qii_variants` 检查梯度、重算与随机状态。GPU 回归用例需支持 BF16、FP8 和 Triton。训练器沿用原有 PyTorch 和 Triton 环境。
