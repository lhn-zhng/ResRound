# H200 上的 AAAI 主表对照

训练入口的 `awr`、`sar_awr`、`quartet_ii`、`tetrajet_v2` 可与 `bf16`、`nvfp4` 和 `sar` 共用数据、模型和验证设置。各方法沿用各自的前向、输入梯度和权重梯度定义。Hopper 上可用融合内核完成支持的量化步骤，`H200_ACCEL=0` 切回 PyTorch 参考版本。所有 H200 结果应注明为数值仿真。H200 将解码值送入 BF16 矩阵乘法，原生 NVFP4 GEMM 的乘加与累加规则、打包、吞吐和显存表现另行测量。训练器用 FP32 主权重和 BF16 模型计算，验证走统一 BF16 前向。

| 运行编号 | 实际计算与状态 |
|---|---|
| `awr` | 2D 权重块的固定尺度上优化两个相邻编码。每个 128 通道组至多改两处，最多 1,024 个等距采样行，Gram 非对角系数 0.5。用关闭 TF32 的完整行 FP32 守卫筛选。 |
| `sar_awr` | SAR 先分离原始激活中的离群值；AWR 使用量化后稠密激活的样本，稀疏分支使用 BF16 权重。两种 AWR 都只在 QKV、投影和 FC1 生效，同一优化器步内复用第一次前向产生的临时权重，FC2 维持原舍入规则。 |
| `quartet_ii` | 使用 `core.linear` 中独立的 Quartet-II 分支。反向重新量化前向的解码激活和解码权重，梯度 GEMM 采用 RHT128 和 MS-EDEN。 |
| `tetrajet_v2` | FP32 外尺度覆盖同一行的 128 个元素，E4M3 内尺度覆盖 16 个元素。两项反向 GEMM 的收缩维分别使用匹配的 RHT16 和随机舍入。混合精度运行将选出的输入通道送入按 32 个元素分组的 MXFP8，保留其前向和权重梯度贡献。 |

在支持的 CUDA 设备上，AWR 将编码候选、每组改动选择和结果写回合并，并保持 FP32 Gram 矩阵、两轮残差积及全行守卫的行分块和运算顺序。Quartet-II 与强基线共用融合的 Hadamard 旋转和 MS-EDEN 反向。TetraJet-v2 将通道读取、两级尺度、RHT16 与按原计数器舍入融合，沿用原选择及重置条件。BF16、普通 NVFP4、SAR 和八组消融也可在相同训练入口切换重算层数，用稳定的整步吞吐比较显存与速度。[实测与命令](../VALIDATION.zh-CN.md)

## TetraJet-v2 的校准与续跑

训练服务器的 345M 命令启用 `mix_fp8_osci_reset_mem_eff`。第 501 次更新完成后开始记录接下来 50 步各输入通道的 L2 范数，累加后跨数据并行进程求和，将最高的约 10% 通道固定为 MXFP8。通道数向上对齐到 128 个，128 宽的 smoke 层可能只有 FP4 通道。重算阶段跳过记录。模块会在每个优化器步完成后合并本步各 rank 的统计，因此所有 rank 保存相同的校准状态。跨卡加法顺序和排序并列项可能与历史 TP 运行存在差异。

345M 的 OsciReset 从第 11,000 步起每 200 步执行一个周期。开始时跟踪最靠近编码边界的 10% FP4 权重；接下来 50 步分别记录量化权重和高精度权重的累计路径长度，再把路径比达到 8 的候选重置到当前编码中心。检查点会保存通道选择和进行中的振荡统计。模型通过同一入口的 `after_optimizer_step` 更新这些状态。脚本使用 `H200_TETRA_RESET_START` 覆盖默认开始步数，0 表示关闭。此开始步数来自 345M；原服务器 1.24B 命令设为 30,400。若 7B 只跑 4,000 步且采用默认值，实验应注明 OutControl 已生效而 OsciReset 尚未触发。7B 若修改该值，应按预先确定的训练协议记录。

## 可核对的训练服务器源码

| 源码或启动器文件名 | 已读取版本的 SHA-256 |
|---|---|
| `weight_rounding.py` | `5a8d682b5af126f8c72ffaf58baa168bdfc9ca4c10a8f00a8b24994855d6f5b2` |
| `tetrajet_v2_linear.py` | `8ed65d4af976d3a41cc1db9418c244a3146926675be05b85b15d63fc64ff4606` |
| `train_gpt2_345m_openwebtext_tetrajet_v2_evalbf16.sh` | `065d8b07b69a7290f32b77795b938a207abf04443bed3124429b95df0e8c77f6` |
| `train_llama2_1p24b_refinedweb_25b_tetrajet_v2_evalbf16.sh` | `fa215310d54d10841d45ab326889ea70f758bb54df121aebe349ad12a5b0e204` |
| `quant_fp4.cu` | `a9ddb4115bb0716af6e9da8d4858e3aadc53e26b94bf50475c5954dcff600b6a` |
| `quant_fp8.cu` | `92033c1c30e896670a720cfc17390f2ef8c9f44868191fbe1d74c8fc88daa944` |

训练服务器上 TetraJet-v2 作者代码的 Git 提交为 `ca5953f643d85c793fb3a210bf21f17fc88ce83e`。随机舍入的偏移哈希与符号位、FP4 共享尺度和 OutControl/OsciReset 路径参照上述源文件移植。极小值的零尺度边界、设备随机数生成及 BF16 乘加仍应使用原训练机样本与 H200 逐层核对，尤其是临界位置上的编码和重置决定。[TetraJet-v2 官方实现](https://github.com/thu-ml/TetraJet-v2-NVFP4Training) · [Quartet-II 官方实现](https://github.com/IST-DASLab/Quartet-II)

在 CPU 上，三个随机种子的 128×256 权重和 96×256 激活样本使用相同的固定量化尺度，H200 移植的 AWR 结果与服务器原筛选函数逐元素一致。三组分别改变 512、512、508 个编码。这项检查针对 AWR 选择和守卫；完整训练的算子级验收仍需在目标 GPU 上执行。
