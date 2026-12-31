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
OUT=/shared/runs/metis-50 bash examples/qwen3_100.sh quick --qii-variant metis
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

- [CHON](https://arxiv.org/abs/2602.02047) 采用在线 HCP。先用激活 1×16 和权重 16×16 量化，按两侧逐通道平均绝对残差之和选取 9.09% 的列，四舍五入到整数。按 Algorithm 1 拼接原矩阵和两组交叉补偿列后重新编码，末尾不足 16 的块补零。最后 4 个 Transformer 层保持 BF16。其余层里按组拆出 V 投影，保留 V 的 BF16 前反向，Q 和 K 仍走 HCP。主分支反向复用本库的 TE 风格 SR 和 RHT16，掩码选择不求导。每个本地微批都重新选列。
- [Metis](https://proceedings.iclr.cc/paper_files/paper/2026/file/7740c0dc79dc282a29384ceb9d3b2408-Paper-Conference.pdf) 按式 (1)–(2) 实现。初始化时把每个投影权重拆成可训练残差及 U、S、Vᵀ 三个参数，S 从对角矩阵开始。激活和输出梯度在每个微批动态分解。两边因子与残差分别按 1×16 做带随机舍入的 NVFP4 编码，中间矩阵和奇异值保持高精度。验证时合并有效权重。选择各矩阵较短边的 1.5% 作为秩，取最近整数，至少为 1。使用整个微批、随机 SVD、8 个额外基向量和一次幂迭代，未使用跨批子空间缓存。上述细节是本实现的选择。Qwen 权重秩为 38，参数总量从 4,022,468,096 增至 4,090,616,384。记录分解前的源摘要和分解后各副本的实际摘要，低秩分解及 BF16 舍入会改变初始表示。
- 原 [Metis 代码](https://github.com/sii-research/Metis/tree/8e567badae983bcdf4429560a7f8252a2a963a1e) 的启动参数、量化器注册和论文公式存在差异。这里按论文公式实现，未宣称与作者训练逐位等价。
