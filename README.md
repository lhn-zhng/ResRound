# Qwen3-4B 的 Step 0 初始权重

本分支用 **约 1.6 MB 的代码和校正数据**，在 CPU 上还原 ResPair 实验使用的 `qwen3-4b-step0.pt`。生成器逐张量检查 290 个 BF16 参数张量，最后核对整个文件的 SHA-256。生成过程不需要原始权重、训练语料、网络、PyTorch 或 GPU。

适用范围是本项目按 Qwen3-4B-Base 架构、seed 42、Megatron TP2 生成的随机初始化。产物只含模型初值。继续已有训练应加载原训练断点，其中还保存了优化器和进度。

## 1. 生成一次

需要小端 Linux 或 macOS、Python 3.9+、支持 C++17 的 GCC 或 Clang，以及可写目录。为输出预留至少 8.1 GB 空间。多机训练时只在一个节点执行一次。以下示例把生成器和文件放在共享目录，可按实际挂载路径替换 `/shared`。

```bash
export STEP0_DIR=/shared/qwen-step0
export INIT_FILE=/shared/qwen3-4b-step0.pt

git clone --depth 1 --single-branch --branch tools/qwen3-4b-step0 \
  https://github.com/lhn-zhng/ResRound.git "$STEP0_DIR"
python3 "$STEP0_DIR/generate.py" --output "$INIT_FILE" --threads 8
```

看到 `Checked 290 tensors`、下方的完整文件哈希和 `Ready` 即可使用。生成器先写临时文件，所有校验通过后才用硬链接发布最终文件。若输出路径已存在，程序拒绝覆盖。已有文件直接执行第 2 步。

如需指定编译器，可在命令前设置 `CXX=g++`。如果系统临时目录禁止加载动态库，把 `TMPDIR` 指向可执行且可写的目录。目标文件系统不支持硬链接时，先生成到本机磁盘，复制到共享目录后再次校验。

只测试当前机器能否重建、暂不保存 8 GB 文件时，使用以下命令。它会计算完整内容和哈希。

```bash
python3 "$STEP0_DIR/generate.py" --check-only
```

## 2. 核对磁盘上的文件

```bash
python3 "$STEP0_DIR/generate.py" --verify-file "$INIT_FILE"
```

应输出 `FILE OK`。该命令只读文件字节，不加载模型。也可在 Linux 上运行 `sha256sum "$INIT_FILE"`。

| 核对对象 | 预期值 |
| --- | --- |
| 文件长度 | 8,045,023,527 字节 |
| 整个文件 SHA-256 | `6c5d0bf8cab42663039f7d0e79d8c322d9ee8450b5baa117841e6aec4e0b0839` |
| BF16 参数量 | 4,022,468,096，分布在 290 个张量中 |
| 训练器的第 0 步参数 SHA-256 | `fa1b15aa96e61bf2e3c8ed19ce20a7f585fe28fe4b87ec4d5cdef21afc94da20` |

文件摘要覆盖 PyTorch 的整个归档，包括序列化元数据。参数摘要只按模型顺序计算名称、形状、类型和张量字节。两者应各自匹配表中对应的一行。若重新调用 `torch.save`，文件摘要可能改变。

## 3. 在 H200 训练器中加载

训练代码位于同一仓库的 [codex/h200-offline 分支](https://github.com/lhn-zhng/ResRound/tree/codex/h200-offline)。将训练代码和本工具放在不同目录。已有训练代码的机器可以跳过下面这次克隆。

```bash
git clone --depth 1 --single-branch --branch codex/h200-offline \
  https://github.com/lhn-zhng/ResRound.git /shared/resround-h200
```

先按[数据说明](https://github.com/lhn-zhng/ResRound/blob/codex/h200-offline/examples/QWEN3_4B_40B_H200.md)准备 RefinedWeb 及原索引。以下为单机八卡的 50 步核对。所有新终端都要设置路径。两次训练分别使用新的输出目录，顺序执行。

```bash
cd /shared/resround-h200
export STEP0_DIR=/shared/qwen-step0
export INIT_FILE=/shared/qwen3-4b-step0.pt
export DATA_ROOT=/shared/qwen3-4b-refinedweb-40b
export NNODES=1 NODE_RANK=0 GPUS_PER_NODE=8
unset QII_VARIANT

export RECIPE=bf16 OUT=/shared/runs/bf16-check
bash examples/qwen3_100.sh quick
python3 "$STEP0_DIR/generate.py" --verify-run "$OUT"

export RECIPE=quartet_ii OUT=/shared/runs/qii-check
bash examples/qwen3_100.sh quick
python3 "$STEP0_DIR/generate.py" --verify-run "$OUT"
```

多机设置和 100 步测试见[训练验收说明](https://github.com/lhn-zhng/ResRound/blob/codex/h200-offline/examples/QWEN3_100.md)。`qwen3_100.sh` 会传入 `--reference-100 --init-file "$INIT_FILE"`。如果直接调用长训入口，从第 0 步启动时需要显式传入这两个参数。例如单机 BF16 从头开始 40B 训练时使用以下命令，确认所需算力和数据后再执行。

```bash
RECIPE=bf16 OUT=/shared/runs/bf16-40b MICRO_BATCH=3 RECOMPUTE=20 RESUME=0 \
  bash examples/qwen3_qii_4b_40b_h200.sh --reference-100 --init-file "$INIT_FILE"
```

## 4. 核对实际训练使用的初始权重

训练日志写入第 0 步的 `audit` 事件后，就能在另一终端运行以下命令，无需等到第 50 步。

```bash
python3 /shared/qwen-step0/generate.py --verify-run /shared/runs/bf16-check
python3 /shared/qwen-step0/generate.py --verify-run /shared/runs/qii-check
```

- BF16 和 Quartet II 均应显示 `PARAMETERS OK`，副本数应与任务的 world size 相同，摘要以 `fa1b15aa` 开头。程序读取 `metrics.jsonl` 中的 `start` 和 `audit`，检查初始化方式、副本数及完整参数摘要。训练器自身会在各副本间核对摘要。
- CHON 还需核对原始权重。Metis 对权重做 SVD，检查分解前的 `source_sha256`，成功时显示 `SOURCE OK (before SVD)`。
- 缺少第 0 步记录时，检查是否用了新输出目录和以上入口。断点续训的日志可能从非零步开始，此时应查原始任务的日志。
- 初始权重对齐后，训练 loss 仍会受量化和归约顺序影响。比较后续曲线时，在训练仓库中执行 `python -m h200.qwen_compare "$OUT" --steps 50`，使用同配方的基准。完整 100 步对照的覆盖范围见训练验收说明。

## 复现依据

CPU 程序按原 Blackwell 的 288,768 个逻辑线程和两个 TP 分片的随机数流重建 Philox4x32-10 采样顺序，按 GQA 和 SwiGLU 的原布局合并分片。为抵消 CPU 与 CUDA 数学函数的舍入差异，`replay.dat` 存储了 643,531 个位置的稀疏修正、各张量的摘要和 PyTorch 归档元数据。该文件只适用于这份模型和初始化。单独设置 seed 42 无法替代它。

原始长训保存了初始参数采样指纹及随机数状态。重新初始化时已在八个 rank 核对这些记录，并检查相同 TP 分片内的 DP 副本。这里的逐字节一致性指向这次经核对、合并后的归档。可查看 [TP2 复原记录](https://github.com/lhn-zhng/ResRound/blob/codex/h200-offline/h200/reference/qwen3_4b/tp2-proof.json)和[训练器参考摘要](https://github.com/lhn-zhng/ResRound/blob/codex/h200-offline/h200/reference/qwen3_4b/canonical.json)。

在 macOS arm64 和 Linux x86-64 上已分别验证完整文件摘要。可在本工具目录运行 `python3 -m unittest -v test_replay` 检查小样本、校正数据、错误日志和副本数检测。完整重建测试使用 `--check-only`。
