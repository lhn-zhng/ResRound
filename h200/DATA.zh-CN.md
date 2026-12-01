# 公司内网训练数据交接

训练入口读取 `--data DATA_DIR`，其中 `train.bin`、`val.bin` 均为**小端无符号 32 位 token 流**。数据放在能被全部节点以相同路径读取的目录。以同一个目录和种子运行各方法。模型从零初始化只需要语料和 tokenizer，分词只在准备数据时执行。

## 数据来源与已核实的历史记录

| 训练规模 | 语料与分词器 | 可复核的记录 |
|---|---|---|
| GPT-2 345M | 英文 OpenWebText，GPT-2 BPE，50,257 个真实词项 | 源机的 Hugging Face 下载元数据记录 OpenWebText revision 为 `f3808c30e817981b845ec549c43e82bb467d8144`。原索引有 8,013,769 篇，数据使用 uint16。抽查的前五篇均以 EOD 50256 结尾。模型可以将词表补齐到 50,304，数据里的 ID 均应小于 50,257。 |
| Llama 1.24B | Falcon RefinedWeb，JetMoE tokenizer，32,000 词 | 原始 5,534 个 Parquet 分片、968,637,114 篇文档；抽查首五篇、中间一篇和末篇的旧索引，均以 BOS 1 开头、EOS 2 结尾。原论文 25B tokens 为在此数据上的训练预算。 |
| Llama-2 架构 7B | 英文 Wikipedia + OpenWebText，Llama 2 SentencePiece，32,000 词 | 旧索引有 14,421,583 篇，数据使用 int32。OpenWebText 前 256 篇从公开快照解包后与原机 JSON 文本逐篇匹配，按 Llama 2 只加 BOS 1 分词后也与旧索引逐 token 匹配。文档总数等于 OpenWebText 8,013,769 加 Wiki 20231101.en 6,407,814。Wiki 部分已从旧索引恢复分片顺序，抽查 41 个分片各自首篇与 5 个片内样本，46/46 全文 token 匹配。 |

工具固定使用的公开版本如下。选择 20231101.en 可复用源机的 Wiki 修订和 41 个英文分片。

- [OpenWebText 原始快照与数据卡](https://huggingface.co/datasets/Skylion007/openwebtext/tree/f3808c30e817981b845ec549c43e82bb467d8144) 包含 21 个 tar，每个 tar 内还有压缩的文档包。工具按该 revision 原始读取脚本的规则处理文档中的空行。
- [Wikimedia Wikipedia 英文分片](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en)提供文章正文。准备公开重建时同时保留[该版数据卡](https://huggingface.co/datasets/wikimedia/wikipedia/blob/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/README.md)作为来源与归属记录。
- [Falcon RefinedWeb](https://huggingface.co/datasets/tiiuae/falcon-refinedweb/tree/c735840575b629292b41da8dde11dcd523d4f91c) 固定读取 `content` 列。源机下载元数据与此 revision 相符；仓库内的 `h200/data/refinedweb-shards.tsv` 记录全部 5,534 个原始分片的文件名、字节数和上游 SHA-256。完整下载约 **1.68 TB**。[JetMoE tokenizer](https://huggingface.co/jetmoe/jetmoe-8b/tree/d8fd02ccf7911aa8148a63c7984ffd2e465b0352) 只取 `tokenizer.json`，与论文留档的 SHA-256 一致。
- [GPT-2 tokenizer](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e)只取 `tokenizer.json`。[Meta Llama 2 tokenizer](https://huggingface.co/meta-llama/Llama-2-7b-hf/tree/01c7f73d771dfac7d292323805ebc428287df4f9) 只取 `tokenizer.model`，可用已有使用权限的本地文件，也可在有权访问该模型库的联网账号下获取。历史 tokenizer 的 SHA-256 为 `9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347`，工具会校验。

## 路线一：可获得原始索引时优先导出

在能访问原始数据的一台机器，从仓库根目录运行，使用本仓库 Megatron 官方 IndexedDataset reader。将路径指向自己的索引前缀（去掉 .idx/.bin）。

```bash
python -m h200.data.prepare export-indexed --recipe 7b \
  --prefix /data/original/enwiki_openwebtext/merged --output /staging/7b-original
python -m h200.data.prepare export-indexed --recipe 345m \
  --prefix /data/original/gpt2/bpe_openwebtext_text_document --output /staging/345m-original
python -m h200.data.prepare export-indexed --recipe 1p24b \
  --prefix /data/original/jetmoe_refinedweb_content_document --output /staging/1p24b-original
```

7B 历史记录的 `.idx` 大小为 288,431,702 字节，完整 SHA-256 为 `4e14f944044dc2bb7ece25ccc5f9a9eade3c85f89a31d75d8150a0fc1408765b`。`.bin` 大小为 63,118,734,528 字节，旧实验只留下首尾摘要。导出工具读取索引里的 dtype、指针、长度和文档边界，计算当前两个输入文件的完整 SHA-256，保留原文档内的 token 及原文档之间的顺序。直接拷贝 `.bin` 到这个训练入口可能导致 dtype 或分词边界错误。

导出按原文档的连续区间划分。345M 和 1.24B 使用 990/10/0，7B 使用 949/50/1，7B 会额外保留 test.bin。原 Megatron 的 document/sample/shuffle 索引还经过采样和重排；H200 入口使用自己的窗口采样。要重放历史样本顺序，需要在旧 Megatron 中连同三组索引、分词器、种子和原序列长度一起运行。当前 H200 结果应与同次新跑的基线配对。

## 路线二：联网下载公开快照，再断网分词

先安装环境中的 huggingface-hub、numpy、tokenizers、sentencepiece、pyarrow。在联网机器从仓库根执行，以下目录均可替换。fetch 可以重复执行，Hugging Face 缓存会复用已下载的分片。每个 recipe 生成一份包含 revision、文件大小及完整 SHA-256 的快照清单。

```bash
python -m h200.data.prepare fetch --recipe 345m --snapshot /staging/raw
python -m h200.data.prepare fetch --recipe 7b --snapshot /staging/raw \
  --local-tokenizer /authorized/tokenizer.model
```

若已有 Meta 模型库访问权，可在联网机完成 Hub 登录后省略 `--local-tokenizer`。历史 7B 用的是 Llama 2 SentencePiece，不能用 Llama 3 或 GPT-2 分词器替代。可先用 `--shards-per-source 1` 建单分片快照做小规模演练，之后不带此参数重新 fetch 生成完整清单。

在外部中转机提前分词可减少内网依赖。如果已有快照，也可以将其复制到内网后离线执行同一命令。

```bash
HF_HUB_OFFLINE=1 python -m h200.data.prepare build --recipe 345m \
  --snapshot /staging/raw --output /staging/345m-public
HF_HUB_OFFLINE=1 python -m h200.data.prepare build --recipe 7b \
  --snapshot /staging/raw --output /staging/7b-public
```

小规模验收可在 build 命令后加 `--limit-per-source 4096` 并换一个输出目录。构建会验证快照文件，按顺序写出每个 split 的 token 数、文档数、字节流摘要和来源清单。完整数据量较大，存储预算须同时容纳未压缩的 uint32 流、下载快照及旧索引（如使用）。7B 旧索引的 token 流约 63.1 GB，345M 的 uint16 旧索引导出后约 36.2 GB。第一次 build 应统一在一台机器执行。输出目录必须是新目录，完成后再交给训练进程读取。

公开重建版对 GPT-2 每篇追加 EOD 50256，对 Llama 2 和 JetMoE 每篇添加 BOS 1 与 EOS 2。对选定语料的每篇文档处理一次，按正文 BLAKE2b 哈希确定 split（990/10/0 或 949/50/1），相同正文落入同一 split。该规则、Wiki 的遍历顺序和 7B 的 EOS 策略可能与旧索引产生不同样本。每张实验表标注 public rebuild 或 original indexed，并保留每次的 manifest。模型词表 padding 不写进 token 流。

### 7B 公开重建时尽量贴近原论文语料

若目标是复现旧语料，已知顺序为前 8,013,769 篇 OpenWebText，再接 41 个 Wiki 分片。第一个 Wiki 分片编号为 34；工具固定了经抽样验证的完整分片顺序。用完备快照执行以下命令。它按历史抽检结果只加 BOS 1，按连续文档编号以 949/50/1 切分。

```bash
HF_HUB_OFFLINE=1 python -m h200.data.prepare build --recipe 7b --historical-7b \
  --snapshot /staging/raw --output /staging/7b-public-historical
```

完成后查看 `manifest.json` 的 `archived_probe`。三个布尔字段分别核验 63,118,734,528 字节、14,421,583 篇文档和首尾各 4 MiB 的联合 SHA-256。上述抽样及指纹没有覆盖整个历史大型文件，仍以原始索引导出和同期基线为准。若三项中有一项为假，应将本轮标作公开候选重建，并在实验记录中登记差异。

### 1.24B 的数据量与小规模演练

先选一片验证下载、分词和训练。以下命令产生的目录标记为 `sample`，其数据范围只有 1/5534 个文件。正式训练时，根据实验设计确定文件清单；想用原语料全集则移除 `--shards-per-source`，生成新 manifest 并另选输出目录。全量旧索引包含 642,756,728,029 个 token，转成 uint32 流约 **2.57 TB**。只计划训练 25B tokens 时，仍需明确是从全集取样还是在子集上循环，并在所有方法间使用同一份数据。

```bash
python -m h200.data.prepare fetch --recipe 1p24b --snapshot /staging/refinedweb-sample \
  --shards-per-source 1
HF_HUB_OFFLINE=1 python -m h200.data.prepare build --recipe 1p24b \
  --snapshot /staging/refinedweb-sample --output /staging/1p24b-sample
```

## 跨跳板机核验

若已在外部完成分词，只需将输出目录（含 manifest）传到内网，不必重复传全部原始语料。以下脚本应在公司侧执行一次，以输出目录为第一个参数。

```bash
python - /shared/data/7b-original <<'PY'
from pathlib import Path
import hashlib, json, sys
root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
for name, row in manifest["files"].items():
    path = root / (name + ".bin")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    if path.stat().st_size != 4 * row["tokens"] or h.hexdigest() != row["sha256"]:
        raise SystemExit(f"checksum mismatch: {name}")
    print(name, row["documents"], row["tokens"], h.hexdigest())
PY
```

训练时传 `--data /shared/data/7b-original` 或相应的 public 输出目录。内网接手人应在运行清单里保存代码提交号、manifest、数据路径、序列长度及 seed。数据资产和 tokenizer 保存在双方可用的数据目录，代码分支只保存获取及转换方法。
