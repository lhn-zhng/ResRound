"""Fetch pinned public sources and prepare uint32 streams for h200/train.py."""
import argparse
from contextlib import ExitStack
from hashlib import blake2b, sha256
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

OWT = "f3808c30e817981b845ec549c43e82bb467d8144"
WIKI = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
GPT2 = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
LLAMA = "01c7f73d771dfac7d292323805ebc428287df4f9"
LLAMA_MODEL_HASH = "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"
REFINEDWEB = "c735840575b629292b41da8dde11dcd523d4f91c"
JETMOE = "d8fd02ccf7911aa8148a63c7984ffd2e465b0352"
JETMOE_TOKENIZER_HASH = "fc4f0bd70b3709312d9d1d9e5ba674794b6bc5abc17429897a540f93882f25fc"
# Recovered from the original 7B index and verified against the first document of each shard.
LEGACY_WIKI_ORDER = (34, 35, 37, 25, 26, 27, 29, 30, 31, 33, 38, 39, 40, 21, 22, 28, 32,
                     36, 0, 1, 2, 3, 4, 5, 6, 7, 11, 8, 9, 10, 12, 13, 15, 14, 16, 17, 18, 19, 20, 23, 24)
LEGACY_7B_DOCS = 14_421_583
LEGACY_7B_BYTES = 63_118_734_528
LEGACY_7B_EDGES = "d80c9efff315c845ade7a3333ac4108283599656386e47e8b8ee67be1e15114e"
SPLITS = {"345m": (990, 10), "1p24b": (990, 10), "7b": (949, 50)}


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(f.name, path)


def refinedweb_shards():
    manifest = Path(__file__).with_name("refinedweb-shards.tsv")
    return {path: (int(size), checksum) for path, size, checksum in
            (line.split("\t") for line in manifest.read_text().splitlines())}


def files_for(recipe, shards):
    if recipe == "1p24b":
        return [("refinedweb", "tiiuae/falcon-refinedweb", REFINEDWEB, "dataset",
                 list(refinedweb_shards())[:shards]),
                ("tokenizer", "jetmoe/jetmoe-8b", JETMOE, "model", ["tokenizer.json"])]
    groups = [("owt", "Skylion007/openwebtext", OWT, "dataset",
               [f"subsets/urlsf_subset{i:02}.tar" for i in range(21)][:shards])]
    if recipe == "7b":
        groups.append(("wiki", "wikimedia/wikipedia", WIKI, "dataset",
                       [f"20231101.en/train-{i:05}-of-00041.parquet" for i in range(41)][:shards]))
        groups.append(("tokenizer", "meta-llama/Llama-2-7b-hf", LLAMA, "model", ["tokenizer.model"]))
    else:
        groups.append(("tokenizer", "openai-community/gpt2", GPT2, "model", ["tokenizer.json"]))
    return groups


def fetch(args):
    from huggingface_hub import hf_hub_download

    root = args.snapshot.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Keep the tokenizer separate per recipe so both snapshots can coexist.
    records = {}
    refined = refinedweb_shards() if args.recipe == "1p24b" else {}
    groups = files_for(args.recipe, args.shards_per_source)
    # Check tokenizer access before requesting any large dataset shard.
    for name, repo, rev, kind, names in sorted(groups, key=lambda group: group[0] != "tokenizer"):
        records[name] = []
        dest = root / (f"tokenizer-{args.recipe}" if name == "tokenizer" else name) / rev
        for filename in names:
            path = dest / filename
            local = name == "tokenizer" and args.local_tokenizer
            if local:
                if args.recipe != "7b":
                    raise ValueError("--local-tokenizer is for the licensed Llama 2 tokenizer.model")
                if digest(args.local_tokenizer) != LLAMA_MODEL_HASH:
                    raise ValueError("local Llama 2 tokenizer checksum differs from the archived run")
                dest.mkdir(parents=True, exist_ok=True)
                if not path.exists() or digest(path) != LLAMA_MODEL_HASH:
                    tmp = dest / "tokenizer.model.partial"
                    shutil.copyfile(args.local_tokenizer, tmp)
                    os.replace(tmp, path)
            else:
                hf_hub_download(repo_id=repo, repo_type=kind, revision=rev, filename=filename, local_dir=dest)
            checksum = digest(path)
            if name == "tokenizer" and args.recipe == "7b" and checksum != LLAMA_MODEL_HASH:
                raise ValueError("downloaded tokenizer checksum differs from the archived 7B tokenizer")
            if name == "refinedweb" and (path.stat().st_size, checksum) != refined[filename]:
                raise ValueError(f"RefinedWeb shard differs from published LFS hash: {filename}")
            if name == "tokenizer" and args.recipe == "1p24b" and checksum != JETMOE_TOKENIZER_HASH:
                raise ValueError("JetMoE tokenizer differs from the archived tokenizer")
            records[name].append({"source": name, "repo": repo, "revision": rev,
                            "path": str(path.relative_to(root)), "size": path.stat().st_size,
                            "sha256": checksum, "local_tokenizer": bool(local)})
    write_json(root / f"{args.recipe}.json", {"recipe": args.recipe, "shards_per_source": args.shards_per_source,
                                              "files": [row for name, *_ in groups for row in records[name]]})


def verified(root, row):
    path = (root / row["path"]).resolve()
    path.relative_to(root)
    if path.stat().st_size != row["size"] or digest(path) != row["sha256"]:
        raise ValueError(f"invalid snapshot file: {row['path']}")
    return path


def owt_docs(path):
    # Public builder at OWT normalizes blank lines and strips each document.
    with tarfile.open(path, "r|*") as outer:
        for shard in outer:
            if not shard.isfile() or not shard.name.endswith(".xz"):
                continue
            with outer.extractfile(shard) as packed, tarfile.open(fileobj=packed, mode="r|*") as inner:
                for member in inner:
                    if member.isfile() and member.name.endswith(".txt"):
                        with inner.extractfile(member) as doc:
                            yield re.sub(r"\n\n\n+", "\n\n", doc.read().decode("utf-8")).strip()


def parquet_docs(path, field):
    from pyarrow.parquet import ParquetFile
    with ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=128, columns=[field]):
            yield from batch.column(0).to_pylist()


def encoder(recipe, path, historical_7b=False):
    if recipe in ("345m", "1p24b"):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(path))
        if recipe == "1p24b":
            if tok.get_vocab_size() != 32000 or (tok.token_to_id("<s>"), tok.token_to_id("</s>")) != (1, 2):
                raise ValueError("expected JetMoE tokenizer vocabulary and special tokens")
            return lambda rows: [[1, *doc.ids, 2] for doc in tok.encode_batch(rows, add_special_tokens=False)]
        if tok.get_vocab_size() != 50257 or tok.token_to_id("<|endoftext|>") != 50256:
            raise ValueError("expected GPT-2 vocabulary and EOD")
        return lambda rows: [[*doc.ids, 50256] for doc in tok.encode_batch(rows, add_special_tokens=False)]
    import sentencepiece as sp
    tok = sp.SentencePieceProcessor(model_file=str(path))
    if (tok.vocab_size(), tok.bos_id(), tok.eos_id()) != (32000, 1, 2):
        raise ValueError("expected Llama 2 SentencePiece model")
    return lambda rows: tok.encode(rows, out_type=int, add_bos=True, add_eos=not historical_7b, num_threads=0)


def partition(document, recipe):
    # Identical text receives the same split even across corpora.
    bucket = int.from_bytes(blake2b(document.encode("utf-8"), digest_size=8).digest(), "little") % 1000
    train, val = SPLITS[recipe]
    return "train" if bucket < train else "val" if bucket < train + val else "test"


def public(args, write):
    base = args.snapshot.expanduser().resolve()
    path = base / f"{args.recipe}.json"
    manifest = json.loads(path.read_text())
    if manifest["recipe"] != args.recipe:
        raise ValueError("wrong manifest recipe")
    rows = manifest["files"]
    expected = [(name, repo, rev, filename) for name, repo, rev, _, names in
                files_for(args.recipe, manifest["shards_per_source"]) for filename in names]
    if [(row["source"], row["repo"], row["revision"], row["path"].split("/" + row["revision"] + "/")[-1])
        for row in rows] != expected:
        raise ValueError("manifest does not list the expected pinned sources")
    legacy = args.historical_7b
    if legacy and (args.recipe != "7b" or args.limit_per_source or
                   sum(row["source"] == "owt" for row in rows) != 21 or
                   sum(row["source"] == "wiki" for row in rows) != 41):
        raise ValueError("--historical-7b requires the full 7B snapshot and all documents")
    entries = [(row["source"], verified(base, row)) for row in rows]
    encode = encoder(args.recipe, entries[-1][1], legacy)
    train_end = round(LEGACY_7B_DOCS * 949 / 1000)
    val_end = round(LEGACY_7B_DOCS * 999 / 1000)
    doc_number = 0
    for source in ("owt", "wiki", "refinedweb"):
        paths = [p for name, p in entries if name == source]
        if legacy and source == "wiki":
            paths = [paths[index] for index in LEGACY_WIKI_ORDER]
        docs = itertools.chain.from_iterable((owt_docs(p) if source == "owt" else
                                              parquet_docs(p, "content" if source == "refinedweb" else "text"))
                                             for p in paths)
        docs = itertools.islice(docs, args.limit_per_source)
        while batch := list(itertools.islice(docs, 128)):
            for doc, ids in zip(batch, encode(batch)):
                if legacy:
                    split = "train" if doc_number < train_end else "val" if doc_number < val_end else "test"
                else:
                    split = partition(doc, args.recipe)
                write(split, ids)
                doc_number += 1
    return {"origin": "public-snapshot", "sources": manifest, "snapshot_manifest_sha256": digest(path),
            "documents_per_source_limit": args.limit_per_source,
            "historical_7b": legacy,
            "split": "contiguous recovered 7B document ranges" if legacy else "blake2b(utf8_document) mod 1000",
            "parts": [*SPLITS[args.recipe], 1000 - sum(SPLITS[args.recipe])],
            "boundaries": ("Llama 2: BOS only" if legacy else
                           "GPT-2: EOD; Llama 2 and JetMoE: BOS and EOS per document")}


def indexed(args, write):
    import numpy as np
    from megatron.core.datasets.indexed_dataset import IndexedDataset

    ds = IndexedDataset(str(args.prefix), multimodal=False, mmap=True)
    ix = ds.document_indices
    n_docs = len(ix) - 1
    n_train, n_val = SPLITS[args.recipe]
    train_end, val_end = round(n_docs * n_train / 1000), round(n_docs * (n_train + n_val) / 1000)
    # This is an export of raw documents, not a replay of Megatron sample/shuffle caches.
    for split, begin, end in (("train", 0, train_end), ("val", train_end, val_end), ("test", val_end, n_docs)):
        # The indexed format stores these sequences consecutively. Reading batches matters
        # for the full RefinedWeb corpus (nearly one billion documents).
        for doc in range(begin, end, 2048):
            next_doc = min(doc + 2048, end)
            first, stop = int(ix[doc]), int(ix[next_doc])
            n_tokens = int(np.sum(ds.sequence_lengths[first:stop], dtype=np.int64))
            if n_tokens:
                offset, _, _ = ds.index[first]
                last_offset, last_len, _ = ds.index[stop - 1]
                width = np.dtype(ds.index.dtype).itemsize
                if int(offset) + n_tokens * width != int(last_offset) + int(last_len) * width:
                    raise ValueError("input index has non-contiguous sequence pointers")
                tokens = ds.bin_reader.read(dtype=ds.index.dtype, count=n_tokens, offset=int(offset))
            else:
                tokens = np.empty(0, dtype=ds.index.dtype)
            write(split, tokens, next_doc - doc)
    return {"origin": "megatron-indexed", "bin_sha256": digest(Path(str(args.prefix) + ".bin")),
            "idx_sha256": digest(Path(str(args.prefix) + ".idx")), "documents": n_docs,
            "split": "contiguous document ranges", "cutoffs": [train_end, val_end],
            "boundaries": "original token ids, without retokenization, insertion, or deletion"}


def build(args):
    import numpy as np

    out = args.output.expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(dir=out.parent, prefix="." + out.name + "-"))
    vocab = 50257 if args.recipe == "345m" else 32000
    splits = ["train", "val", "test"] if args.recipe == "7b" else ["train", "val"]
    totals = {name: {"documents": 0, "tokens": 0} for name in splits}
    try:
        with ExitStack() as stack:
            handles = {name: stack.enter_context((temp / (name + ".bin")).open("wb")) for name in splits}

            def write(name, ids, n_documents=1):
                data = np.asarray(ids)
                if data.size and (data.min() < 0 or data.max() >= vocab):
                    raise ValueError(f"token outside of configured vocabulary for {args.recipe}")
                handles[name].write(data.astype("<u4", copy=False).tobytes())
                totals[name]["tokens"] += data.size
                totals[name]["documents"] += n_documents

            metadata = public(args, write) if args.action == "build" else indexed(args, write)
        for name in splits:
            p = temp / (name + ".bin")
            if name in ("train", "val") and totals[name]["tokens"] < 2:
                raise ValueError(f"insufficient tokens in {name} split; increase the source sample")
            totals[name]["sha256"] = digest(p)
        if metadata.get("historical_7b"):
            byte_count = sum(row["tokens"] * 4 for row in totals.values())
            doc_count = sum(row["documents"] for row in totals.values())
            with (temp / "train.bin").open("rb") as head, (temp / "test.bin").open("rb") as tail:
                tail.seek(-(4 << 20), 2)
                edges = sha256(head.read(4 << 20))
                edges.update(tail.read())
            metadata["archived_probe"] = {"bytes_match": byte_count == LEGACY_7B_BYTES,
                                          "documents_match": doc_count == LEGACY_7B_DOCS,
                                          "first_last_4MiB_match": edges.hexdigest() == LEGACY_7B_EDGES,
                                          "first_last_4MiB_sha256": edges.hexdigest()}
        write_json(temp / "manifest.json", {**metadata, "recipe": args.recipe, "tokenizer_vocab": vocab,
                                           "dtype": "<u4", "files": totals})
        temp.rename(out)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("positive integer expected")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="action", required=True)
    for action in ("fetch", "build", "export-indexed"):
        p = subs.add_parser(action)
        p.add_argument("--recipe", choices=SPLITS, required=True)
        if action != "export-indexed":
            p.add_argument("--snapshot", type=Path, required=True)
        if action == "fetch":
            p.add_argument("--shards-per-source", type=positive_int)
            p.add_argument("--local-tokenizer", type=Path, help="authorized Llama 2 tokenizer.model")
        else:
            p.add_argument("--output", type=Path, required=True)
            if action == "build":
                p.add_argument("--limit-per-source", type=positive_int)
                p.add_argument("--historical-7b", action="store_true",
                               help="full 7B candidate using recovered shard order, BOS-only and contiguous splits")
            else:
                p.add_argument("--prefix", type=Path, required=True)
    args = ap.parse_args()
    fetch(args) if args.action == "fetch" else build(args)


if __name__ == "__main__":
    main()
