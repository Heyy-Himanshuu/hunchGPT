"""
Turn FineWeb-Edu into token files the training loop can read at full speed.

    python -m hunch.data.prepare --tokens 4_400_000_000 --out data/fineweb

Each document becomes  <|bos|> + its tokens. Tokens are written as uint16 (two bytes
each; our 16,384-token vocabulary fits easily) into shards of --shard-tokens tokens:

    data/fineweb/val_00000.bin      the first --val-tokens tokens, never trained on
    data/fineweb/train_00000.bin    ...
    data/fineweb/meta.json          what was written, so the loader can check it

Writing in shards means a crash loses one shard, not the whole job, and a rerun
skips shards that already exist.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hunch.tokenizer.bpe import Tokenizer


def doc_stream(name: str, subset: str):
    if name.endswith(".txt"):                       # a local file: one doc per paragraph
        for doc in Path(name).read_text().split("\n\n"):
            if doc.strip():
                yield doc
        return
    from datasets import load_dataset
    for row in load_dataset(name, name=subset, split="train", streaming=True):
        yield row["text"]


def batched(it, n):
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="tokenizer/hunch16k.json")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu", help="or a local .txt file")
    p.add_argument("--subset", default="sample-10BT")
    p.add_argument("--tokens", type=int, default=4_400_000_000, help="training tokens")
    p.add_argument("--val-tokens", type=int, default=20_000_000)
    p.add_argument("--shard-tokens", type=int, default=100_000_000)
    p.add_argument("--out", default="data/fineweb")
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()

    tok = Tokenizer.load(args.tokenizer)
    assert tok.vocab_size <= 2 ** 16, "uint16 cannot hold this vocabulary"
    enc, bos = tok.fast(), tok.bos
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # The plan: one val shard, then as many train shards as needed.
    plan = [("val", 0, args.val_tokens)]
    n_train = -(-args.tokens // args.shard_tokens)
    plan += [("train", i, min(args.shard_tokens, args.tokens - i * args.shard_tokens))
             for i in range(n_train)]

    docs = doc_stream(args.dataset, args.subset)
    buf = np.empty(0, dtype=np.uint16)
    t0, written = time.time(), 0
    for split, idx, size in plan:
        path = out / f"{split}_{idx:05d}.bin"
        # Fill the buffer to `size` tokens. Documents run across shard boundaries;
        # that is fine, every document still starts with <|bos|>.
        chunks = [buf]
        have = len(buf)
        for batch in batched(docs, 1024):
            for ids in enc.encode_ordinary_batch(batch, num_threads=args.threads):
                chunks.append(np.array([bos] + ids, dtype=np.uint16))
                have += len(ids) + 1
            if have >= size:
                break
        allt = np.concatenate(chunks)
        if len(allt) < size:
            raise SystemExit(f"dataset ran out after {written + len(allt):,} tokens")
        shard, buf = allt[:size], allt[size:]
        if not path.exists():                       # rerun-safe: never rewrite
            tmp = path.with_suffix(".tmp")
            shard.tofile(tmp)
            tmp.rename(path)
        written += size
        rate = written / (time.time() - t0)
        print(f"{path.name}  {size:>12,} tokens   total {written / 1e9:.2f}B   "
              f"{rate / 1e6:.1f}M tok/s   eta {(sum(s for *_, s in plan) - written) / rate / 60:.0f} min",
              flush=True)

    (out / "meta.json").write_text(json.dumps({
        "tokenizer": args.tokenizer, "vocab_size": tok.vocab_size, "bos": bos,
        "dtype": "uint16", "dataset": f"{args.dataset}/{args.subset}",
        "val_tokens": args.val_tokens, "train_tokens": args.tokens,
        "shards": [f"{s}_{i:05d}.bin" for s, i, _ in plan],
    }, indent=2))
    print("done")


if __name__ == "__main__":
    main()
