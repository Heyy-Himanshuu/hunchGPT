"""
Build the 16,384-token vocabulary from a slice of FineWeb-Edu.

    .venv/bin/python scripts/train_tokenizer.py                     # ~300M characters
    .venv/bin/python scripts/train_tokenizer.py --chars 20_000_000  # quick trial

Streams documents from HuggingFace (nothing is saved but the vocabulary), trains
on the first --chars characters, then checks the result on documents it never saw.
"""

import argparse
import time
from pathlib import Path

from datasets import load_dataset

from hunch.tokenizer import bpe

p = argparse.ArgumentParser()
p.add_argument("--chars", type=int, default=300_000_000, help="training text size")
p.add_argument("--vocab", type=int, default=16_384)
p.add_argument("--out", default="tokenizer/hunch16k.json")
args = p.parse_args()

docs = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT",
                         split="train", streaming=True))

t0 = time.time()
train_docs, n = [], 0
while n < args.chars:
    text = next(docs)["text"]
    train_docs.append(text)
    n += len(text)
held_out = [next(docs)["text"] for _ in range(2000)]
print(f"streamed {len(train_docs):,} docs ({n / 1e6:.0f}M chars) in {time.time() - t0:.0f}s")

t0 = time.time()
merges = bpe.train(train_docs, args.vocab, verbose=True)
print(f"trained in {(time.time() - t0) / 60:.1f} min")

tok = bpe.Tokenizer(merges)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
tok.save(args.out)

# ---- checks on text it never saw ---------------------------------------------------
fast = tok.fast()
sample = held_out[:200]
assert all(fast.encode_ordinary(d) == tok.encode(d) for d in sample), "fast != reference"
assert all(tok.decode(fast.encode_ordinary(d)) == d for d in held_out), "round trip failed"
n_bytes = sum(len(d.encode("utf-8")) for d in held_out)
n_tokens = sum(len(x) for x in fast.encode_ordinary_batch(held_out))
print(f"saved {args.out}: vocab {tok.vocab_size:,}")
print(f"held-out: {n_bytes / n_tokens:.2f} bytes per token  (higher = better compression)")
print("longest tokens:", sorted((tok.vocab[i] for i in range(256, 256 + len(merges))),
                                key=len)[-8:])

# The HuggingFace stream's background threads can hang the interpreter on exit once
# we stop reading early. Everything is saved and checked by now, so leave at once.
import os
os._exit(0)
