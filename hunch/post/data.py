"""
Conversations for fine-tuning: tokenize once, then feed fixed-shape batches.

    python -m hunch.post.data --dataset HuggingFaceTB/smol-smoltalk --out data/smoltalk
    python -m hunch.post.data --dataset my_chats.jsonl --out data/mychats   # local file

A local .jsonl file has one conversation per line: {"messages": [{"role", "content"}, ...]}.

On disk, per split: <split>.ids.bin (uint16 tokens of every conversation, back to back),
<split>.mask.bin (uint8, 1 = assistant token to learn) and <split>.offsets.npy (where
each conversation starts and ends).

Unlike pre-training, a row is one whole conversation, not a random window: a reply
cut away from its question teaches nothing. Rows are padded to the full context so
every batch has the same shape; padding is never scored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hunch.post.chat import render


def conversations(dataset: str, split: str):
    if dataset.endswith(".jsonl"):
        with open(dataset) as f:
            for line in f:
                yield json.loads(line)["messages"]
    else:
        from datasets import load_dataset
        for ex in load_dataset(dataset, split=split, streaming=True):
            yield ex["messages"]


def encode_conv(conv, tokenizer, context: int, enc=None):
    """(ids, mask) cut to context + 1 tokens, or None if the conversation is malformed
    or has nothing left to learn after cutting."""
    try:
        ids, mask = render(conv, tokenizer, encode=enc or tokenizer.fast().encode_ordinary)
    except AssertionError:                              # odd roles or ordering
        return None
    ids, mask = ids[: context + 1], mask[: context + 1]
    return (ids, mask) if sum(mask[1:]) else None


class SplitWriter:
    """Appends encoded conversations to <split>.ids.bin / .mask.bin / .offsets.npy."""

    def __init__(self, out: Path, split: str):
        self.out, self.split = Path(out), split
        self.ids_f = open(self.out / f"{split}.ids.bin", "wb")
        self.mask_f = open(self.out / f"{split}.mask.bin", "wb")
        self.offsets, self.pos, self.n_learn = [0], 0, 0

    def add(self, ids, mask):
        self.ids_f.write(np.asarray(ids, dtype=np.uint16).tobytes())
        self.mask_f.write(np.asarray(mask, dtype=np.uint8).tobytes())
        self.pos += len(ids)
        self.offsets.append(self.pos)
        self.n_learn += sum(mask)

    def close(self) -> dict:
        self.ids_f.close()
        self.mask_f.close()
        np.save(self.out / f"{self.split}.offsets.npy", np.asarray(self.offsets, dtype=np.int64))
        return {"conversations": len(self.offsets) - 1, "tokens": self.pos,
                "learned_tokens": self.n_learn}


def write_split(convs, tokenizer, out: Path, split: str, context: int) -> dict:
    enc = tokenizer.fast().encode_ordinary             # special-token text stays plain text
    w, skipped = SplitWriter(out, split), 0
    for conv in convs:
        r = encode_conv(conv, tokenizer, context, enc)
        if r is None:
            skipped += 1
        else:
            w.add(*r)
    return w.close() | {"skipped": skipped}


class ChatLoader:
    """Batches of whole conversations, shape (batch, context), shuffled each epoch."""

    def __init__(self, data_dir, split: str, batch: int, context: int,
                 device: str = "cpu", seed: int = 0):
        d = Path(data_dir)
        self.ids = np.memmap(d / f"{split}.ids.bin", dtype=np.uint16, mode="r")
        self.mask = np.memmap(d / f"{split}.mask.bin", dtype=np.uint8, mode="r")
        self.offsets = np.load(d / f"{split}.offsets.npy")
        self.batch, self.context, self.device = batch, context, device
        self.rng = np.random.default_rng(seed)
        self.order, self.pos, self.epoch = self.rng.permutation(len(self)), 0, 0

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = self.batch, self.context
        x = np.zeros((B, T), dtype=np.int64)
        y = np.full((B, T), -100, dtype=np.int64)
        for r in range(B):
            if self.pos == len(self.order):             # epoch done: reshuffle
                self.order, self.pos = self.rng.permutation(len(self)), 0
                self.epoch += 1
            i = self.order[self.pos]
            self.pos += 1
            a, b = self.offsets[i], min(self.offsets[i + 1], self.offsets[i] + T + 1)
            ids = self.ids[a:b].astype(np.int64)
            learn = self.mask[a + 1:b].astype(bool)
            n = len(ids) - 1
            x[r, :n] = ids[:-1]
            y[r, :n] = np.where(learn, ids[1:], -100)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.device.startswith("cuda"):
            return (x.pin_memory().to(self.device, non_blocking=True),
                    y.pin_memory().to(self.device, non_blocking=True))
        return x.to(self.device), y.to(self.device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="HuggingFaceTB/smol-smoltalk")
    p.add_argument("--train-split", default="train")
    p.add_argument("--val-split", default="test")
    p.add_argument("--val-file", default=None, help="local .jsonl for validation")
    p.add_argument("--tokenizer", default="tokenizer/hunch16k.json")
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--out", default="data/smoltalk")
    a = p.parse_args()

    from hunch.tokenizer.bpe import Tokenizer
    tok = Tokenizer.load(a.tokenizer)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"dataset": a.dataset, "tokenizer": a.tokenizer, "context": a.context}
    for split, src in (("train", conversations(a.dataset, a.train_split)),
                       ("val", conversations(a.val_file or a.dataset, a.val_split))):
        meta[split] = write_split(src, tok, out, split, a.context)
        print(split, meta[split], flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    import os
    os._exit(0)                     # the Hugging Face stream can hang on exit


if __name__ == "__main__":
    main()
