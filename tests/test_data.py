"""Data pipeline: shards are written exactly as planned, and the loader reads them back correctly."""

import json
import sys

import numpy as np
import torch

from hunch.data import loader, prepare
from hunch.tokenizer import bpe

DOCS = [f"Document number {i}. The quick brown fox jumps over the lazy dog. " * (1 + i % 7)
        for i in range(3000)]


def run_prepare(tmp_path, monkeypatch):
    tok = bpe.Tokenizer(bpe.train(DOCS[:200], 600))
    tok.save(tmp_path / "tok.json")
    monkeypatch.setattr(prepare, "doc_stream", lambda *a: iter(DOCS))
    monkeypatch.setattr(sys, "argv", ["prepare", "--tokenizer", str(tmp_path / "tok.json"),
                                      "--tokens", "25000", "--val-tokens", "3000",
                                      "--shard-tokens", "10000", "--out", str(tmp_path / "d"),
                                      "--threads", "2"])
    prepare.main()
    return tok, tmp_path / "d"


def test_prepare_writes_planned_shards(tmp_path, monkeypatch):
    tok, d = run_prepare(tmp_path, monkeypatch)
    meta = json.loads((d / "meta.json").read_text())
    assert meta["shards"] == ["val_00000.bin", "train_00000.bin", "train_00001.bin", "train_00002.bin"]
    sizes = [len(np.fromfile(d / s, dtype=np.uint16)) for s in meta["shards"]]
    assert sizes == [3000, 10000, 10000, 5000]

    # the stream, re-joined, is exactly bos + doc + bos + doc ...
    allt = np.concatenate([np.fromfile(d / s, dtype=np.uint16) for s in meta["shards"]])
    expected = []
    for doc in DOCS:
        expected += [tok.bos] + tok.encode(doc)
        if len(expected) >= len(allt):
            break
    assert allt.tolist() == expected[:len(allt)]
    assert allt[0] == tok.bos


def test_loader_shapes_and_shift(tmp_path, monkeypatch):
    _, d = run_prepare(tmp_path, monkeypatch)
    ld = loader.TokenLoader(d, "train", batch=4, context=64)
    assert ld.tokens == 25000
    x, y = ld.next()
    assert x.shape == y.shape == (4, 64) and x.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1])          # target is input shifted by one


def test_loader_resume_is_identical(tmp_path, monkeypatch):
    _, d = run_prepare(tmp_path, monkeypatch)
    a = loader.TokenLoader(d, "train", batch=2, context=16, seed=3)
    a.next()
    saved = a.state()
    want = a.next()[0]
    b = loader.TokenLoader(d, "train", batch=2, context=16, seed=99)
    b.load_state(saved)
    assert torch.equal(b.next()[0], want)
