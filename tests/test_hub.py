"""Saving to the Hugging Face layout and loading back gives the same model."""

import torch

from hunch.hub import load, save
from hunch.model.config import Config
from hunch.model.gpt import GPT
from hunch.tokenizer import bpe


def test_round_trip(tmp_path):
    tok = bpe.Tokenizer(bpe.train(["hello world, numbers 12 345. " * 30], 300))
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=tok.vocab_size, width=64, context=32, layers=2, heads=4)).eval()
    save(model, tok, tmp_path, "chat")
    save(model, tok, tmp_path, "base")
    for variant in ("chat", "base"):
        back, tok2 = load(str(tmp_path), variant)
        x = torch.randint(0, tok.vocab_size, (1, 16))
        assert torch.equal(model(x)[0] if isinstance(model(x), tuple) else model(x),
                           back(x)[0] if isinstance(back(x), tuple) else back(x))
        assert tok2.encode("hello 12345") == tok.encode("hello 12345")
