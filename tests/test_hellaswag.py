"""HellaSwag scoring: masks cover exactly the ending, and the least surprising ending wins."""

import json
from types import SimpleNamespace

import torch

from hunch.eval import hellaswag as H
from hunch.model.config import Config
from hunch.model.gpt import GPT
from hunch.tokenizer import bpe


def test_render_masks_only_the_ending():
    tokens, mask = H.render([10, 11, 12], [[1, 2], [3], [4, 5, 6], [7]], bos=0)
    assert tokens.shape == (4, 7)
    assert tokens[2].tolist() == [0, 10, 11, 12, 4, 5, 6]
    assert tokens[1].tolist() == [0, 10, 11, 12, 3, 0, 0]          # right-padded
    targets = tokens[:, 1:]
    assert targets[0][mask[0]].tolist() == [1, 2]
    assert targets[1][mask[1]].tolist() == [3]
    assert targets[2][mask[2]].tolist() == [4, 5, 6]


class Loves7(torch.nn.Module):
    """A fake model that always expects token 7 next."""
    cfg = SimpleNamespace(context=1024)

    def forward(self, idx):
        logits = torch.zeros(*idx.shape, 16)
        logits[..., 7] = 5.0
        return logits


def test_least_surprising_ending_wins():
    tokens, mask = H.render([1, 2], [[3, 4], [7, 7], [5], [7, 9, 9]], bos=0)
    total, mean = H.score(Loves7(), tokens, mask)
    assert total == 1 and mean == 1


def test_total_vs_mean_differ_on_length():
    # ending 0: one surprising token; ending 1: one expected + three surprising.
    tokens, mask = H.render([1], [[3], [7, 3, 3, 3], [4, 4], [5, 5]], bos=0)
    total, mean = H.score(Loves7(), tokens, mask)
    assert total == 0                 # shortest has the smallest total loss
    assert mean == 1                  # but per token, the one containing a 7 is better


def test_evaluate_end_to_end(tmp_path):
    text = "The man climbs the ladder. He fixes the roof and comes down safely. " * 50
    tok = bpe.Tokenizer(bpe.train([text], 400))
    cfg = Config(vocab_size=tok.vocab_size, width=32, context=64, layers=1, heads=2)
    model = GPT(cfg).eval()
    path = tmp_path / "val.jsonl"
    with open(path, "w") as f:
        for i in range(5):
            f.write(json.dumps({"ctx": "The man climbs the ladder.",
                                "endings": ["He fixes the roof.", "A cat.", "Blue.", "No."],
                                "label": i % 4}) + "\n")
    res = H.evaluate(model, tok, path, "cpu", verbose=False)
    assert res["n"] == 5 and 0 <= res["acc"] <= 1 and 0 <= res["acc_norm"] <= 1
