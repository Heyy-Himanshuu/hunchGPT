"""DPO: loss maths, aligned pairs, skipped ties, and a preference that actually flips."""

import json
import math

import torch

from hunch.model.config import TINY
from hunch.model.gpt import GPT
from hunch.post import chat, dpo
from hunch.post.data import write_split
from hunch.post.sft import finetune, parse_args as sft_args
from hunch.tokenizer import bpe

TEXT = "What is two plus two? Four. Five. What colour is the sky? Blue. Green. " * 40
TOK = bpe.Tokenizer(bpe.train([TEXT], 400))
Q = {"role": "user", "content": "What is two plus two?"}
GOOD = [Q, {"role": "assistant", "content": "Four."}]
BAD = [Q, {"role": "assistant", "content": "Five."}]


def test_loss_is_log2_when_nothing_has_changed():
    lp = torch.tensor([-5.0, -7.0])
    loss, acc, margin, rc, rr = dpo.dpo_loss(lp, lp + 1, lp, lp + 1, beta=0.1)
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-6)
    assert margin.item() == 0 and acc.item() == 0


def test_loss_falls_when_chosen_gains():
    ref_c, ref_r = torch.tensor([-5.0]), torch.tensor([-5.0])
    loss_up, acc, *_ = dpo.dpo_loss(ref_c + 2, ref_r, ref_c, ref_r, beta=0.1)
    assert loss_up.item() < math.log(2) and acc.item() == 1


def test_seq_logps_sums_only_scored_tokens():
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    x = torch.randint(0, 300, (2, 8))
    y = torch.randint(0, 300, (2, 8))
    y[:, :5] = -100
    got = dpo.seq_logps(model, x, y)
    lp = torch.log_softmax(model(x).float(), -1)
    want = torch.stack([sum(lp[b, t, y[b, t]] for t in range(5, 8)) for b in range(2)])
    assert torch.allclose(got, want, atol=1e-4)


def test_pairs_stay_aligned_and_ties_are_skipped(tmp_path):
    other_q = {"role": "user", "content": "What colour is the sky?"}
    src = [(GOOD, BAD, 9.0, 3.0),
           ([other_q, {"role": "assistant", "content": "Blue."}],
            [other_q, {"role": "assistant", "content": "Green."}], 8.0, 2.0),
           (GOOD, BAD, 5.0, 5.0)]                        # a tie: skipped
    stats = dpo.write_pairs(iter(src), TOK, tmp_path, "train", context=64)
    assert stats["pairs"] == 2 and stats["skipped_ties"] == 1
    loader = dpo.PairLoader(tmp_path, "train", batch=2, context=64, seed=3)
    x, y = loader.next()
    start = TOK.special["<|assistant_start|>"]
    for i in range(2):                 # row i (chosen) and row 2+i (rejected): same prompt
        k = x[i].tolist().index(start)
        assert x[2 + i].tolist().index(start) == k
        assert torch.equal(x[i, :k], x[2 + i, :k])         # identical question
        assert not torch.equal(x[i, k:k + 4], x[2 + i, k:k + 4])   # different replies


def test_dpo_flips_a_preference(tmp_path, monkeypatch):
    """SFT a tiny model on 'Four.' and 'Five.' equally, then DPO towards 'Four.'."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    torch.save({"step": 0, "model": GPT(TINY).state_dict(), "config": {"model": "tiny"}}, "base.pt")
    write_split([GOOD, BAD] * 32, TOK, tmp_path, "train", 256)
    write_split([GOOD, BAD], TOK, tmp_path, "val", 256)
    finetune(sft_args(["--init", "base.pt", "--data", ".", "--out", "sft", "--micro_batch", "8",
                       "--steps", "60", "--lr_frac", "1.0", "--device", "cpu",
                       "--eval_every", "1000", "--sample_every", "1000", "--log_every", "1000"]))

    with open("prefs.jsonl", "w") as f:
        for _ in range(32):
            f.write(json.dumps({"chosen": GOOD, "rejected": BAD,
                                "score_chosen": 9, "score_rejected": 2}) + "\n")
    for split in ("train", "val"):
        dpo.write_pairs(dpo.pairs("prefs.jsonl", split), TOK, tmp_path, split, 256)
    res = dpo.train(dpo.parse_args([
        "--init", "sft/sft.pt", "--data", ".", "--out", "dpo", "--micro_batch", "4",
        "--accum", "1", "--steps", "30", "--lr_frac", "0.5", "--device", "cpu",
        "--eval_every", "1000", "--sample_every", "1000", "--log_every", "1000"]))
    log = [json.loads(l) for l in open("dpo/log.jsonl")]
    assert log[0]["val_loss"] > 0.69 and log[-1]["val_acc"] == 1.0
    assert log[-1]["val_loss"] < log[0]["val_loss"]
    model = GPT.from_checkpoint(res["path"])
    assert chat.reply(model, TOK, [Q], temperature=0) == "Four."
