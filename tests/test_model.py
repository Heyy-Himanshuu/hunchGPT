"""The model has the planned size, cannot see the future, starts sane, and can learn."""

import math

import torch

from hunch.model.config import HUNCH_218M, TINY, Config
from hunch.model.gpt import GPT


def test_parameter_count_matches_plan():
    with torch.device("meta"):                       # build without allocating memory
        model = GPT(HUNCH_218M)
    assert model.num_params() == 218_139_648


def test_shapes():
    torch.manual_seed(0)
    model = GPT(TINY)
    idx = torch.randint(0, TINY.vocab_size, (2, 32))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 32, TINY.vocab_size)
    assert logits.abs().max() <= TINY.softcap
    assert loss.ndim == 0


def test_causal_no_peeking():
    """Changing token 20 must not change any prediction at positions before 20."""
    torch.manual_seed(0)
    model = GPT(TINY)
    for p in model.parameters():                     # undo zero-init so attention matters
        torch.nn.init.normal_(p, std=0.05)
    a = torch.randint(0, TINY.vocab_size, (1, 32))
    b = a.clone()
    b[0, 20] = (b[0, 20] + 1) % TINY.vocab_size
    la, lb = model(a), model(b)
    assert torch.allclose(la[0, :20], lb[0, :20], atol=1e-5)
    assert not torch.allclose(la[0, 20:], lb[0, 20:], atol=1e-5)


def test_initial_loss_is_near_uniform():
    """A fresh model should be unsure: loss close to log(vocab), not confidently wrong."""
    torch.manual_seed(0)
    model = GPT(TINY)
    idx = torch.randint(0, TINY.vocab_size, (4, 64))
    _, loss = model(idx, torch.randint(0, TINY.vocab_size, (4, 64)))
    assert abs(loss.item() - math.log(TINY.vocab_size)) < 0.5


def test_memorises_one_batch():
    """The one-minute test that catches a broken model or training step."""
    torch.manual_seed(0)
    cfg = Config(vocab_size=512, width=64, context=32, layers=2, heads=2)
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (4, 32))
    y = torch.randint(0, cfg.vocab_size, (4, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, loss.item()


def test_generate():
    torch.manual_seed(0)
    model = GPT(TINY)
    out = model.generate(torch.zeros(1, 5, dtype=torch.long), max_new=10, top_k=20)
    assert out.shape == (1, 15)
