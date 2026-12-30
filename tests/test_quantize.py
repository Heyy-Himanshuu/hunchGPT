"""Quantization: bounded error, exact 4-bit packing, smaller groups help, files load."""

import torch

from hunch.export import quantize as Q
from hunch.model.config import TINY
from hunch.model.gpt import GPT


def test_error_is_at_most_half_a_step():
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    for bits in (8, 4):
        p = Q.quantize(w, bits, group=16)
        step = p["scale"].float().repeat_interleave(16, dim=1)
        assert ((Q.dequantize(p) - w).abs() <= step / 2 + 1e-3).all()


def test_int4_packing_is_exact():
    q = torch.randint(-7, 8, (4, 8)).float()
    p = Q.quantize(q, 4, group=8)                     # values already on the grid when max is 7
    rows_with_max7 = q.abs().amax(1) == 7
    assert torch.equal(Q.dequantize(p)[rows_with_max7].round(), q[rows_with_max7])
    assert p["q"].dtype == torch.uint8 and p["q"].shape == (4, 4)   # two per byte


def test_smaller_groups_mean_less_error():
    torch.manual_seed(0)
    w = torch.randn(32, 256)
    w[:, 0] = 20.0                                    # an outlier spoils its whole group
    err = {g: (Q.dequantize(Q.quantize(w, 4, g)) - w).abs().mean().item() for g in (256, 32)}
    assert err[32] < err[256] / 2


def test_quantized_file_loads_and_stays_close(tmp_path):
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    for p in model.parameters():
        p.data.normal_(0, 0.05)
    ckpt = tmp_path / "m.pt"
    torch.save({"step": 1, "model": model.state_dict(), "config": {"model": "tiny"}}, ckpt)
    x = torch.randint(0, 300, (1, 16))
    want = model(x).softmax(-1)
    for bits, tol in ((8, 0.02), (4, 0.15)):
        out = tmp_path / f"q{bits}.pt"
        state = torch.load(ckpt, weights_only=False)
        torch.save({"step": 1, "config": state["config"],
                    "quant": Q.quantize_state(state["model"], bits, 64)}, out)
        got = GPT.from_checkpoint(out)(x).softmax(-1)
        assert (got - want).abs().sum(-1).max() < tol          # total variation of the guesses
        assert out.stat().st_size < ckpt.stat().st_size / (3 if bits == 8 else 5)
