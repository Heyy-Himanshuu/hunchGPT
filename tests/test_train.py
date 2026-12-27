"""Training loop: schedule, Muon, loss falls, and resuming is exact."""

import json

import pytest
import torch

from hunch.train import train as T
from hunch.train.muon import orthogonalise
from hunch.train.schedule import wsd
from tests.test_data import run_prepare


def test_wsd_shape():
    total, warm = 100, 10
    m = [wsd(s, total, warm) for s in range(total)]
    assert m[0] == pytest.approx(0.1) and m[9] == 1.0          # warmup ramps up
    assert all(x == 1.0 for x in m[10:80])                     # stable
    assert m[80] == 1.0 and m[99] < 0.06                       # decays to ~0
    assert all(a >= b for a, b in zip(m[80:], m[81:]))         # monotonic decay


def test_muon_orthogonalises():
    torch.manual_seed(0)
    G = torch.randn(64, 256) * torch.logspace(-2, 2, 256)      # badly conditioned
    s = torch.linalg.svdvals(orthogonalise(G))
    assert s.min() > 0.5 and s.max() < 1.3                     # every direction ~equal strength


def small_cfg(tmp_path, data, **kw):
    base = dict(model="tiny", data=str(data), out=str(tmp_path / "run"),
                tokenizer=str(tmp_path / "tok.json"), micro_batch=2, tokens_per_step=1024,
                steps=40, warmup=5, log_every=5, eval_every=20, eval_batches=2,
                sample_every=1000, ckpt_every=1000, device="cpu", compile=False)
    base.update(kw)
    return T.TrainConfig(**base)


def test_loss_falls(tmp_path, monkeypatch):
    _, data = run_prepare(tmp_path, monkeypatch)
    T.train(small_cfg(tmp_path, data, steps=60))
    log = [json.loads(l) for l in open(tmp_path / "run" / "log.jsonl")]
    losses = [r["loss"] for r in log if "loss" in r]
    assert losses[-1] < losses[0] - 2, losses
    assert any("val_loss" in r for r in log)


def test_resume_is_exact(tmp_path, monkeypatch):
    """20 steps straight == 10 steps, stop, resume, 10 more."""
    _, data = run_prepare(tmp_path, monkeypatch)
    a = T.train(small_cfg(tmp_path, data, out=str(tmp_path / "a"), steps=20))["model"]
    T.train(small_cfg(tmp_path, data, out=str(tmp_path / "b"), steps=10, ckpt_every=10,
                      decay_frac=0.0))
    # the second half must use the same schedule as run a: resume with total 20
    b = T.train(small_cfg(tmp_path, data, out=str(tmp_path / "b"), steps=20))["model"]
    for (n, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), f"{n} differs after resume"


def test_cli_parsing():
    cfg = T.parse_args(["--model", "tiny", "--steps", "5", "--compile", "false"])
    assert cfg.model == "tiny" and cfg.steps == 5 and cfg.compile is False


@pytest.mark.skipif(not (torch.backends.mps.is_available() or torch.cuda.is_available()),
                    reason="needs a GPU")
def test_resume_on_gpu(tmp_path, monkeypatch):
    """Regression: resuming on a GPU once crashed because the saved RNG state was
    moved to the GPU by map_location."""
    _, data = run_prepare(tmp_path, monkeypatch)
    dev = "cuda" if torch.cuda.is_available() else "mps"
    T.train(small_cfg(tmp_path, data, device=dev, steps=4, ckpt_every=2, decay_frac=0.0))
    assert T.train(small_cfg(tmp_path, data, device=dev, steps=6))["step"] == 6
