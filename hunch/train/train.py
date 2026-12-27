"""
Train hunch.

    python -m hunch.train.train --model tiny --data data/sample --out runs/smoke --steps 300
    python -m hunch.train.train --model 218m --data data/fineweb --out runs/hunch-218m

Rerunning the same command resumes from the newest checkpoint in --out. Ctrl-C or
SIGTERM saves a checkpoint before exiting, so a run can be stopped and continued
at any time. Every option below can be set on the command line, e.g. --micro_batch 16.

Each optimizer step sees tokens_per_step tokens: micro_batch x context tokens per
forward pass, repeated grad_accum times with gradients summed (gradient accumulation).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import signal
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from hunch.data.loader import TokenLoader
from hunch.model.config import HUNCH_218M, NANO, TINY
from hunch.model.gpt import GPT
from hunch.train.muon import Muon
from hunch.train.schedule import wsd

MODELS = {"tiny": TINY, "nano": NANO, "218m": HUNCH_218M}


@dataclass
class TrainConfig:
    model: str = "218m"
    data: str = "data/fineweb"
    out: str = "runs/hunch-218m"
    tokenizer: str = "tokenizer/hunch16k.json"
    # batch: 32 x 1024 tokens per pass, x 8 passes = 262,144 tokens per step
    micro_batch: int = 32
    tokens_per_step: int = 262_144
    total_tokens: int = 4_360_000_000
    steps: int = 0                    # if set, overrides total_tokens
    # optimisation
    warmup: int = 150
    decay_frac: float = 0.2           # last 20% of steps: learning rate falls to 0
    muon_lr: float = 0.02             # hidden matrices
    adam_lr: float = 0.006            # embedding (tied, so also the output layer) and norms
    weight_decay: float = 0.0
    clip: float = 1.0                 # cap on gradient size: one freak batch can't undo hours
    # bookkeeping
    log_every: int = 10
    eval_every: int = 250
    eval_batches: int = 20
    sample_every: int = 1000
    ckpt_every: int = 500
    keep_ckpts: int = 2
    device: str = "auto"
    compile: bool = True              # torch.compile, CUDA only
    seed: int = 1337


# ------------------------------------------------------------------------------ setup

def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_optimizers(model: GPT, cfg: TrainConfig):
    matrices = [p for n, p in model.named_parameters() if p.ndim == 2 and n.startswith("blocks.")]
    others = [p for n, p in model.named_parameters() if not (p.ndim == 2 and n.startswith("blocks."))]
    assert len(matrices) + len(others) == len(list(model.parameters()))
    muon = Muon(matrices, lr=cfg.muon_lr, weight_decay=cfg.weight_decay)
    adam = torch.optim.AdamW(others, lr=cfg.adam_lr, betas=(0.9, 0.95), eps=1e-8,
                             weight_decay=0.0, fused=torch.cuda.is_available())
    for opt in (muon, adam):
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    return muon, adam


def flops_per_token(model: GPT) -> float:
    c = model.cfg
    return 6 * model.num_params() + 12 * c.layers * c.width * c.context


# ------------------------------------------------------------------------ checkpoints

def save_checkpoint(out: Path, step: int, model, opts, loader, cfg, keep: int):
    path = out / f"ckpt_{step:06d}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optimizers": [o.state_dict() for o in opts],
        "loader": loader.state(),
        "config": dataclasses.asdict(cfg),
        "torch_rng": torch.get_rng_state(),
    }, tmp)
    tmp.rename(path)                                  # never leave a half-written file
    for old in sorted(out.glob("ckpt_*.pt"))[:-keep]:
        old.unlink()
    return path


def latest_checkpoint(out: Path) -> Path | None:
    ckpts = sorted(out.glob("ckpt_*.pt"))
    return ckpts[-1] if ckpts else None


# ------------------------------------------------------------------------------- main

def train(cfg: TrainConfig) -> dict:
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    mcfg = MODELS[cfg.model]
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)

    per_pass = cfg.micro_batch * mcfg.context
    assert cfg.tokens_per_step % per_pass == 0, "tokens_per_step must be a multiple of micro_batch*context"
    accum = cfg.tokens_per_step // per_pass
    total = cfg.steps or cfg.total_tokens // cfg.tokens_per_step

    model = GPT(mcfg).to(device)
    opts = make_optimizers(model, cfg)
    train_data = TokenLoader(cfg.data, "train", cfg.micro_batch, mcfg.context, device, cfg.seed)

    start = 0
    ckpt = latest_checkpoint(out)
    if ckpt:
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        for o, s in zip(opts, state["optimizers"]):
            o.load_state_dict(s)
        train_data.load_state(state["loader"])
        torch.set_rng_state(state["torch_rng"].cpu())        # map_location may have moved it
        start = state["step"]
        print(f"resumed from {ckpt.name} at step {start}")

    fwd = torch.compile(model) if (cfg.compile and device == "cuda") else model
    amp = (torch.autocast(device, dtype=torch.bfloat16) if device in ("cuda", "mps")
           else contextlib.nullcontext())
    fpt = flops_per_token(model)

    # Ctrl-C / SIGTERM: finish the current step, save, exit.
    stop = {"now": False}
    def request_stop(*_):
        stop["now"] = True
        print("\nstop requested: saving after this step")
    old_handlers = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}

    tokenizer = None
    try:
        from hunch.tokenizer.bpe import Tokenizer
        tokenizer = Tokenizer.load(cfg.tokenizer)
        if tokenizer.vocab_size != mcfg.vocab_size:
            print(f"warning: tokenizer has {tokenizer.vocab_size} tokens, model "
                  f"{mcfg.vocab_size}: samples disabled")
            tokenizer = None
    except FileNotFoundError:
        pass

    def evaluate() -> float:
        model.eval()
        val = TokenLoader(cfg.data, "val", cfg.micro_batch, mcfg.context, device, seed=0)
        losses = []
        with torch.no_grad(), amp:
            for _ in range(cfg.eval_batches):
                x, y = val.next()
                losses.append(fwd(x, y)[1].item())
        model.train()
        return sum(losses) / len(losses)

    def sample() -> str:
        if tokenizer is None:
            return ""
        model.eval()
        with amp:
            ids = model.generate(torch.tensor([[tokenizer.bos]], device=device), 48,
                                 temperature=0.8, top_k=50)
        model.train()
        return tokenizer.decode(ids[0, 1:].tolist())

    print(f"model {cfg.model}: {model.num_params():,} params | device {device} | "
          f"{accum} x {per_pass:,} tokens/step | steps {start} -> {total}")
    log = open(out / "log.jsonl", "a")
    params = list(model.parameters())
    t_last, last = time.time(), {}
    step = start
    for step in range(start, total):
        mult = wsd(step, total, cfg.warmup, cfg.decay_frac)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * mult

        loss_sum = torch.zeros((), device=device)
        for _ in range(accum):
            x, y = train_data.next()
            with amp:
                _, loss = fwd(x, y)
            (loss / accum).backward()
            loss_sum += loss.detach()
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

        done = step + 1
        rec = {"step": done}
        if done % cfg.log_every == 0 or done == total:
            loss_val = loss_sum.item() / accum
            if not math.isfinite(loss_val):
                raise SystemExit(f"loss is {loss_val} at step {done}: stopping")
            dt = time.time() - t_last
            steps_done = done - last.get("step", start)
            tok_s = steps_done * cfg.tokens_per_step / dt
            rec.update(loss=round(loss_val, 4), lr_mult=round(mult, 4),
                       grad_norm=round(gnorm.item(), 3), tok_per_s=int(tok_s),
                       tflops=round(tok_s * fpt / 1e12, 1))
            eta_h = (total - done) * cfg.tokens_per_step / tok_s / 3600
            print(f"step {done:>6}/{total}  loss {loss_val:.4f}  lr x{mult:.3f}  "
                  f"gnorm {gnorm.item():.2f}  {tok_s / 1e3:,.0f}k tok/s  "
                  f"{rec['tflops']} TFLOPS  eta {eta_h:.1f}h", flush=True)
            t_last, last = time.time(), {"step": done}
        if done % cfg.eval_every == 0 or done == total:
            rec["val_loss"] = round(evaluate(), 4)
            print(f"           val loss {rec['val_loss']:.4f}", flush=True)
        if done % cfg.sample_every == 0 or done == total:
            rec["sample"] = sample()
            print(f"           sample: {rec['sample']!r}", flush=True)
        if len(rec) > 1:
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if done % cfg.ckpt_every == 0 or done == total or stop["now"]:
            path = save_checkpoint(out, done, model, opts, train_data, cfg, cfg.keep_ckpts)
            print(f"           saved {path.name}", flush=True)
        if stop["now"]:
            break

    log.close()
    for s, h in old_handlers.items():
        signal.signal(s, h)
    return {"model": model, "step": step + 1}


def parse_args(argv=None) -> TrainConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(TrainConfig):
        if f.type == "bool":
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"),
                           default=f.default)
        else:
            p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return TrainConfig(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    train(parse_args())
