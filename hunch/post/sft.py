"""
Supervised fine-tuning (SFT): teach the pre-trained model to answer.

    python -m hunch.post.sft --init checkpoints/ckpt_016632.pt --data data/smoltalk --out runs/sft

The base model already knows language; SFT shows it thousands of conversations so it
learns the shape of one: read the user's turn, write a reply, stop. Same model, same
loss, three differences from pre-training:

  1. rows are whole conversations, and only the assistant's tokens are scored
  2. learning rates are a small fraction of pre-training's, so it adapts its habits
     without forgetting what it knows
  3. one pass over the data, with the learning rate falling linearly to zero

The output checkpoint loads with GPT.from_checkpoint like any other.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from hunch.model.gpt import GPT
from hunch.post.chat import reply
from hunch.post.data import ChatLoader
from hunch.train.train import make_optimizers, pick_device

PROMPTS = [
    "What is the capital of France?",
    "Give me three tips for staying focused while studying.",
    "Explain what a neural network is in two sentences.",
]


@dataclass
class SFTConfig:
    init: str = "checkpoints/ckpt_016632.pt"
    data: str = "data/smoltalk"
    out: str = "runs/sft"
    tokenizer: str = "tokenizer/hunch16k.json"
    micro_batch: int = 32               # conversations per forward pass
    accum: int = 1                      # passes per optimizer step
    epochs: float = 1.0
    steps: int = 0                      # if set, overrides epochs
    lr_frac: float = 0.02               # fraction of pre-training's learning rates
    muon_lr: float = 0.02               # pre-training values, scaled by lr_frac
    adam_lr: float = 0.006
    clip: float = 1.0
    log_every: int = 10
    eval_every: int = 200
    eval_batches: int = 20
    sample_every: int = 500
    device: str = "auto"
    compile: bool = True
    seed: int = 1337


def finetune(cfg: SFTConfig) -> dict:
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)

    from hunch.model.config import PRESETS
    base = torch.load(cfg.init, map_location="cpu", weights_only=False)
    model = GPT(PRESETS[base["config"]["model"]])
    model.load_state_dict(base.pop("model"))           # the base optimizer state is not used
    base.pop("optimizers", None)
    model = model.to(device).train()
    model.step = base["step"]
    context = model.cfg.context
    opts = make_optimizers(model, SimpleNamespace(muon_lr=cfg.muon_lr * cfg.lr_frac,
                                                  adam_lr=cfg.adam_lr * cfg.lr_frac,
                                                  weight_decay=0.0))
    train_data = ChatLoader(cfg.data, "train", cfg.micro_batch, context, device, cfg.seed)
    per_step = cfg.micro_batch * cfg.accum
    total = cfg.steps or max(1, int(cfg.epochs * len(train_data) // per_step))

    fwd = torch.compile(model) if (cfg.compile and device == "cuda") else model
    amp = (torch.autocast(device, dtype=torch.bfloat16) if device in ("cuda", "mps")
           else contextlib.nullcontext())

    tokenizer = None
    try:
        from hunch.tokenizer.bpe import Tokenizer
        tokenizer = Tokenizer.load(cfg.tokenizer)
        if tokenizer.vocab_size != model.cfg.vocab_size:
            tokenizer = None
    except FileNotFoundError:
        pass

    def evaluate() -> float:
        model.eval()
        val = ChatLoader(cfg.data, "val", cfg.micro_batch, context, device, seed=0)
        losses = []
        with torch.no_grad(), amp:
            for _ in range(min(cfg.eval_batches, max(1, len(val) // cfg.micro_batch))):
                x, y = val.next()
                losses.append(fwd(x, y)[1].item())
        model.train()
        return sum(losses) / len(losses)

    def samples() -> list[str]:
        if tokenizer is None:
            return []
        model.eval()
        with amp:
            outs = [reply(model, tokenizer, [{"role": "user", "content": p}], max_new=96,
                          temperature=0, device=device) for p in PROMPTS]
        model.train()
        return outs

    print(f"SFT from {cfg.init} (step {model.step}) | {len(train_data):,} conversations | "
          f"{per_step} per step | {total} steps | device {device}")
    log = open(out / "log.jsonl", "a")
    params = list(model.parameters())
    rec0 = {"step": 0, "val_loss": round(evaluate(), 4)}
    print(f"step      0  val loss {rec0['val_loss']:.4f}  (before fine-tuning)", flush=True)
    log.write(json.dumps(rec0) + "\n")
    t0, n_learned = time.time(), 0
    for step in range(total):
        mult = 1 - step / total                              # linear decay to zero
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * mult
        loss_sum = 0.0
        for _ in range(cfg.accum):
            x, y = train_data.next()
            with amp:
                _, loss = fwd(x, y)
            (loss / cfg.accum).backward()
            loss_sum += loss.item()
            n_learned += int((y != -100).sum())
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

        done = step + 1
        rec = {"step": done}
        if done % cfg.log_every == 0 or done == total:
            lv = loss_sum / cfg.accum
            if not math.isfinite(lv):
                raise SystemExit(f"loss is {lv} at step {done}: stopping")
            el = time.time() - t0
            rec.update(loss=round(lv, 4), lr_mult=round(mult, 4), grad_norm=round(gnorm.item(), 3),
                       epoch=train_data.epoch)
            print(f"step {done:>6}/{total}  loss {lv:.4f}  lr x{mult:.3f}  gnorm {gnorm.item():.2f}  "
                  f"{n_learned / el / 1e3:,.1f}k learned tok/s  eta {(total - done) * el / done / 60:.0f} min",
                  flush=True)
        if done % cfg.eval_every == 0 or done == total:
            rec["val_loss"] = round(evaluate(), 4)
            print(f"           val loss {rec['val_loss']:.4f}", flush=True)
        if done % cfg.sample_every == 0 or done == total:
            rec["samples"] = samples()
            for p, s in zip(PROMPTS, rec["samples"]):
                print(f"           Q: {p}\n           A: {s!r}", flush=True)
        if len(rec) > 1:
            log.write(json.dumps(rec) + "\n")
            log.flush()

    log.close()
    path = out / "sft.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({"step": base["step"], "model": model.state_dict(), "config": base["config"],
                "sft": dataclasses.asdict(cfg) | {"steps_done": total}}, tmp)
    tmp.rename(path)
    print(f"saved {path}")
    return {"model": model, "path": path}


def parse_args(argv=None) -> SFTConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(SFTConfig):
        if f.type == "bool":
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"),
                           default=f.default)
        else:
            p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return SFTConfig(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    finetune(parse_args())
