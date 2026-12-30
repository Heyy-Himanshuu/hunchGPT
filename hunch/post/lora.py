"""
LoRA (Low-Rank Adaptation): fine-tune a frozen model through a small add-on.

    python -m hunch.post.lora --init runs/sft/sft.pt --data data/identity --out runs/lora

Full fine-tuning changes all 218M parameters and saves a whole new copy (873 MB).
LoRA freezes them and learns only a small correction for each linear layer:

    y = W x  +  (alpha / r) * B (A x)          A: r x in,  B: out x r,  r << in, out

W is the frozen weight. A and B are new and small (rank r = 16: about 2% of the model's
parameters). B starts at zero, so at step 0 the model is exactly the one we loaded.
Only A and B get gradients and optimizer state, so training needs much less memory,
and the result is a file of a few megabytes that can be switched on and off, or
merged into W for free inference (W + (alpha / r) * B A is just another matrix).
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

import torch
import torch.nn as nn

from hunch.post.data import ChatLoader
from hunch.train.train import pick_device

TARGETS = ("qkv", "proj", "up", "down")           # every linear layer in every block


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # zero: starts as a no-op
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + (x @ self.A.to(x.dtype).T @ self.B.to(x.dtype).T) * self.scale
        return y

    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + self.scale * (self.B @ self.A).to(self.base.weight.dtype)


def apply_lora(model, r: int = 16, alpha: float = 32, targets=TARGETS) -> list[LoRALinear]:
    """Freeze the model and put a LoRA add-on on each target layer. Returns the add-ons."""
    model.requires_grad_(False)
    added = []
    for block in model.blocks:
        for parent in (block.attn, block.mlp):
            for name in targets:
                layer = getattr(parent, name, None)
                if isinstance(layer, nn.Linear):
                    lora = LoRALinear(layer, r, alpha).to(layer.weight.device)
                    setattr(parent, name, lora)
                    added.append(lora)
    return added


def lora_layers(model) -> list[tuple[str, LoRALinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]


def adapter_state(model) -> dict:
    """Only the add-on's weights: what gets saved."""
    return {f"{n}.{p}": getattr(m, p).detach().cpu() for n, m in lora_layers(model) for p in ("A", "B")}


def load_adapter(model, state: dict, r: int, alpha: float):
    apply_lora(model, r, alpha)
    for n, m in lora_layers(model):
        m.A.data.copy_(state[f"{n}.A"])
        m.B.data.copy_(state[f"{n}.B"])
    return model


def merge(model):
    """Fold every add-on into its frozen weight and remove it: a plain GPT again."""
    for name, m in lora_layers(model):
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        merged = nn.Linear(m.base.in_features, m.base.out_features, bias=False)
        merged.weight.data.copy_(m.merged_weight().detach())
        setattr(parent, name.rsplit(".", 1)[1], merged.to(m.base.weight.device))
    return model


def set_enabled(model, on: bool):
    for _, m in lora_layers(model):
        m.enabled = on


# ----------------------------------------------------------------------------- train

@dataclass
class LoRAConfig:
    init: str = "runs/sft/sft.pt"
    data: str = "data/identity"
    out: str = "runs/lora"
    tokenizer: str = "tokenizer/hunch16k.json"
    r: int = 16
    alpha: float = 32.0
    context: int = 256                 # identity chats are short: pad to 256, not 1024
    micro_batch: int = 8
    epochs: float = 3.0
    steps: int = 0
    lr: float = 1e-3                   # AdamW on A and B only
    clip: float = 1.0
    log_every: int = 10
    device: str = "auto"
    seed: int = 1337


def train(cfg: LoRAConfig) -> dict:
    from hunch.post.dpo import load_model
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = load_model(cfg.init, device)
    apply_lora(model, cfg.r, cfg.alpha)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train, n_all = sum(p.numel() for p in trainable), sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.0)
    data = ChatLoader(cfg.data, "train", cfg.micro_batch, cfg.context, device, cfg.seed)
    total = cfg.steps or max(1, int(cfg.epochs * len(data) // cfg.micro_batch))
    amp = (torch.autocast(device, dtype=torch.bfloat16) if device in ("cuda", "mps")
           else contextlib.nullcontext())

    def val_loss() -> float:
        model.eval()
        val = ChatLoader(cfg.data, "val", cfg.micro_batch, cfg.context, device, seed=0)
        with torch.no_grad(), amp:
            ls = [model(*val.next())[1].item() for _ in range(max(1, len(val) // cfg.micro_batch))]
        model.train()
        return sum(ls) / len(ls)

    print(f"LoRA r={cfg.r} on {cfg.init}: training {n_train:,} of {n_all:,} parameters "
          f"({100 * n_train / n_all:.1f}%) | {len(data)} conversations | {total} steps | {device}")
    log = open(out / "log.jsonl", "a")
    rec0 = {"step": 0, "val_loss": round(val_loss(), 4)}
    print(f"step    0  val loss {rec0['val_loss']:.4f}", flush=True)
    log.write(json.dumps(rec0) + "\n")
    t0 = time.time()
    for step in range(total):
        for g in opt.param_groups:
            g["lr"] = cfg.lr * (1 - step / total)
        x, y = data.next()
        with amp:
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, cfg.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        done = step + 1
        if done % cfg.log_every == 0 or done == total:
            if not math.isfinite(loss.item()):
                raise SystemExit(f"loss is {loss.item()} at step {done}")
            rec = {"step": done, "loss": round(loss.item(), 4)}
            if done == total:
                rec["val_loss"] = round(val_loss(), 4)
            print(f"step {done:>4}/{total}  loss {loss.item():.4f}  "
                  f"{(time.time() - t0) / done:.2f} s/step" +
                  (f"  val loss {rec['val_loss']:.4f}" if "val_loss" in rec else ""), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    log.close()
    path = out / "adapter.pt"
    torch.save({"adapter": adapter_state(model), "r": cfg.r, "alpha": cfg.alpha,
                "base": cfg.init, "lora": dataclasses.asdict(cfg)}, path)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return {"model": model, "path": path}


def parse_args(argv=None) -> LoRAConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(LoRAConfig):
        p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return LoRAConfig(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    train(parse_args())
