"""
DPO (Direct Preference Optimization): teach the chat model to prefer better answers.

    python -m hunch.post.dpo prepare --dataset HuggingFaceH4/ultrafeedback_binarized --out data/ufb
    python -m hunch.post.dpo train --init runs/sft/sft.pt --data data/ufb --out runs/dpo

SFT showed the model good answers. DPO shows it pairs: one prompt, a better reply
("chosen") and a worse one ("rejected"), judged by people or a stronger model.

For each reply we ask: how much more likely does the model find it now than the
frozen SFT model (the "reference") did? That ratio, in log form and times beta, is the
reply's implicit reward. The loss pushes the chosen reply's reward above the rejected
one's:

    reward(reply) = beta * (log p_model(reply) - log p_ref(reply))
    loss          = -log sigmoid(reward(chosen) - reward(rejected))

The reference keeps the model close to where SFT left it: without it the easiest way
to "prefer" chosen replies would be to drift into nonsense that happens to score them
higher. beta sets how far it may drift. This is the same goal as RLHF (the method
behind the first ChatGPT), without training a separate reward model or running RL.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from hunch.model.gpt import GPT
from hunch.post.chat import reply
from hunch.post.data import ChatLoader, SplitWriter, encode_conv
from hunch.post.sft import PROMPTS
from hunch.train.train import make_optimizers, pick_device


# --------------------------------------------------------------------------- data

def pairs(dataset: str, split: str):
    """Yields (chosen messages, rejected messages, score_chosen, score_rejected)."""
    if dataset.endswith(".jsonl"):
        rows = (json.loads(line) for line in open(dataset))
    else:
        from datasets import load_dataset
        rows = load_dataset(dataset, split=split, streaming=True)
    for r in rows:
        yield r["chosen"], r["rejected"], r.get("score_chosen"), r.get("score_rejected")


def write_pairs(source, tokenizer, out: Path, split: str, context: int) -> dict:
    """Writes <split>_chosen and <split>_rejected as two aligned chat splits: pair i is
    conversation i in both."""
    enc = tokenizer.fast().encode_ordinary
    wc, wr = SplitWriter(out, f"{split}_chosen"), SplitWriter(out, f"{split}_rejected")
    ties = bad = 0
    for chosen, rejected, sc, sr in source:
        if sc is not None and sr is not None and sc <= sr:
            ties += 1                                    # no preference: nothing to learn
            continue
        c = encode_conv(chosen, tokenizer, context, enc)
        r = encode_conv(rejected, tokenizer, context, enc)
        if c is None or r is None:
            bad += 1
            continue
        wc.add(*c)
        wr.add(*r)
    sc_, sr_ = wc.close(), wr.close()
    return {"pairs": sc_["conversations"], "skipped_ties": ties, "skipped_bad": bad,
            "tokens": sc_["tokens"] + sr_["tokens"]}


class PairLoader:
    """Batches of pairs: rows [0, B) are chosen replies, rows [B, 2B) the rejected ones
    for the same prompts. Both halves come from ChatLoaders with the same seed and the
    same length, so they shuffle identically and stay aligned."""

    def __init__(self, data_dir, split: str, batch: int, context: int, device="cpu", seed=0):
        self.c = ChatLoader(data_dir, f"{split}_chosen", batch, context, device, seed)
        self.r = ChatLoader(data_dir, f"{split}_rejected", batch, context, device, seed)
        assert len(self.c) == len(self.r), "chosen and rejected splits are not aligned"

    def __len__(self):
        return len(self.c)

    @property
    def epoch(self):
        return self.c.epoch

    def next(self):
        (xc, yc), (xr, yr) = self.c.next(), self.r.next()
        return torch.cat([xc, xr]), torch.cat([yc, yr])


# --------------------------------------------------------------------------- loss

def seq_logps(model, x, y) -> torch.Tensor:
    """Sum of log-probabilities of each row's scored tokens (targets that are not -100)."""
    logits = model(x)
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1),
                          reduction="none", ignore_index=-100)
    return -nll.view(y.shape).sum(1)


def dpo_loss(policy_c, policy_r, ref_c, ref_r, beta: float):
    """Returns (loss, accuracy, margin, chosen reward, rejected reward), batch means."""
    rc, rr = beta * (policy_c - ref_c), beta * (policy_r - ref_r)
    margin = rc - rr
    return (-F.logsigmoid(margin).mean(), (margin > 0).float().mean(), margin.mean(),
            rc.mean(), rr.mean())


# --------------------------------------------------------------------------- train

@dataclass
class DPOConfig:
    init: str = "runs/sft/sft.pt"
    data: str = "data/ufb"
    out: str = "runs/dpo"
    tokenizer: str = "tokenizer/hunch16k.json"
    micro_batch: int = 16               # pairs per forward pass (32 rows)
    accum: int = 2                      # passes per optimizer step: 32 pairs per step
    epochs: float = 1.0
    steps: int = 0                      # if set, overrides epochs
    beta: float = 0.1
    lr_frac: float = 0.002              # fraction of pre-training's learning rates (SFT used 0.02)
    muon_lr: float = 0.02
    adam_lr: float = 0.006
    warmup_frac: float = 0.05
    clip: float = 1.0
    log_every: int = 10
    eval_every: int = 100
    eval_batches: int = 20
    sample_every: int = 500
    device: str = "auto"
    compile: bool = True
    seed: int = 1337


def load_model(path, device) -> tuple[GPT, dict]:
    from hunch.model.config import PRESETS
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(PRESETS[state["config"]["model"]])
    model.load_state_dict(state.pop("model"))
    state.pop("optimizers", None)
    model.step = state["step"]
    return model.to(device), state


def train(cfg: DPOConfig) -> dict:
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)

    model, meta = load_model(cfg.init, device)
    ref = copy.deepcopy(model).eval().requires_grad_(False)      # the frozen SFT model
    model.train()
    context = model.cfg.context
    opts = make_optimizers(model, SimpleNamespace(muon_lr=cfg.muon_lr * cfg.lr_frac,
                                                  adam_lr=cfg.adam_lr * cfg.lr_frac,
                                                  weight_decay=0.0))
    data = PairLoader(cfg.data, "train", cfg.micro_batch, context, device, cfg.seed)
    per_step = cfg.micro_batch * cfg.accum
    total = cfg.steps or max(1, int(cfg.epochs * len(data) // per_step))
    warmup = max(1, int(cfg.warmup_frac * total))
    B = cfg.micro_batch

    fwd = torch.compile(model) if (cfg.compile and device == "cuda") else model
    ref_fwd = torch.compile(ref) if (cfg.compile and device == "cuda") else ref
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

    def step_stats(x, y, grad: bool):
        with torch.no_grad(), amp:
            ref_lp = seq_logps(ref_fwd, x, y)
        with (contextlib.nullcontext() if grad else torch.no_grad()), amp:
            lp = seq_logps(fwd, x, y)
        return dpo_loss(lp[:B], lp[B:], ref_lp[:B], ref_lp[B:], cfg.beta)

    def evaluate() -> dict:
        model.eval()
        val = PairLoader(cfg.data, "val", B, context, device, seed=0)
        n = min(cfg.eval_batches, max(1, len(val) // B))
        sums = torch.zeros(3)
        for _ in range(n):
            loss, acc, margin, _, _ = step_stats(*val.next(), grad=False)
            sums += torch.tensor([loss.item(), acc.item(), margin.item()])
        model.train()
        loss, acc, margin = (sums / n).tolist()
        return {"val_loss": round(loss, 4), "val_acc": round(acc, 4), "val_margin": round(margin, 4)}

    def samples() -> list[str]:
        if tokenizer is None:
            return []
        model.eval()
        with amp:
            outs = [reply(model, tokenizer, [{"role": "user", "content": p}], max_new=128,
                          temperature=0, device=device) for p in PROMPTS]
        model.train()
        return outs

    print(f"DPO from {cfg.init} | {len(data):,} pairs | {per_step} pairs per step | "
          f"{total} steps | beta {cfg.beta} | lr x{cfg.lr_frac} | device {device}")
    log = open(out / "log.jsonl", "a")
    params = list(model.parameters())
    rec0 = {"step": 0} | evaluate()
    print(f"step      0  {rec0}  (before DPO: loss should be log 2 = 0.693)", flush=True)
    log.write(json.dumps(rec0) + "\n")
    t0 = time.time()
    for step in range(total):
        mult = (step + 1) / warmup if step < warmup else (total - step) / (total - warmup)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * mult
        sums = torch.zeros(5)
        for _ in range(cfg.accum):
            stats = step_stats(*data.next(), grad=True)
            (stats[0] / cfg.accum).backward()
            sums += torch.tensor([s.item() for s in stats])
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

        done = step + 1
        rec = {"step": done}
        if done % cfg.log_every == 0 or done == total:
            loss, acc, margin, rc, rr = (sums / cfg.accum).tolist()
            if not math.isfinite(loss):
                raise SystemExit(f"loss is {loss} at step {done}: stopping")
            el = time.time() - t0
            rec.update(loss=round(loss, 4), acc=round(acc, 4), margin=round(margin, 4),
                       reward_chosen=round(rc, 4), reward_rejected=round(rr, 4),
                       lr_mult=round(mult, 4), grad_norm=round(gnorm.item(), 3))
            print(f"step {done:>5}/{total}  loss {loss:.4f}  acc {acc:.2f}  margin {margin:+.3f}  "
                  f"r_chosen {rc:+.3f}  r_rejected {rr:+.3f}  lr x{mult:.3f}  "
                  f"eta {(total - done) * el / done / 60:.0f} min", flush=True)
        if done % cfg.eval_every == 0 or done == total:
            rec |= evaluate()
            print(f"           val loss {rec['val_loss']:.4f}  acc {rec['val_acc']:.3f}  "
                  f"margin {rec['val_margin']:+.3f}", flush=True)
        if done % cfg.sample_every == 0 or done == total:
            rec["samples"] = samples()
            for p, s in zip(PROMPTS, rec["samples"]):
                print(f"           Q: {p}\n           A: {s!r}", flush=True)
        if len(rec) > 1:
            log.write(json.dumps(rec) + "\n")
            log.flush()

    log.close()
    path = out / "dpo.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({"step": meta["step"], "model": model.state_dict(), "config": meta["config"],
                "sft": meta.get("sft"), "dpo": dataclasses.asdict(cfg) | {"steps_done": total}}, tmp)
    tmp.rename(path)
    print(f"saved {path}")
    return {"model": model, "path": path}


# ----------------------------------------------------------------------------- CLI

def parse_args(argv=None) -> DPOConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(DPOConfig):
        if f.type == "bool":
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"),
                           default=f.default)
        else:
            p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return DPOConfig(**vars(p.parse_args(argv)))


def prepare(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="HuggingFaceH4/ultrafeedback_binarized")
    p.add_argument("--train-split", default="train_prefs")
    p.add_argument("--val-split", default="test_prefs")
    p.add_argument("--val-file", default=None, help="local .jsonl for validation")
    p.add_argument("--tokenizer", default="tokenizer/hunch16k.json")
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--out", default="data/ufb")
    a = p.parse_args(argv)
    from hunch.tokenizer.bpe import Tokenizer
    tok = Tokenizer.load(a.tokenizer)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"dataset": a.dataset, "tokenizer": a.tokenizer, "context": a.context}
    for split, src in (("train", pairs(a.dataset, a.train_split)),
                       ("val", pairs(a.val_file or a.dataset, a.val_split))):
        meta[split] = write_pairs(src, tok, out, split, a.context)
        print(split, meta[split], flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    import os
    os._exit(0)                     # the Hugging Face stream can hang on exit


if __name__ == "__main__":
    cmd, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("help", [])
    if cmd == "prepare":
        prepare(rest)
    elif cmd == "train":
        train(parse_args(rest))
    else:
        print(__doc__)
