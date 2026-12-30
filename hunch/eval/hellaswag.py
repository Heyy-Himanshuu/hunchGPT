"""
HellaSwag: can the model pick the sensible ending of an everyday situation?

Each example is a context and four possible endings, one correct:

    "A man is sitting on a roof. He..."
      a) is using wrap to wrap a pair of skis.
      b) is ripping level tiles off.
      c) is holding a rubik's cube.
      d) starts pulling up roofing on a roof.  <- correct

A base model is not asked to choose. Instead we measure how surprised it is by each
ending (its average loss on the ending's tokens, given the context) and take the
least surprising one. This is the standard way to score models that cannot follow
instructions yet, and it matches how GPT-2's well-known numbers were measured.

    acc       choose by total loss over the ending
    acc_norm  choose by average loss per token -- fairer to long endings; the headline

Random guessing scores 25%. GPT-2 124M scores about 29.5% acc_norm on the 10,042
validation examples under this method.

    python -m hunch.eval.hellaswag --download              # fetch the val set (~11 MB)
    python -m hunch.eval.hellaswag --ckpt checkpoints/ckpt_016632.pt
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

# The authors' GitHub repo (rowanz/hellaswag) has been blocked since Sep 2026 by a wikiHow
# DMCA notice. This is the lead author's own Hugging Face copy, pinned to one revision.
# It states no licence and contains the same wikiHow-derived text.
REVISION = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
URL = (f"https://huggingface.co/datasets/Rowan/hellaswag/resolve/{REVISION}"
       "/data/validation-00000-of-00001.parquet")
DEFAULT_PATH = Path("data/hellaswag/hellaswag_val.jsonl")


def download(path: Path = DEFAULT_PATH) -> Path:
    """Fetch the validation split (parquet) and store it as jsonl: ctx, endings, label."""
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        raw = path.with_suffix(".parquet")
        urllib.request.urlretrieve(URL, raw)
        tmp = path.with_suffix(".part")
        with open(tmp, "w") as f:
            for ex in pq.read_table(raw, columns=["ctx", "endings", "label"]).to_pylist():
                f.write(json.dumps({"ctx": ex["ctx"], "endings": ex["endings"],
                                    "label": int(ex["label"])}) + "\n")
        tmp.rename(path)
        raw.unlink()
    return path


def load_examples(path: Path):
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            yield ex["ctx"], ex["endings"], int(ex["label"])


def render(ctx_ids: list[int], endings_ids: list[list[int]], bos: int):
    """Four rows: <bos> context ending, right-padded. mask marks the ending tokens,
    aligned with the *targets* (the row shifted by one)."""
    rows = [[bos] + ctx_ids + e for e in endings_ids]
    T = max(len(r) for r in rows)
    tokens = torch.zeros(len(rows), T, dtype=torch.long)
    mask = torch.zeros(len(rows), T, dtype=torch.bool)
    for i, (r, e) in enumerate(zip(rows, endings_ids)):
        tokens[i, :len(r)] = torch.tensor(r)
        mask[i, len(r) - len(e):len(r)] = True
    return tokens, mask[:, 1:]                       # mask over targets tokens[:, 1:]


@torch.no_grad()
def score(model, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[int, int]:
    """Return (choice by total loss, choice by mean loss)."""
    logits = model(tokens)[:, :-1, :].float()
    targets = tokens[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                           reduction="none").view(targets.shape)
    loss = loss * mask
    total = loss.sum(1)
    mean = total / mask.sum(1)
    return int(total.argmin()), int(mean.argmin())


def evaluate(model, tokenizer, path: Path, device: str, limit: int | None = None,
             verbose: bool = True) -> dict:
    enc = tokenizer.fast()
    n = correct = correct_norm = 0
    t0 = time.time()
    amp = torch.autocast(device, dtype=torch.bfloat16) if device in ("cuda", "mps") else None
    for ctx, endings, label in load_examples(path):
        if limit and n >= limit:
            break
        ctx_ids = enc.encode_ordinary(ctx)
        end_ids = [enc.encode_ordinary(" " + e) for e in endings]     # endings follow a space
        tokens, mask = render(ctx_ids, end_ids, tokenizer.bos)
        tokens = tokens[:, -model.cfg.context:]
        mask = mask[:, -(tokens.size(1) - 1):]
        tokens, mask = tokens.to(device), mask.to(device)
        if amp:
            with amp:
                pick, pick_norm = score(model, tokens, mask)
        else:
            pick, pick_norm = score(model, tokens, mask)
        n += 1
        correct += pick == label
        correct_norm += pick_norm == label
        if verbose and n % 1000 == 0:
            print(f"{n:>6}  acc {correct / n:.4f}  acc_norm {correct_norm / n:.4f}  "
                  f"({n / (time.time() - t0):.0f} ex/s)", flush=True)
    return {"n": n, "acc": correct / n, "acc_norm": correct_norm / n}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt")
    p.add_argument("--data", default=str(DEFAULT_PATH))
    p.add_argument("--tokenizer", default="tokenizer/hunch16k.json")
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()

    if args.download:
        print("saved", download(Path(args.data)))
        if not args.ckpt:
            return
    from hunch.model.gpt import GPT
    from hunch.tokenizer.bpe import Tokenizer
    from hunch.train.train import pick_device
    device = pick_device(args.device)
    model = GPT.from_checkpoint(args.ckpt, device)
    res = evaluate(model, Tokenizer.load(args.tokenizer), Path(args.data), device, args.limit)
    print(f"step {model.step}: HellaSwag acc {res['acc']:.4f}  acc_norm {res['acc_norm']:.4f}  "
          f"over {res['n']} examples   (GPT-2 124M: acc_norm ~0.295; random: 0.25)")


if __name__ == "__main__":
    main()
