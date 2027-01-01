"""
Score hunch and other small models on the same four benchmarks, with the same code.

Numbers copied from different papers are not comparable: each used its own prompts,
normalisation and data split. Here every model goes through one function that measures
how surprised it is by each candidate answer, so the only thing that varies is the model.

    HellaSwag   pick the sensible ending of a situation     (10,042 val, 4 choices)   acc_norm
    ARC-Easy    grade-school science questions              (2,376 test, ~4 choices)  acc_norm
    Winogrande  which person does "he"/"she"/"it" refer to  (1,267 val, 2 choices)    acc
    LAMBADA     guess the last word of a passage            (5,153 test, open)        acc

acc picks the answer with the lowest total loss; acc_norm the lowest loss per token
(fairer when answers differ in length). LAMBADA counts a hit only if the model's single
most likely next token is right at every position of the final word.

    uv run --with transformers python -m hunch.eval.suite --model hunch --out runs/suite/hunch.json
    uv run --with transformers python -m hunch.eval.suite --model gpt2  --out runs/suite/gpt2.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hunch.eval.hellaswag import DEFAULT_PATH as HELLASWAG_PATH
from hunch.eval.hellaswag import download as hellaswag_download
from hunch.eval.hellaswag import load_examples as hellaswag_examples


# ----------------------------------------------------------------------------- models

class HunchLM:
    def __init__(self, repo: str, device: str):
        from hunch.hub import load
        self.model, tok = load(repo, "base", device)
        self.enc, self.bos, self.context = tok.fast(), tok.bos, self.model.cfg.context
        self.name, self.params = "hunch-218m", self.model.num_params()

    def encode(self, text: str) -> list[int]:
        return self.enc.encode_ordinary(text)

    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.model(tokens)


class HFLM:
    def __init__(self, name: str, device: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self.context = getattr(self.model.config, "max_position_embeddings", 1024)
        self.name = name.split("/")[-1]
        self.params = sum(p.numel() for p in self.model.parameters())

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.model(tokens).logits


# ----------------------------------------------------------------------------- scoring

@torch.no_grad()
def continuation_losses(lm, pairs: list[tuple[str, str]], device: str):
    """For each (context, continuation): total loss and token count of the continuation,
    and whether greedy decoding would have produced it exactly."""
    rows, spans = [], []
    for ctx, cont in pairs:
        c, k = lm.encode(ctx), lm.encode(cont)
        r = ([lm.bos] + c + k)[-lm.context:]
        rows.append(r)
        spans.append(len(k))
    T = max(len(r) for r in rows)
    tokens = torch.zeros(len(rows), T, dtype=torch.long)
    mask = torch.zeros(len(rows), T - 1, dtype=torch.bool)
    for i, (r, k) in enumerate(zip(rows, spans)):
        tokens[i, :len(r)] = torch.tensor(r)
        mask[i, len(r) - 1 - k:len(r) - 1] = True          # targets are tokens[:, 1:]
    tokens, mask = tokens.to(device), mask.to(device)
    logits = lm.logits(tokens)[:, :-1, :].float()
    targets = tokens[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                           reduction="none").view(targets.shape) * mask
    greedy = ((logits.argmax(-1) == targets) | ~mask).all(1)
    return loss.sum(1).tolist(), mask.sum(1).tolist(), greedy.tolist()


def choose(lm, ctx_conts, device, norm: bool) -> int:
    total, count, _ = continuation_losses(lm, ctx_conts, device)
    scores = [t / c for t, c in zip(total, count)] if norm else total
    return min(range(len(scores)), key=scores.__getitem__)


# ----------------------------------------------------------------------------- tasks

def hellaswag():
    hellaswag_download(HELLASWAG_PATH)
    for ctx, endings, label in hellaswag_examples(HELLASWAG_PATH):
        yield [(ctx, " " + e) for e in endings], label


def arc_easy():
    from datasets import load_dataset
    for ex in load_dataset("allenai/ai2_arc", "ARC-Easy", split="test"):
        ctx = f"Question: {ex['question']}\nAnswer:"
        yield [(ctx, " " + t) for t in ex["choices"]["text"]], ex["choices"]["label"].index(ex["answerKey"])


def winogrande():
    # The candidate goes into the blank; both versions are scored on the same words after it.
    from datasets import load_dataset
    for ex in load_dataset("allenai/winogrande", "winogrande_xl", split="validation"):
        i = ex["sentence"].index("_")
        after = " " + ex["sentence"][i + 1:].strip()
        yield [(ex["sentence"][:i] + o, after) for o in (ex["option1"], ex["option2"])], int(ex["answer"]) - 1


def lambada():
    from datasets import load_dataset
    for ex in load_dataset("EleutherAI/lambada_openai", "en", split="test"):
        ctx, word = ex["text"].rsplit(" ", 1)
        yield [(ctx, " " + word)], 0


TASKS = {  # name: (examples, metric, normalise by length)
    "hellaswag": (hellaswag, "acc_norm", True),
    "arc_easy": (arc_easy, "acc_norm", True),
    "winogrande": (winogrande, "acc", False),
    "lambada": (lambada, "acc", None),
}


def run_task(lm, name: str, device: str, limit: int | None = None) -> dict:
    examples, metric, norm = TASKS[name]
    n = hits = 0
    t0 = time.time()
    for pairs, label in examples():
        if limit and n >= limit:
            break
        if norm is None:                                    # open-ended: greedy exact match
            hits += continuation_losses(lm, pairs, device)[2][0]
        else:
            hits += choose(lm, pairs, device, norm) == label
        n += 1
    res = {"metric": metric, "score": hits / n, "n": n, "seconds": round(time.time() - t0)}
    print(f"{lm.name:>14}  {name:<11} {metric:<8} {res['score']:.4f}  (n={n}, {res['seconds']}s)", flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="'hunch' or a Hugging Face model id, e.g. gpt2")
    p.add_argument("--hunch-repo", default="runs/hf/hunch-218m")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from hunch.train.train import pick_device
    device = pick_device(a.device)
    lm = HunchLM(a.hunch_repo, device) if a.model == "hunch" else HFLM(a.model, device)
    out = {"model": lm.name, "params": lm.params, "tasks": {}}
    for t in a.tasks.split(","):
        out["tasks"][t] = run_task(lm, t, device, a.limit)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
