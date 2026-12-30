"""
Save hunch in the Hugging Face layout, and load it back from a folder or the Hub.

    from hunch import load, reply
    model, tok = load("himanshuurathii/hunch-218m")            # the chat model
    print(reply(model, tok, [{"role": "user", "content": "What is the capital of France?"}]))

A published folder looks like:

    config.json             the model's shape (hunch.model.config.Config)
    model.safetensors       chat model: SFT with the identity LoRA merged in
    base/model.safetensors  the pre-trained model before any chat training
    tokenizer.json          the BPE merges
    gguf/*.gguf             the same chat model for llama.cpp (needs llama.cpp/hunch.patch)

safetensors is used instead of PyTorch's .pt because loading a .pt file runs pickle,
which can execute code; a safetensors file is only numbers and names.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch

from hunch.model.config import Config
from hunch.model.gpt import GPT
from hunch.tokenizer.bpe import Tokenizer

DEFAULT_REPO = "himanshuurathii/hunch-218m"
VARIANTS = {"chat": "model.safetensors", "base": "base/model.safetensors"}


def save(model: GPT, tok: Tokenizer, out: str | Path, variant: str = "chat") -> Path:
    from safetensors.torch import save_file
    out = Path(out)
    (out / VARIANTS[variant]).parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    save_file(state, out / VARIANTS[variant], metadata={"format": "pt", "variant": variant})
    (out / "config.json").write_text(json.dumps({"architecture": "hunch", **asdict(model.cfg)}, indent=2) + "\n")
    tok.save(out / "tokenizer.json")
    return out


def _fetch(repo: str, name: str, revision: str | None) -> Path:
    local = Path(repo)
    if local.is_dir():
        return local / name
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, name, revision=revision))


def load(repo: str = DEFAULT_REPO, variant: str = "chat", device: str = "cpu",
         revision: str | None = None) -> tuple[GPT, Tokenizer]:
    """Load (model, tokenizer) from a local folder or a Hugging Face repo id."""
    from safetensors.torch import load_file
    cfg = json.loads(_fetch(repo, "config.json", revision).read_text())
    cfg.pop("architecture", None)
    model = GPT(Config(**cfg))
    model.load_state_dict(load_file(_fetch(repo, VARIANTS[variant], revision)))
    tok = Tokenizer.load(_fetch(repo, "tokenizer.json", revision))
    return model.to(device).eval(), tok


def main():
    import argparse
    p = argparse.ArgumentParser(description="Write the Hugging Face folder for hunch.")
    p.add_argument("--chat", default="runs/sft/sft.pt")
    p.add_argument("--adapter", default="runs/lora/adapter.pt")
    p.add_argument("--base", default="checkpoints/ckpt_016632.pt")
    p.add_argument("--tokenizer", default="tokenizer/hunch16k.json")
    p.add_argument("--out", default="runs/hf/hunch-218m")
    a = p.parse_args()
    from hunch.post import lora
    tok = Tokenizer.load(a.tokenizer)
    save(GPT.from_checkpoint(a.base), tok, a.out, "base")
    chat = GPT.from_checkpoint(a.chat)
    st = torch.load(a.adapter, map_location="cpu", weights_only=False)
    lora.merge(lora.load_adapter(chat, st["adapter"], st["r"], st["alpha"]))
    save(chat, tok, a.out, "chat")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
