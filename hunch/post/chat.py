"""
The chat format: how a conversation becomes one row of tokens.

    <|bos|>
    <|system_start|> You are a helpful assistant. <|system_end|>      (optional)
    <|user_start|> What is 2+2? <|user_end|>
    <|assistant_start|> 4. <|assistant_end|>
    <|user_start|> And 3+3? <|user_end|>
    <|assistant_start|> 6. <|assistant_end|>

The special tokens were reserved when the tokenizer was trained, so they are single
tokens that ordinary text can never produce: a user who types "<|assistant_start|>"
gets the characters, not the token (Tokenizer.encode treats them as plain text).

Loss mask: during fine-tuning the model is scored only on what the assistant says,
including <|assistant_end|> (so it learns when to stop). It is not scored on the
system prompt or the user's words: we want it to answer questions, not to write them.
"""

from __future__ import annotations

import torch

ROLES = ("system", "user", "assistant")


def render(conv: list[dict], tokenizer, encode=None) -> tuple[list[int], list[int]]:
    """conv: [{"role": ..., "content": ...}, ...]. Returns (ids, mask), equal lengths;
    mask[i] = 1 where token i is one the model should learn to produce."""
    encode = encode or tokenizer.encode
    sp = tokenizer.special
    ids, mask = [tokenizer.bos], [0]
    for i, turn in enumerate(conv):
        role, text = turn["role"], turn["content"]
        assert role in ROLES, f"unknown role {role!r}"
        assert role != "system" or i == 0, "a system prompt may only come first"
        start, end = sp[f"<|{role}_start|>"], sp[f"<|{role}_end|>"]
        body = encode(text)
        learn = 1 if role == "assistant" else 0
        ids += [start] + body + [end]
        mask += [0] + [learn] * (len(body) + 1)       # the start tag is given, the end is learned
    return ids, mask


def prompt(conv: list[dict], tokenizer) -> list[int]:
    """The tokens that ask for the next assistant reply: the conversation so far,
    ending with <|assistant_start|>. `conv` should end with a user turn."""
    ids, _ = render(conv, tokenizer)
    return ids + [tokenizer.special["<|assistant_start|>"]]


def to_example(ids: list[int], mask: list[int], context: int):
    """Inputs and targets for one conversation, cut to `context` tokens. Targets that
    should not be scored are -100, which cross-entropy skips. None if nothing is left
    to learn after cutting."""
    ids, mask = ids[: context + 1], mask[: context + 1]
    x = torch.tensor(ids[:-1])
    y = torch.tensor(ids[1:])
    y[torch.tensor(mask[1:]) == 0] = -100
    return (x, y) if (y != -100).any() else None


@torch.no_grad()
def reply(model, tokenizer, conv: list[dict], max_new: int = 256,
          temperature: float = 0.7, top_k: int | None = 50, device: str = "cpu",
          top_p: float | None = None, repetition_penalty: float = 1.0,
          use_cache: bool = True) -> str:
    """Generate the assistant's next reply, stopping at <|assistant_end|>."""
    end = tokenizer.special["<|assistant_end|>"]
    idx = torch.tensor([prompt(conv, tokenizer)], device=device)
    out = model.generate(idx, max_new, temperature, top_k, top_p, repetition_penalty,
                         stop=end, use_cache=use_cache)[0, idx.shape[1]:].tolist()
    if out and out[-1] == end:
        out = out[:-1]
    return tokenizer.decode(out)


def reply_stream(model, tokenizer, conv: list[dict], max_new: int = 256,
                 temperature: float = 0.7, top_k: int | None = 50, device: str = "cpu",
                 top_p: float | None = None, repetition_penalty: float = 1.0):
    """Like reply, but yields the reply so far after each token (for a live chat UI)."""
    end = tokenizer.special["<|assistant_end|>"]
    idx = torch.tensor([prompt(conv, tokenizer)], device=device)
    out = []
    for nxt in model.stream(idx, max_new, temperature, top_k, top_p, repetition_penalty, stop=end):
        if nxt.item() == end:
            break
        out.append(nxt.item())
        yield tokenizer.decode(out)


def main():
    """Talk to a fine-tuned model:  python -m hunch.post.chat --ckpt runs/sft/sft.pt [--adapter runs/lora/adapter.pt]"""
    import argparse
    from hunch.model.gpt import GPT
    from hunch.tokenizer.bpe import Tokenizer
    from hunch.train.train import pick_device
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/sft/sft.pt")
    p.add_argument("--tokenizer", default="tokenizer/hunch16k.json")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--repetition_penalty", type=float, default=1.15)
    p.add_argument("--adapter", default=None, help="a LoRA adapter, e.g. runs/lora/adapter.pt")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    device = pick_device(a.device)
    model = GPT.from_checkpoint(a.ckpt, device=device)
    if a.adapter:
        from hunch.post import lora
        st = torch.load(a.adapter, map_location="cpu", weights_only=False)
        lora.merge(lora.load_adapter(model, st["adapter"], st["r"], st["alpha"]))
    tok = Tokenizer.load(a.tokenizer)
    conv: list[dict] = []
    print("Type a message. Empty line to quit, /reset to start over.")
    while (msg := input("you> ").strip()):
        if msg == "/reset":
            conv = []
            continue
        conv.append({"role": "user", "content": msg})
        answer = reply(model, tok, conv, temperature=a.temperature, device=device,
                       top_p=a.top_p, repetition_penalty=a.repetition_penalty)
        conv.append({"role": "assistant", "content": answer})
        print("hunch>", answer)


if __name__ == "__main__":
    main()
