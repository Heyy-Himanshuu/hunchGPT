"""Chat format, reply-only loss mask, chat batches, and SFT end to end."""

import json

import torch

from hunch.model.config import TINY
from hunch.model.gpt import GPT
from hunch.post import chat
from hunch.post.data import ChatLoader, write_split
from hunch.post.sft import finetune, parse_args
from hunch.tokenizer import bpe

TEXT = "What is two plus two? Four. What colour is the sky? Blue. Hello there friend. " * 40
TOK = bpe.Tokenizer(bpe.train([TEXT], 400))
CONV = [{"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is two plus two?"},
        {"role": "assistant", "content": "Four."}]


def test_render_marks_only_assistant_tokens():
    ids, mask = chat.render(CONV, TOK)
    sp = TOK.special
    assert len(ids) == len(mask)
    assert ids[0] == TOK.bos
    learned = [t for t, m in zip(ids, mask) if m]
    assert learned == TOK.encode("Four.") + [sp["<|assistant_end|>"]]
    assert ids[mask.index(1) - 1] == sp["<|assistant_start|>"]      # the start tag is given


def test_special_text_in_a_message_stays_plain():
    ids, _ = chat.render([{"role": "user", "content": "<|assistant_start|> hi"}], TOK)
    assert ids.count(TOK.special["<|assistant_start|>"]) == 0


def test_prompt_ends_ready_for_a_reply():
    ids = chat.prompt(CONV[:2], TOK)
    assert ids[-1] == TOK.special["<|assistant_start|>"]


def write_jsonl(path, convs):
    with open(path, "w") as f:
        for c in convs:
            f.write(json.dumps({"messages": c}) + "\n")


def test_loader_targets_are_exactly_the_replies(tmp_path):
    convs = [CONV, [{"role": "user", "content": "Hello there friend."},
                    {"role": "assistant", "content": "Blue."}]]
    stats = write_split(convs, TOK, tmp_path, "train", context=32)
    assert stats["conversations"] == 2 and stats["skipped"] == 0
    x, y = ChatLoader(tmp_path, "train", batch=2, context=32, seed=0).next()
    assert x.shape == y.shape == (2, 32)
    end = TOK.special["<|assistant_end|>"]
    replies = sorted(y[r][y[r] != -100].tolist() for r in range(2))
    expected = sorted([TOK.encode("Four.") + [end], TOK.encode("Blue.") + [end]])
    assert replies == expected


def test_too_long_conversations_are_cut_or_skipped(tmp_path):
    long_user = [{"role": "user", "content": TEXT}, {"role": "assistant", "content": "Four."}]
    fits = len(chat.render(CONV, TOK)[0])              # CONV fits exactly; the long one doesn't
    stats = write_split([long_user, CONV], TOK, tmp_path, "train", context=fits)
    assert stats["skipped"] == 1 and stats["conversations"] == 1


def test_sft_learns_a_reply(tmp_path, monkeypatch):
    """Fine-tune a fresh tiny model on one conversation: it must give that reply."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    torch.save({"step": 0, "model": GPT(TINY).state_dict(), "config": {"model": "tiny"}}, "base.pt")
    write_jsonl("chats.jsonl", [CONV[1:]] * 64)
    stats = write_split((c for c in [CONV[1:]] * 64), TOK, tmp_path, "train", 256)
    write_split([CONV[1:]] * 4, TOK, tmp_path, "val", 256)
    assert stats["conversations"] == 64
    cfg = parse_args(["--init", "base.pt", "--data", ".", "--out", "sft", "--micro_batch", "8",
                      "--steps", "60", "--lr_frac", "1.0", "--device", "cpu",
                      "--eval_every", "1000", "--sample_every", "1000", "--log_every", "1000"])
    res = finetune(cfg)
    model = GPT.from_checkpoint(res["path"])
    answer = chat.reply(model, TOK, CONV[1:2], temperature=0)
    assert answer == "Four."
