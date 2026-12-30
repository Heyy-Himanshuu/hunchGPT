"""LoRA: starts as a no-op, trains only the add-on, merges exactly, round-trips, learns."""

import torch

from hunch.model.config import TINY
from hunch.model.gpt import GPT
from hunch.post import chat, lora
from hunch.post.data import write_split
from hunch.tokenizer import bpe


def tiny():
    torch.manual_seed(0)
    return GPT(TINY).eval()


def test_starts_as_a_no_op():
    model = tiny()
    x = torch.randint(0, 300, (2, 16))
    before = model(x)
    lora.apply_lora(model, r=4, alpha=8)
    assert torch.allclose(model(x), before)


def test_only_the_add_on_trains():
    model = tiny()
    added = lora.apply_lora(model, r=4, alpha=8)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(added) == 4 * TINY.layers and len(trainable) == 2 * len(added)
    w = TINY.width
    expect = TINY.layers * 4 * ((w + 3 * w) + (w + w) + (w + 4 * w) + (4 * w + w))
    assert sum(p.numel() for p in trainable) == expect


def test_merge_matches_the_add_on():
    model = tiny()
    lora.apply_lora(model, r=4, alpha=8)
    for _, m in lora.lora_layers(model):
        m.B.data.normal_(0, 0.1)                    # make the add-on do something
    x = torch.randint(0, 300, (2, 16))
    with_add_on = model(x)
    lora.set_enabled(model, False)
    assert not torch.allclose(model(x), with_add_on)
    lora.set_enabled(model, True)
    lora.merge(model)
    assert not lora.lora_layers(model)
    assert torch.allclose(model(x), with_add_on, atol=1e-5)


def test_adapter_round_trip():
    model = tiny()
    lora.apply_lora(model, r=4, alpha=8)
    for _, m in lora.lora_layers(model):
        m.B.data.normal_(0, 0.1)
    x = torch.randint(0, 300, (2, 16))
    state = lora.adapter_state(model)
    fresh = lora.load_adapter(tiny(), state, r=4, alpha=8)
    assert torch.allclose(fresh(x), model(x), atol=1e-6)


def test_lora_learns_and_leaves_the_base_alone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = "Who are you? I am hunch. Hello there. " * 40
    tok = bpe.Tokenizer(bpe.train([text], 400))
    conv = [{"role": "user", "content": "Who are you?"},
            {"role": "assistant", "content": "I am hunch."}]
    write_split([conv] * 32, tok, tmp_path, "train", 64)
    write_split([conv] * 4, tok, tmp_path, "val", 64)
    base = tiny()
    torch.save({"step": 0, "model": base.state_dict(), "config": {"model": "tiny"}}, "base.pt")
    res = lora.train(lora.parse_args(["--init", "base.pt", "--data", ".", "--out", "lora",
                                      "--r", "8", "--context", "64", "--steps", "80",
                                      "--lr", "0.01", "--device", "cpu", "--log_every", "1000"]))
    model = res["model"].eval()
    original = base.state_dict()
    for k, v in model.state_dict().items():          # the frozen weights did not move
        if not k.endswith((".A", ".B")):
            assert torch.equal(v.cpu(), original[k.replace(".base.", ".")])
    assert chat.reply(model, tok, conv[:1], temperature=0) == "I am hunch."
    lora.set_enabled(model, False)                   # switched off: back to the base model
    assert chat.reply(model, tok, conv[:1], temperature=0, max_new=12) != "I am hunch."


def test_identity_conversations_are_valid_and_fit():
    from hunch.post.data import encode_conv
    from hunch.post.identity import make
    tok = bpe.Tokenizer(bpe.train(["Who are you? I am hunch. " * 40], 400))
    convs = make(50)
    assert len(convs) == 50
    for c in convs:
        assert [t["role"] for t in c][::2] == ["user"] * (len(c) // 2)
        assert encode_conv(c, tok, 1024) is not None
