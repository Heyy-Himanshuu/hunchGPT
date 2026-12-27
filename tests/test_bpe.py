"""The tokenizer must round-trip exactly, and the fast encoder must match the reference."""

from pathlib import Path

import pytest

from hunch.tokenizer import bpe

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data_sample.txt"

TRICKY = [
    "",
    "hello world",
    "Hello, World! It's 2026 -- isn't it?   Double  spaces.\n\nNew paragraph.",
    "numbers 1 12 123 1234 3.14159 -42",
    "ünïcödé, 日本語, emoji 🙂👍🏽, and a zero-width\u200bspace",
    "code:\n    def f(x):\n\treturn x**2  # comment\r\n",
    "<|bos|> looks special but is plain text here",
]


def training_text() -> str:
    """data_sample.txt if present (it is gitignored), else the committed reference docs."""
    if SAMPLE.exists():
        return SAMPLE.read_text()
    return "\n".join(p.read_text() for p in sorted((ROOT / "reference").glob("*.html")))


@pytest.fixture(scope="module")
def tok():
    return bpe.Tokenizer(bpe.train([training_text()], vocab_size=1024))


def test_vocab_size(tok):
    assert tok.vocab_size == 1024
    assert len(set(tok.vocab.values())) == len(tok.vocab), "two tokens share the same bytes"


@pytest.mark.parametrize("text", TRICKY)
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text


@pytest.mark.parametrize("text", TRICKY)
def test_fast_matches_reference(tok, text):
    assert tok.fast().encode_ordinary(text) == tok.encode(text)


def test_fast_matches_reference_on_sample(tok):
    text = training_text()
    assert tok.fast().encode_ordinary(text) == tok.encode(text)


def test_compresses(tok):
    text = "the cat sat on the mat and the dog sat on the log " * 20
    assert len(tok.encode(text)) < len(text.encode("utf-8")) / 2


def test_special_tokens(tok):
    ids = [tok.bos] + tok.encode("hi")
    assert tok.decode(ids) == "<|bos|>hi"
    assert tok.fast().encode("<|bos|>", allowed_special="all") == [tok.bos]


def test_save_load(tok, tmp_path):
    tok.save(tmp_path / "t.json")
    again = bpe.Tokenizer.load(tmp_path / "t.json")
    assert again.merges == tok.merges
    assert again.encode(TRICKY[2]) == tok.encode(TRICKY[2])


def test_training_is_deterministic():
    text = " ".join(TRICKY) * 50
    assert bpe.train([text], 400) == bpe.train([text], 400)


def test_merge_helper():
    assert bpe._merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]
    assert bpe._merge([5, 5, 5], (5, 5), 7) == [7, 5]
