"""GGUF export: byte table is a bijection, every weight is written once, the logit
scale is folded into output_norm, and the file reads back with the right settings."""

import pytest
import torch

gguf_export = pytest.importorskip("hunch.export.gguf", exc_type=ImportError)

from hunch.model.config import Config  # noqa: E402
from hunch.model.gpt import GPT  # noqa: E402
from hunch.tokenizer import bpe  # noqa: E402


def test_byte_table_is_a_bijection():
    t = gguf_export.bytes_to_unicode()
    assert len(t) == 256 and len(set(t.values())) == 256
    assert all(c.isprintable() and not c.isspace() for c in t.values())


def test_export_reads_back(tmp_path):
    tok = bpe.Tokenizer(bpe.train(["hello world, numbers 12 345. " * 30], 300))
    cfg = Config(vocab_size=tok.vocab_size, width=64, context=32, layers=2, heads=4)
    torch.manual_seed(0)
    model = GPT(cfg)
    path = gguf_export.export(model, tok, str(tmp_path / "m.gguf"), "test", f32=True)
    r = gguf_export.gguf.GGUFReader(path)
    field = lambda k: r.fields[k].parts[r.fields[k].data[0]]         # noqa: E731
    assert bytes(field("general.architecture")).decode() == "hunch"
    assert bytes(field("tokenizer.ggml.pre")).decode() == "hunch"
    assert float(field("hunch.final_logit_softcapping")[0]) == cfg.softcap
    names = {t.name: t for t in r.tensors}
    assert len(names) == len(model.state_dict())
    norm = torch.tensor(names["output_norm.weight"].data.copy())
    assert torch.allclose(norm, model.norm.weight.detach() * cfg.width ** -0.5)
    assert len(r.fields["tokenizer.ggml.tokens"].data) == cfg.vocab_size
