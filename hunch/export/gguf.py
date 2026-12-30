"""
Export hunch to GGUF, the file format of llama.cpp.

    python -m hunch.export.gguf --ckpt runs/sft/sft.pt --adapter runs/lora/adapter.pt --out runs/gguf/hunch-218m-chat-f16.gguf
    third_party/llama.cpp/build/bin/llama-quantize runs/gguf/hunch-218m-chat-f16.gguf runs/gguf/hunch-218m-chat-q8_0.gguf Q8_0

A GGUF file holds everything needed to run the model without Python: the settings
(layers, width, RoPE base, soft-cap...), the tokenizer (vocabulary, merges, special
tokens, chat template) and the weights. llama.cpp needs to know the architecture,
and stock llama.cpp has none matching hunch, so this pairs with a small patch that adds
one (llama.cpp/hunch.patch): Qwen3-style attention with QK-norm and NEOX RoPE, an ungated
ReLU^2 MLP and a final tanh soft-cap.

Two details:
  * hunch multiplies its logits by width^-0.5 before the soft-cap. The output layer is
    linear, so that factor is folded into the final norm's weights: same numbers, and
    the llama.cpp graph needs no special step.
  * the tokenizer is byte-level BPE. GGUF stores tokens as text using GPT-2's
    byte-to-character table, so every byte (even an invalid UTF-8 fragment) is a
    printable character.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

GGUF_PY = Path(__file__).resolve().parents[2] / "third_party/llama.cpp/gguf-py"
if GGUF_PY.exists():
    sys.path.insert(0, str(GGUF_PY))
import gguf  # noqa: E402

# No bos in the template: llama.cpp adds <|bos|> itself (add_bos_token is true).
CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{{ '<|' + m['role'] + '_start|>' + m['content'] + '<|' + m['role'] + '_end|>' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant_start|>' }}{% endif %}"
)
RMS_EPS = float(torch.finfo(torch.float32).eps)   # nn.RMSNorm's default in fp32


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's table: each of the 256 bytes as a printable character."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def tokenizer_fields(tok):
    b2u = bytes_to_unicode()
    text = lambda b: "".join(b2u[x] for x in b)            # noqa: E731
    n_regular = 256 + len(tok.merges)
    tokens = [text(tok.vocab[i]) for i in range(n_regular)]
    types = [gguf.TokenType.NORMAL] * n_regular
    for name, i in sorted(tok.special.items(), key=lambda kv: kv[1]):
        assert i == len(tokens)
        tokens.append(name)
        types.append(gguf.TokenType.CONTROL)
    merges = [f"{tokens[a]} {tokens[b]}" for a, b in tok.merges]
    return tokens, types, merges


def tensors(state: dict, cfg) -> dict[str, torch.Tensor]:
    out = {"token_embd.weight": state["embed.weight"],
           "output_norm.weight": state["norm.weight"] * cfg.width ** -0.5}   # logit scale folded in
    for i in range(cfg.layers):
        p, b = f"blocks.{i}.", f"blk.{i}."
        out |= {b + "attn_norm.weight": state[p + "norm1.weight"],
                b + "attn_qkv.weight": state[p + "attn.qkv.weight"],
                b + "attn_q_norm.weight": state[p + "attn.q_norm.weight"],
                b + "attn_k_norm.weight": state[p + "attn.k_norm.weight"],
                b + "attn_output.weight": state[p + "attn.proj.weight"],
                b + "ffn_norm.weight": state[p + "norm2.weight"],
                b + "ffn_up.weight": state[p + "mlp.up.weight"],
                b + "ffn_down.weight": state[p + "mlp.down.weight"]}
    assert len(out) == len(state), "every weight must be exported exactly once"
    return out


def export(model, tok, out: str, name: str, f32: bool = False) -> Path:
    cfg = model.cfg
    w = gguf.GGUFWriter(out, "hunch")
    w.add_name(name)
    w.add_context_length(cfg.context)
    w.add_embedding_length(cfg.width)
    w.add_block_count(cfg.layers)
    w.add_feed_forward_length(cfg.mlp_ratio * cfg.width)
    w.add_head_count(cfg.heads)
    w.add_head_count_kv(cfg.heads)
    w.add_rope_dimension_count(cfg.head_dim)
    w.add_rope_freq_base(cfg.rope_base)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_final_logit_softcapping(float(cfg.softcap))
    w.add_vocab_size(cfg.vocab_size)
    w.add_file_type(gguf.LlamaFileType.ALL_F32 if f32 else gguf.LlamaFileType.MOSTLY_F16)

    tokens, types, merges = tokenizer_fields(tok)
    assert len(tokens) == cfg.vocab_size
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("hunch")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(tok.bos)
    w.add_eos_token_id(tok.special["<|assistant_end|>"])   # a chat reply ends here
    w.add_eot_token_id(tok.special["<|assistant_end|>"])
    w.add_add_bos_token(True)
    w.add_chat_template(CHAT_TEMPLATE)

    for k, t in tensors({k: v.detach().float().cpu() for k, v in model.state_dict().items()},
                        cfg).items():
        arr = t.numpy()
        w.add_tensor(k, arr.astype(np.float32 if (f32 or arr.ndim == 1) else np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return Path(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="runs/sft/sft.pt")
    p.add_argument("--adapter", default=None, help="a LoRA adapter to merge in first")
    p.add_argument("--tokenizer", default="tokenizer/hunch16k.json")
    p.add_argument("--name", default="hunch-218m")
    p.add_argument("--f32", action="store_true", help="keep matrices in 32-bit (for exact checks)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from hunch.model.gpt import GPT
    from hunch.tokenizer.bpe import Tokenizer
    model = GPT.from_checkpoint(a.ckpt)
    if a.adapter:
        from hunch.post import lora
        st = torch.load(a.adapter, map_location="cpu", weights_only=False)
        lora.merge(lora.load_adapter(model, st["adapter"], st["r"], st["alpha"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    path = export(model, Tokenizer.load(a.tokenizer), a.out, a.name, a.f32)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
