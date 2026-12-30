"""
Quantization: store each weight in 8 or 4 bits instead of 32, and measure the cost.

    python -m hunch.export.quantize --ckpt checkpoints/ckpt_016632.pt --bits 8 --out runs/quant/base-int8.pt
    python -m hunch.export.quantize --ckpt runs/sft/sft.pt --bits 4 --group 64 --out runs/quant/sft-int4.pt

Every matrix (each linear layer and the embedding) is split into groups of `group`
numbers along each row. Each group gets one scale, its largest absolute value divided
by the biggest integer we can store (127 for 8 bits, 7 for 4 bits); each number is
stored as round(w / scale). Reading it back gives q * scale: close to w, but not equal.

    32-bit float   873 MB       exact
    8-bit          ~220 MB      error ~ 1/254 of each group's range: usually harmless
    4-bit          ~120 MB      error ~ 1/14 of the range: smaller groups help

Smaller groups mean more scales to store but less error, because one outlier only
spoils the precision of its own group. Two 4-bit numbers are packed into each byte.
Norm weights (vectors of 1024) stay in 16-bit: they are tiny and sensitive.

The quantized file loads with GPT.from_checkpoint like any other: it is dequantized
on load, so this saves disk and download size, not memory or time while running.
Running directly on low-bit weights needs dedicated kernels (what llama.cpp provides).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def quantize(w: torch.Tensor, bits: int, group: int) -> dict:
    """Symmetric round-to-nearest quantization of a 2-D tensor, per row-group."""
    rows, cols = w.shape
    group = group if group and group < cols else cols
    assert cols % group == 0, f"{cols} columns do not split into groups of {group}"
    qmax = 2 ** (bits - 1) - 1                               # 127 or 7
    g = w.float().reshape(rows, cols // group, group)
    scale = (g.abs().amax(-1, keepdim=True) / qmax).clamp(min=1e-12)
    q = (g / scale).round().clamp(-qmax, qmax).to(torch.int8).reshape(rows, cols)
    if bits == 4:                                           # two numbers per byte
        u = (q + 8).to(torch.uint8)                         # -7..7  ->  1..15
        q = u[:, 0::2] | (u[:, 1::2] << 4)
    return {"q": q, "scale": scale.squeeze(-1).half(), "bits": bits, "group": group,
            "shape": (rows, cols)}


def dequantize(p: dict) -> torch.Tensor:
    rows, cols = p["shape"]
    q = p["q"]
    if p["bits"] == 4:
        lo, hi = (q & 0x0F).to(torch.int8) - 8, (q >> 4).to(torch.int8) - 8
        q = torch.stack([lo, hi], -1).reshape(rows, cols)
    g = q.float().reshape(rows, cols // p["group"], p["group"])
    return (g * p["scale"].float().unsqueeze(-1)).reshape(rows, cols)


def quantize_state(state: dict, bits: int, group: int) -> dict:
    return {k: (quantize(v, bits, group) if v.ndim == 2 else v.half()) for k, v in state.items()}


def dequantize_state(qstate: dict) -> dict:
    return {k: (dequantize(v) if isinstance(v, dict) else v.float()) for k, v in qstate.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--bits", type=int, choices=(4, 8), default=8)
    p.add_argument("--group", type=int, default=0, help="numbers per scale; 0 = whole row")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    state = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    out = {"step": state["step"], "config": state["config"],
           "quant": quantize_state(state["model"], a.bits, a.group),
           "quant_info": {"bits": a.bits, "group": a.group, "source": a.ckpt}}
    for k in ("sft", "dpo"):
        if k in state:
            out[k] = state[k]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    err = max((dequantize(q) - state["model"][k].float()).abs().max().item()
              for k, q in out["quant"].items() if isinstance(q, dict))
    print(f"{a.out}: {Path(a.out).stat().st_size / 1e6:.0f} MB "
          f"(from {Path(a.ckpt).stat().st_size / 1e6:.0f} MB), largest weight error {err:.4f}")


if __name__ == "__main__":
    main()
