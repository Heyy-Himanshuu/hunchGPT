"""
hunch: a decoder-only transformer.

    tokens -> embedding -> 16 x Block -> RMSNorm -> (tied) output layer -> soft-cap -> scores

    Block:  x = x + Attention(RMSNorm(x))        tokens exchange information
            x = x + MLP(RMSNorm(x))              each token "thinks" on its own

Design choices (see README for why): RoPE, pre-norm RMSNorm, QK-norm, ReLU^2 MLP,
no biases, fused QKV, PyTorch's fused causal attention (SDPA), tied embeddings,
logit soft-capping, and output projections that start at zero so each block begins
as a no-op and learns its way out.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hunch.model.config import Config


# ------------------------------------------------------------------------------- RoPE

def rope_tables(cfg: Config, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin of the rotation angle for every (position, frequency): shape (T, head_dim/2)."""
    half = cfg.head_dim // 2
    freqs = 1.0 / (cfg.rope_base ** (torch.arange(half, device=device).float() / half))
    angles = torch.outer(torch.arange(cfg.context, device=device).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of numbers in each head by a position-dependent angle. x: (B, H, T, D)."""
    T = x.shape[2]
    cos, sin = cos[:T].to(x.dtype), sin[:T].to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


# ----------------------------------------------------------------------------- layers

class RMSNorm(nn.RMSNorm):
    """nn.RMSNorm, but its weight follows the input's dtype, so under bf16 autocast
    PyTorch can use its fused kernel instead of a slower mixed-dtype path."""
    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.heads, self.head_dim = cfg.heads, cfg.head_dim
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)    # fused Q, K, V
        self.proj = nn.Linear(cfg.width, cfg.width, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim)                          # QK-norm
        self.k_norm = RMSNorm(cfg.head_dim)
        self.proj.is_output_proj = True                                 # zero-init

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)    # (B, H, T, D)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.up = nn.Linear(cfg.width, cfg.mlp_ratio * cfg.width, bias=False)
        self.down = nn.Linear(cfg.mlp_ratio * cfg.width, cfg.width, bias=False)
        self.down.is_output_proj = True                                 # zero-init

    def forward(self, x):
        return self.down(F.relu(self.up(x)).square())                  # ReLU^2


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1, self.attn = RMSNorm(cfg.width), Attention(cfg)
        self.norm2, self.mlp = RMSNorm(cfg.width), MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


# ------------------------------------------------------------------------------ model

class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.width)
        # The output layer reuses the embedding table (weight tying): no extra dials.
        cos, sin = rope_tables(cfg)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            if getattr(m, "is_output_proj", False):
                nn.init.zeros_(m.weight)
            else:
                nn.init.normal_(m.weight, std=m.in_features ** -0.5)
        elif isinstance(m, nn.Embedding):
            # small, so tied output scores start near-uniform (loss ~ log vocab)
            nn.init.normal_(m.weight, std=m.embedding_dim ** -0.5)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (B, T) token ids. Returns scores (B, T, vocab), and the loss if targets given."""
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        x = self.norm(x)
        logits = F.linear(x, self.embed.weight) * self.cfg.width ** -0.5
        cap = self.cfg.softcap
        logits = cap * torch.tanh(logits.float() / cap)                 # soft-cap, in fp32
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @classmethod
    def from_checkpoint(cls, path, device="cpu") -> "GPT":
        """Load a model saved by hunch.train.train (optimizer state is ignored)."""
        from hunch.model.config import PRESETS
        state = torch.load(path, map_location=device, weights_only=False)
        model = cls(PRESETS[state["config"]["model"]]).to(device)
        model.load_state_dict(state["model"])
        model.step = state["step"]
        return model.eval()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new: int, temperature: float = 1.0,
                 top_k: int | None = None) -> torch.Tensor:
        """Append `max_new` sampled tokens to idx (B, T). Simple version: no KV cache yet."""
        for _ in range(max_new):
            logits = self(idx[:, -self.cfg.context:])[:, -1, :]
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    kth = torch.topk(logits, top_k).values[:, -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(torch.softmax(logits, -1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
