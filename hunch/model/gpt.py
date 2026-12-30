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


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos: int = 0) -> torch.Tensor:
    """Rotate pairs of numbers in each head by a position-dependent angle. x: (B, H, T, D),
    holding positions pos .. pos+T-1."""
    T = x.shape[2]
    cos, sin = cos[pos:pos + T].to(x.dtype), sin[pos:pos + T].to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


# --------------------------------------------------------------------------- KV cache

class KVCache:
    """Keys and values of every token seen so far, per layer, for fast generation.

    Without a cache, producing token n means running the model over all n tokens again.
    But a past token's key and value never change (attention is causal), so we keep
    them: each new token then costs one position, not n. Memory: 2 x layers x heads x
    context x head_dim numbers per sequence (64 MB in bf16 for hunch-218m)."""

    def __init__(self, cfg: Config, batch: int, device, dtype=torch.float32):
        shape = (batch, cfg.heads, cfg.context, cfg.head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.layers)]
        self.pos = 0                                   # tokens stored so far
        self.size = cfg.context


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

    def forward(self, x, cos, sin, cache: KVCache | None = None, layer: int = 0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        pos = cache.pos if cache is not None else 0
        q, k = apply_rope(q, cos, sin, pos), apply_rope(k, cos, sin, pos)
        if cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)    # (B, H, T, D)
        else:
            cache.k[layer][:, :, pos:pos + T] = k.to(cache.k[layer].dtype)
            cache.v[layer][:, :, pos:pos + T] = v.to(cache.v[layer].dtype)
            k = cache.k[layer][:, :, :pos + T].to(q.dtype)
            v = cache.v[layer][:, :, :pos + T].to(q.dtype)
            if pos == 0:                               # first chunk: ordinary causal attention
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            elif T == 1:                               # one new token sees everything before it
                y = F.scaled_dot_product_attention(q, k, v)
            else:                                      # a chunk after cached tokens
                mask = torch.ones(T, pos + T, dtype=torch.bool, device=x.device).tril(pos)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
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

    def forward(self, x, cos, sin, cache=None, layer=0):
        x = x + self.attn(self.norm1(x), cos, sin, cache, layer)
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

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                cache: KVCache | None = None):
        """idx: (B, T) token ids. Returns scores (B, T, vocab), and the loss if targets given.
        With a cache, idx holds only the new tokens, which follow the cached ones."""
        x = self.embed(idx)
        for i, block in enumerate(self.blocks):
            x = block(x, self.cos, self.sin, cache, i)
        if cache is not None:
            cache.pos += idx.shape[1]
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
        if "quant" in state:                            # a quantized file: unpack the weights
            from hunch.export.quantize import dequantize_state
            state["model"] = dequantize_state(state["quant"])
        model.load_state_dict(state["model"])
        model.step = state["step"]
        return model.eval()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new: int, temperature: float = 1.0,
                 top_k: int | None = None, top_p: float | None = None,
                 repetition_penalty: float = 1.0, stop: int | None = None,
                 use_cache: bool = True) -> torch.Tensor:
        """Append up to `max_new` sampled tokens to idx (B, T); stop early at token `stop`
        (batch of 1). The repetition penalty counts only newly generated tokens."""
        new = list(self.stream(idx, max_new, temperature, top_k, top_p, repetition_penalty,
                               stop, use_cache))
        return torch.cat([idx] + new, dim=1)

    @torch.no_grad()
    def stream(self, idx: torch.Tensor, max_new: int, temperature: float = 1.0,
               top_k: int | None = None, top_p: float | None = None,
               repetition_penalty: float = 1.0, stop: int | None = None,
               use_cache: bool = True):
        """Like generate, but yields each new token (B, 1) as soon as it is sampled."""
        from hunch.model.sample import sample_next
        start = idx.shape[1]
        cache = None
        keep = self.cfg.context // 2              # when the context fills, keep the newest half
        for _ in range(max_new):
            if not use_cache:
                logits = self(idx[:, -self.cfg.context:])[:, -1, :]
            else:
                if cache is None or cache.pos + 1 > cache.size:   # (re)fill from the tokens so far
                    window = idx[:, -(keep if cache is not None else self.cfg.context):]
                    cache = KVCache(self.cfg, idx.shape[0], idx.device, self.embed.weight.dtype)
                    logits = self(window, cache=cache)[:, -1, :]
                else:
                    logits = self(idx[:, -1:], cache=cache)[:, -1, :]
            nxt = sample_next(logits, temperature, top_k, top_p, repetition_penalty,
                              idx[:, start:])
            idx = torch.cat([idx, nxt], dim=1)
            yield nxt
            if stop is not None and nxt.item() == stop:
                break
