"""
Choosing the next token from the model's scores.

The model gives a score (logit) for every token in the vocabulary. How we turn those
scores into one choice decides how the text reads:

    temperature          divide the scores by T before softmax. T < 1 sharpens (safer,
                         more repetitive), T > 1 flattens (more varied, more errors),
                         T = 0 means always take the top token (greedy).
    top_k                keep only the k highest-scoring tokens.
    top_p (nucleus)      keep the smallest set of top tokens whose probabilities add up
                         to p. Adapts to the model's confidence: few candidates when it
                         is sure, many when it is not.
    repetition_penalty   make tokens already generated less likely (scores above zero
                         divided by the penalty, below zero multiplied). A small model's
                         favourite failure is looping; this pushes against it.
"""

from __future__ import annotations

import torch


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                top_p: float | None = None, repetition_penalty: float = 1.0,
                seen: torch.Tensor | None = None) -> torch.Tensor:
    """logits: (B, V) for the next position. seen: (B, N) token ids already generated.
    Returns (B, 1) chosen token ids."""
    logits = logits.float().clone()
    if repetition_penalty != 1.0 and seen is not None and seen.numel():
        prev = logits.gather(1, seen)
        logits.scatter_(1, seen, torch.where(prev > 0, prev / repetition_penalty,
                                             prev * repetition_penalty))
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, order = logits.sort(-1, descending=True)
        cum = sorted_logits.softmax(-1).cumsum(-1)
        drop = cum - sorted_logits.softmax(-1) > top_p        # keep the token that crosses p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, order, sorted_logits)
    return torch.multinomial(logits.softmax(-1), 1)
