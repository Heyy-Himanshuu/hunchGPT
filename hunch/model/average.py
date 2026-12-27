"""
A model that averages every token it has seen so far, then predicts the next one.

The first model that uses more than one token of context. It gives every earlier
token equal weight and ignores their order, which are exactly the two things
attention will later fix.
"""

import torch
import torch.nn as nn


class AverageModel(nn.Module):
    def __init__(self, vocab_size, width):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, width)       # token id -> row of `width` numbers
        self.to_logits = nn.Linear(width, vocab_size)      # row -> one logit per possible next token

    def forward(self, ids):                                # ids: (batch, chunk_length)
        x = self.embed(ids)                                # (batch, chunk_length, width)
        T = ids.shape[1]
        weights = torch.tril(torch.ones(T, T, device=ids.device))
        weights = weights / weights.sum(dim=1, keepdim=True)
        x = weights @ x                                    # running average at every position
        return self.to_logits(x)                           # (batch, chunk_length, vocab_size)
