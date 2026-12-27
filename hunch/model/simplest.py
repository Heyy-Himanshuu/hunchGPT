"""
The smallest thing that is genuinely a language model.

The trick: make the embedding table as wide as the vocabulary is tall.

A normal embedding gives each character 384 numbers describing it. But if we give
each character exactly one number per POSSIBLE NEXT CHARACTER, then looking up a
row hands us the guess directly. Row for 'L' = how strongly we expect each of the
70 characters to follow 'L'.

No layers. No attention. One lookup. It is traditionally called a bigram model,
from bi (two) and gram (item), because it only ever looks at one character to
guess the next.
"""

import torch.nn as nn


class SimplestModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # vocab_size rows, vocab_size numbers in each row
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, ids):
        """ids in, one score per possible next character out."""
        return self.table(ids)
