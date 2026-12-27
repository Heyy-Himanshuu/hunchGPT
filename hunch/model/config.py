"""
The numbers that define the model's shape.

Everything else reads these. Changing the model means changing this file, which is
how the same code can run a tiny 16.9M version and the real 218M one.
"""

from dataclasses import dataclass


@dataclass
class Config:
    vocab_size: int      # how many different tokens exist
    width: int           # how many numbers represent each token
    context: int         # how many tokens the model can look at once
    layers: int          # how many blocks stacked on top of each other
    heads: int           # how many ways it pays attention at once


# The smallest useful settings. We train this one first.
NANO = Config(vocab_size=70, width=384, context=512, layers=6, heads=6)

# The real target. Same code, bigger numbers.
HUNCH_218M = Config(vocab_size=16384, width=1024, context=1024, layers=16, heads=16)
