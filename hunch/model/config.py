"""
The numbers that define the model's shape.

Everything else reads these. Changing the model means changing this file, which is
how the same code runs a tiny smoke-test model and the real 218M one.
"""

from dataclasses import dataclass


@dataclass
class Config:
    vocab_size: int = 16_384     # how many different tokens exist
    width: int = 1024            # how many numbers represent each token (d_model)
    context: int = 1024          # how many tokens the model can look at once
    layers: int = 16             # how many blocks stacked on top of each other
    heads: int = 16              # how many ways it pays attention at once
    mlp_ratio: int = 4           # MLP hidden size = width * mlp_ratio
    softcap: float = 15.0        # output scores squashed into (-15, 15)
    rope_base: float = 10_000.0  # how fast RoPE's rotation angles change with position

    @property
    def head_dim(self) -> int:
        assert self.width % self.heads == 0
        return self.width // self.heads


# Tiny: for tests and the first smoke run. Same code, small numbers.
TINY = Config(width=128, context=256, layers=2, heads=2)

# Small: a real but quick model, for checking that loss falls on actual data.
NANO = Config(width=384, context=512, layers=6, heads=6)

# The real target: 218,139,648 parameters.
HUNCH_218M = Config()

PRESETS = {"tiny": TINY, "nano": NANO, "218m": HUNCH_218M}
