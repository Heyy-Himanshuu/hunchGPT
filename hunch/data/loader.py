"""
Feed token shards to the model as fixed-size batches.

Every batch has exactly the same shape, (batch, context). Fixed shapes matter twice:
on the Mac, Metal compiles a kernel per distinct shape and never frees it; on CUDA,
torch.compile recompiles on any shape change.

Each row is a random window of context + 1 tokens: the first `context` are the input,
the same window shifted by one is the target. Shards are memory-mapped, so the OS
reads only the bytes actually used and nothing is loaded up front.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class TokenLoader:
    def __init__(self, data_dir: str | Path, split: str, batch: int, context: int,
                 device: str = "cpu", seed: int = 0, rank: int = 0, world: int = 1):
        data_dir = Path(data_dir)
        meta = json.loads((data_dir / "meta.json").read_text())
        names = [s for s in meta["shards"] if s.startswith(split + "_")]
        # With several GPUs each takes its own shards, so no two see the same data.
        names = names[rank::world] or names
        self.shards = [np.memmap(data_dir / n, dtype=np.uint16, mode="r") for n in names]
        self.sizes = np.array([len(s) for s in self.shards], dtype=np.int64)
        self.batch, self.context, self.device = batch, context, device
        self.rng = np.random.default_rng(seed + 1000 * rank)

    @property
    def tokens(self) -> int:
        return int(self.sizes.sum())

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = self.batch, self.context
        # pick shards in proportion to their size, then a random start in each
        which = self.rng.choice(len(self.shards), size=B, p=self.sizes / self.sizes.sum())
        rows = np.empty((B, T + 1), dtype=np.int64)
        for r, s in enumerate(which):
            start = self.rng.integers(0, self.sizes[s] - T - 1)
            rows[r] = self.shards[s][start:start + T + 1]
        xy = torch.from_numpy(rows)
        if self.device.startswith("cuda"):
            xy = xy.pin_memory().to(self.device, non_blocking=True)
        else:
            xy = xy.to(self.device)
        return xy[:, :-1], xy[:, 1:]

    def state(self) -> dict:
        """For checkpoints: resuming continues the same random sequence."""
        return {"rng": self.rng.bit_generator.state}

    def load_state(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng"]
