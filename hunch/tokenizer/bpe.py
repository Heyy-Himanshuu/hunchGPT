"""
Byte-pair encoding (BPE), written from scratch.

The idea: start with the 256 possible bytes as the vocabulary. Find the pair of
neighbouring tokens that appears most often in the training text, give that pair
a new token of its own, and repeat until the vocabulary is the size we want.
Common words end up as single tokens; rare ones are spelled from pieces.

Two details that every production tokenizer (GPT-2, GPT-4, Llama 3) shares:

  * Bytes, not characters. Any text in any language, including emoji, is a sequence
    of bytes, so nothing is ever "unknown".
  * Text is first split into chunks (words, numbers, punctuation runs, spaces) by a
    regex, and merges never cross a chunk boundary. Without this, "dog." and "dog!"
    and "dog?" would all waste vocabulary slots.

Training and the reference encoder here are pure Python, readable and slow.
`fast()` hands the same merges to tiktoken, whose encoder is written in Rust;
tests/test_bpe.py proves the two give identical output.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import regex as re

# GPT-4's split pattern, except numbers split into runs of at most 2 digits
# (GPT-4 uses 3). With only 16k slots, spending ~1000 on 3-digit numbers is wasteful.
SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}"""
    r"""| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

# Reserved now so the vocabulary never has to change later. <|bos|> marks the start
# of every document; the rest are for the chat format in Stage 4.
SPECIAL_TOKENS = [
    "<|bos|>",
    "<|user_start|>", "<|user_end|>",
    "<|assistant_start|>", "<|assistant_end|>",
    "<|system_start|>", "<|system_end|>",
    "<|reserved_0|>",
]


# ----------------------------------------------------------------------------- training

def train(texts: Iterable[str], vocab_size: int, verbose: bool = False) -> list[tuple[int, int]]:
    """Learn merges from `texts`. Returns the merges in order; merge i creates token 256 + i."""
    n_merges = vocab_size - 256 - len(SPECIAL_TOKENS)
    assert n_merges > 0, "vocab_size too small"

    # 1. Count chunks. Identical chunks ("the", " the") are merged identically, so we
    #    only need each distinct chunk once, with how often it occurs.
    pattern = re.compile(SPLIT_PATTERN)
    chunk_counts: Counter[bytes] = Counter()
    for text in texts:
        chunk_counts.update(m.encode("utf-8") for m in pattern.findall(text))
    words = [list(chunk) for chunk in chunk_counts]          # each chunk as token ids
    freqs = list(chunk_counts.values())
    if verbose:
        print(f"distinct chunks: {len(words):,}   total chunks: {sum(freqs):,}")

    # 2. Count every neighbouring pair, and remember which words contain it.
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    where: dict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, (w, f) in enumerate(zip(words, freqs)):
        for pair in zip(w, w[1:]):
            pair_counts[pair] += f
            where[pair].add(wi)

    # A heap gives the most frequent pair quickly. Entries go stale when counts
    # change; stale ones are skipped when popped. Ties go to the smallest pair,
    # which makes training deterministic.
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []
    while len(merges) < n_merges and heap:
        neg, pair = heapq.heappop(heap)
        if pair_counts.get(pair, 0) != -neg or -neg == 0:
            continue                                          # stale entry
        new_id = 256 + len(merges)
        merges.append(pair)

        # 3. Rewrite only the words containing this pair, updating counts as we go.
        changed: set[tuple[int, int]] = set()
        for wi in list(where[pair]):
            w, f = words[wi], freqs[wi]
            for p in zip(w, w[1:]):                            # remove old pairs
                pair_counts[p] -= f
                changed.add(p)
            w = _merge(w, pair, new_id)
            words[wi] = w
            for p in zip(w, w[1:]):                            # add new pairs
                pair_counts[p] += f
                where[p].add(wi)
                changed.add(p)
        del where[pair]
        pair_counts.pop(pair, None)
        changed.discard(pair)
        for p in changed:
            c = pair_counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                pair_counts.pop(p, None)

        if verbose and len(merges) % 1000 == 0:
            print(f"merge {len(merges):>6,} / {n_merges:,}   count {-neg:,}")
    if len(merges) < n_merges:
        import warnings
        warnings.warn(f"text ran out of pairs: learned {len(merges)} of {n_merges} merges")
    return merges


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


# ---------------------------------------------------------------------------- tokenizer

class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for pair, new_id in self.ranks.items():
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        first_special = 256 + len(self.merges)
        self.special = {s: first_special + i for i, s in enumerate(SPECIAL_TOKENS)}
        self.pattern = re.compile(SPLIT_PATTERN)
        self._cache: dict[bytes, list[int]] = {}
        self._fast = None

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special)

    @property
    def bos(self) -> int:
        return self.special["<|bos|>"]

    # -- reference encoder: slow, readable ------------------------------------------
    def encode(self, text: str) -> list[int]:
        """Text to token ids. Special-token strings in `text` are treated as plain text."""
        out: list[int] = []
        for chunk in self.pattern.findall(text):
            b = chunk.encode("utf-8")
            if b not in self._cache:
                self._cache[b] = self._encode_chunk(b)
            out.extend(self._cache[b])
        return out

    def _encode_chunk(self, b: bytes) -> list[int]:
        ids = list(b)
        while len(ids) >= 2:
            # apply whichever available merge was learned earliest
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            ids = _merge(ids, pair, self.ranks[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        inverse = {v: k.encode("utf-8") for k, v in self.special.items()}
        b = b"".join(self.vocab[i] if i in self.vocab else inverse[i] for i in ids)
        return b.decode("utf-8", errors="replace")

    # -- fast encoder: the same merges, run by tiktoken ------------------------------
    def fast(self):
        """A tiktoken Encoding with exactly this vocabulary. Use for bulk data."""
        if self._fast is None:
            import tiktoken
            self._fast = tiktoken.Encoding(
                name="hunch",
                pat_str=SPLIT_PATTERN,
                mergeable_ranks={self.vocab[i]: i for i in range(256 + len(self.merges))},
                special_tokens=self.special,
            )
        return self._fast

    # -- saving ------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "pattern": SPLIT_PATTERN,
            "special_tokens": SPECIAL_TOKENS,
            "merges": self.merges,
        }))

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        d = json.loads(Path(path).read_text())
        assert d["pattern"] == SPLIT_PATTERN and d["special_tokens"] == SPECIAL_TOKENS, \
            "saved tokenizer was made with different settings"
        return cls(d["merges"])
