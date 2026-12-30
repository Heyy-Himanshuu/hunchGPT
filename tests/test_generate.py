"""KV cache gives the same scores as recomputing; sampling controls do what they say."""

import torch

from hunch.model.config import Config
from hunch.model.gpt import GPT, KVCache
from hunch.model.sample import sample_next

CFG = Config(vocab_size=300, width=64, context=32, layers=2, heads=4)


def model():
    torch.manual_seed(0)
    m = GPT(CFG).eval()
    for p in m.parameters():                 # zero-init output layers would hide bugs
        p.data.normal_(0, 0.05)
    return m


def test_cache_matches_full_forward_token_by_token():
    m, x = model(), torch.randint(0, 300, (2, 20))
    full = m(x)
    cache = KVCache(CFG, 2, "cpu")
    steps = [m(x[:, t:t + 1], cache=cache) for t in range(20)]
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5)


def test_cache_matches_with_chunks():
    """Prefill 7, then a chunk of 5 (needs the offset causal mask), then single tokens."""
    m, x = model(), torch.randint(0, 300, (1, 16))
    full = m(x)
    cache = KVCache(CFG, 1, "cpu")
    parts = [m(x[:, :7], cache=cache), m(x[:, 7:12], cache=cache)]
    parts += [m(x[:, t:t + 1], cache=cache) for t in range(12, 16)]
    assert cache.pos == 16
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-5)


def test_greedy_generation_same_with_and_without_cache():
    m, x = model(), torch.randint(0, 300, (1, 5))
    a = m.generate(x, 20, temperature=0, use_cache=True)
    b = m.generate(x, 20, temperature=0, use_cache=False)
    assert torch.equal(a, b)


def test_generation_past_the_context_keeps_going():
    m = model()
    out = m.generate(torch.randint(0, 300, (1, 5)), 60, temperature=0)   # context is 32
    assert out.shape == (1, 65)


def test_stop_token_ends_generation():
    m, x = model(), torch.randint(0, 300, (1, 5))
    first = m.generate(x, 1, temperature=0)[0, -1].item()
    out = m.generate(x, 20, temperature=0, stop=first)
    assert out.shape[1] == 6 and out[0, -1].item() == first


def test_top_k_and_top_p_restrict_the_choice():
    torch.manual_seed(0)
    logits = torch.tensor([[5.0, 4.0, 1.0, 0.0, -1.0]])
    picks = {sample_next(logits, 1.0, top_k=2).item() for _ in range(200)}
    assert picks <= {0, 1}
    # p(token 0) ~ 0.71: with top_p 0.5 only token 0 survives
    assert {sample_next(logits, 1.0, top_p=0.5).item() for _ in range(100)} == {0}


def test_repetition_penalty_moves_greedy_off_a_seen_token():
    logits = torch.tensor([[3.0, 2.9, 0.0]])
    assert sample_next(logits, 0).item() == 0
    assert sample_next(logits, 0, repetition_penalty=1.5, seen=torch.tensor([[0]])).item() == 1
