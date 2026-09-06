"""
Find the memory cliff on this machine.

Training throughput on Apple Silicon rises with batch size until the machine runs
out of unified memory, at which point macOS starts paging to SSD and speed collapses
by 4-10x. Earlier benchmarking bracketed that edge between 14.5 GB and 20 GB but
never located it. This walks the micro-batch size upward until throughput falls off,
and reports the largest size that was still safe.

That number sets the micro-batch for every training run afterwards.

    .venv/bin/python bench/find_cliff.py
"""

import gc
import signal
import subprocess
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- configuration

# Matches the planned hunch-98m shape. The architecture details (RoPE vs learned
# positions, RMSNorm vs LayerNorm) barely move memory, so a representative model
# gives a directly usable answer.
VOCAB, CTX, LAYERS, WIDTH, HEADS = 16384, 1024, 12, 768, 12

BATCHES = [1, 2, 4, 6, 8, 10, 12, 16]   # micro-batch sizes to try, ascending
WARMUP, MEASURE = 3, 8                  # steps discarded, then steps timed
TIMEOUT_S = 120                         # per config; a swapping run must not hang us
CLIFF_RATIO = 0.70                      # hard stop below 70% of best efficiency
PLATEAU = 0.99                          # "as fast as it gets" band, for picking a config

DEV = torch.device("mps")
LOG = "bench/cliff_results.txt"


# ---------------------------------------------------------------- the model

class Block(nn.Module):
    """One transformer block: attention, then a per-token MLP, each with a residual."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        # One matrix produces queries, keys and values at once — cheaper than three.
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        # The MLP widens by 4x, applies a non-linearity, then narrows back.
        self.fc_in = nn.Linear(width, 4 * width, bias=False)
        self.fc_out = nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        # Split the width across heads so each head attends independently.
        shape = lambda t: t.view(B, T, self.heads, C // self.heads).transpose(1, 2)
        # is_causal=True stops a token seeing the future. This kernel never
        # materialises the full attention matrix, which saves a lot of memory.
        att = F.scaled_dot_product_attention(shape(q), shape(k), shape(v), is_causal=True)
        x = x + self.proj(att.transpose(1, 2).contiguous().view(B, T, C))
        return x + self.fc_out(F.gelu(self.fc_in(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, vocab, ctx, layers, width, heads):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)    # token id -> vector
        self.pos = nn.Embedding(ctx, width)      # position -> vector
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        self.head.weight = self.tok.weight       # weight tying: reuse the embedding

    def forward(self, idx, targets):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        # Cross-entropy: how surprised was the model by the token that really came next.
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


# ---------------------------------------------------------------- helpers

class Timeout(Exception):
    pass


signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(Timeout()))


def swap_mb():
    """System swap in use, MB. The ground truth for 'are we paging to disk'."""
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.split("used =")[1].split("M")[0].strip())
    except Exception:
        return float("nan")


def emit(line):
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- measurement

def measure(batch):
    """Time one config. Returns (tflops, tok_s, live_gb, driver_gb, swap_delta) or None."""
    gc.collect()
    torch.mps.empty_cache()
    swap_before = swap_mb()
    signal.alarm(TIMEOUT_S)
    try:
        model = GPT(VOCAB, CTX, LAYERS, WIDTH, HEADS).to(DEV)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

        # Random tokens — we are measuring memory and speed, not learning anything.
        x = torch.randint(0, VOCAB, (batch, CTX), device=DEV)
        y = torch.randint(0, VOCAB, (batch, CTX), device=DEV)

        def step():
            opt.zero_grad(set_to_none=True)
            # bf16 autocast: heavy matrix maths in 16-bit, delicate parts left in 32-bit.
            with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                loss = model(x, y)
            loss.backward()      # compute every gradient
            opt.step()           # apply them

        for _ in range(WARMUP):
            step()
        torch.mps.synchronize()  # MPS is async; force completion before timing

        t0 = time.perf_counter()
        for _ in range(MEASURE):
            step()
        torch.mps.synchronize()
        dt = (time.perf_counter() - t0) / MEASURE
        signal.alarm(0)

        tokens = batch * CTX
        # Standard estimate: 6 FLOPs per parameter per token, plus the attention term.
        flops_per_token = 6 * n_params + 12 * LAYERS * WIDTH * CTX
        result = (
            flops_per_token * tokens / dt / 1e12,
            tokens / dt,
            torch.mps.current_allocated_memory() / 1e9,
            torch.mps.driver_allocated_memory() / 1e9,
            swap_mb() - swap_before,
            n_params,
            dt,
        )
        del model, opt, x, y
        return result
    except Timeout:
        emit(f"  batch {batch:<3} TIMEOUT after {TIMEOUT_S}s — almost certainly swapping")
        return None
    except Exception as e:
        emit(f"  batch {batch:<3} FAILED {type(e).__name__}: {str(e)[:70]}")
        return None
    finally:
        signal.alarm(0)
        gc.collect()
        torch.mps.empty_cache()


def best_tflops_of(rs):
    return max(r[1] for r in rs)


def main():
    open(LOG, "w").close()
    emit(f"find_cliff — {LAYERS}L x {WIDTH}d x {HEADS}h, ctx {CTX}, vocab {VOCAB}")
    emit(f"wired memory limit: {torch.mps.recommended_max_memory()/1e9:.1f} GB")
    emit(f"swap in use at start: {swap_mb():.0f} MB")
    emit("")
    emit(f"{'batch':>5} {'tokens':>7} {'step':>9} {'throughput':>12} "
         f"{'eff':>8} {'live':>8} {'total':>8} {'swap':>9}")
    emit("-" * 74)

    results, best_tok_s = [], 0.0
    wired = torch.mps.recommended_max_memory() / 1e9

    for batch in BATCHES:
        got = measure(batch)
        if got is None:
            emit("")
            emit(f"stopped at batch {batch}: config did not complete")
            break

        tflops, tok_s, live, driver, dswap, n_params, dt = got
        over = " OVER WIRED LIMIT" if driver > wired else ""
        emit(f"{batch:>5} {batch*CTX:>7} {dt*1e3:>7.0f}ms {tok_s:>9.0f}/s "
             f"{tflops:>6.2f}TF {live:>6.2f}GB {driver:>6.2f}GB {dswap:>+7.0f}MB{over}")
        results.append((batch, tflops, tok_s, live, driver))

        # Two independent stop conditions. Throughput falling as the batch GROWS is
        # already wrong -- that is the cliff beginning, even if it is not yet severe.
        if results[:-1] and tok_s < results[-2][2]:
            emit(f"       ^ throughput FELL from batch {results[-2][0]} "
                 f"({results[-2][2]:,.0f} -> {tok_s:,.0f} tok/s) - past the peak")
            break
        if best_tok_s and tflops < CLIFF_RATIO * best_tflops_of(results):
            emit(f"       ^ CLIFF: {tflops:.2f} TF vs best {best_tflops_of(results):.2f} TF")
            break
        best_tok_s = max(best_tok_s, tok_s)

    emit("")
    if last_safe:
        batch, tflops, tok_s, live, driver = last_safe
        accum = max(1, round(262144 / (batch * CTX)))
        emit(f"LARGEST SAFE micro-batch: {batch}  ({batch*CTX:,} tokens per forward pass)")
        emit(f"  throughput {tok_s:,.0f} tok/s at {tflops:.2f} TFLOPS")
        emit(f"  memory {live:.2f} GB live / {driver:.2f} GB including cache")
        emit(f"  -> use accumulation {accum} for a ~262,144-token effective batch")
        emit(f"  -> 1.95B tokens would take {1.95e9/tok_s/3600:.1f} hours "
             f"({1.95e9/tok_s/86400:.2f} days)")
    else:
        emit("No config completed — something is wrong beyond memory pressure.")


if __name__ == "__main__":
    main()
