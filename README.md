# hunchGPT

A language model built from scratch on a laptop, for free — tokenizer, training
loop, evaluation, quantization and serving, all written rather than imported.

Named for what a next-token predictor actually emits.

> **The point is the pipeline, not the model.** A 97.5M-parameter model is not going
> to be useful. Building every layer of one, and understanding why each number is
> what it is, is the deliverable.

**Status:** Stage 0 — environment and benchmarking done, tokenizer next.

---

## Target

| | |
|---|---|
| Parameters | 97.5M |
| Training tokens | 1.95B (FineWeb-Edu) |
| Hardware | MacBook Pro, M5 Pro, 24 GB unified memory |
| Wall clock | ~2.26 days, measured |
| Cost | $0 |
| Goal | beat GPT-2 124M on HellaSwag with fewer parameters |

That last one is a fair fight rather than a stretch: FineWeb-Edu is far better
filtered than GPT-2's WebText, and at this scale data quality beats parameter count.

---

## Architecture

A decoder-only transformer. Modern where it matters, conventional where being clever
would only add risk.

### Shape

| | | |
|---|---|---|
| Layers | 12 | |
| Model width (`d_model`) | 768 | |
| Attention heads | 12 | head dim 64 |
| Context length | 1024 tokens | ~750 words |
| Vocabulary | 16,384 | BPE, trained on our own corpus |
| MLP expansion | 4× | 3072 hidden |
| Biases | none | standard in modern LLMs; they buy nothing |

### One block

```
        ┌──────────────── attention ─────────────────┐   ┌────── MLP ──────┐

  x ──┬─► RMSNorm ─► QKV ─► QK-norm ─► SDPA ─► out ──► + ─┬─► RMSNorm ─► W_in
      │                     (causal)                  ▲   │       ↓
      │                                               │   │     ReLU²
      └───────────────── residual ────────────────────┘   │       ↓
                                                          │     W_out
                                                          └──────► + ──► x'
```

The two `+` are residual connections — each sub-block *adds* to its input rather than
replacing it, which is what keeps gradients flowing through all 12 layers.

### Parameter budget

```
  12 layers × (4·d²  attention  +  8·d²  MLP)     84,934,656
  token embedding  16,384 × 768                   12,582,912
  RMSNorm + QK-norm parameters                        20,736
                                                 ─────────────
                                                    97,538,304
```

Weight tying means the output projection reuses the embedding table, so it costs
nothing. Untying would add 12.6M parameters — one of the Stage 2 ablations.

At 16 bytes per parameter (fp32 weights, gradients, and both AdamW moment buffers)
that is **1.56 GB** of optimizer state. Measured on the real thing: 1.57 GB.

### Settled choices

| Choice | Why |
|---|---|
| **RoPE** | Position encoded by rotating query/key vectors. Relative distance falls out of the maths, and no positional embedding table is needed. |
| **RMSNorm, pre-norm** | Cheaper than LayerNorm, works as well. Normalising *before* each sub-block rather than after is what makes deep stacks trainable. |
| **QK-norm** | Normalises queries and keys before they meet. Stops attention scores running away, which is what permits a higher learning rate. |
| **ReLU²** | nanochat's own testing preferred it over SwiGLU, and it is cheaper. Still ablated rather than assumed. |
| **Logit soft-capping ±15** | Keeps any single output score from dominating. Cheap stability. |
| **Zero-init output projections** | Each block starts as a no-op and learns its way out. Improves hyperparameter transfer across scales. |
| **Vocabulary a multiple of 64** | Hardware likes aligned shapes. 16,384 already qualifies. |
| **Fused QKV** | One wide matrix multiply instead of three narrow ones. Same maths, fewer kernel launches. |
| **SDPA, `is_causal=True`** | PyTorch's fused attention never materialises the full `T×T` matrix — over a gigabyte saved at batch 8. |

### Open, to be settled by measurement in Stage 2

Each of these is run at nano scale across **three seeds**, because seed-to-seed noise
is comparable to the effects being measured — a single run proves nothing.

| Question | Cost of getting it wrong |
|---|---|
| ReLU² vs SwiGLU | small; both are reasonable |
| Tied vs untied embeddings | 12.6M parameters |
| Muon vs AdamW | reported ~2× step efficiency, so potentially a day of wall clock |

### Rejected: grouped-query attention

GQA is standard in larger models, and the plan originally assumed it. Working out the
arithmetic changed the decision:

| | Parameters | KV cache, 1 seq @ 1024 ctx |
|---|---|---|
| **MHA — 12 kv heads** | **97.5M** | 37.7 MB |
| GQA — 4 kv heads | 88.1M | 12.6 MB |
| GQA — 2 kv heads | 85.7M | 11.4 MB |

GQA exists to shrink the KV cache for long contexts and large batches at inference.
At 1024 tokens on a 97.5M model, that cache is 38 MB — a rounding error. Paying 9.4M
parameters of real capacity to save 25 MB is a bad trade at this scale.

It still gets implemented and measured in Stage 2, because understanding it is part
of the point. It just does not ship in the base model.

### Training configuration

| | | |
|---|---|---|
| Precision | bf16 autocast | 25.3 vs 6.0 TFLOPS against fp32 — measured |
| Micro-batch | 8 | 8,192 tokens/pass, 14.52 GB — measured safe |
| Gradient accumulation | 32 | 262,144 tokens per optimizer step |
| Total steps | 7,439 | to reach 1.95B tokens |
| Optimizer | Muon (2D matrices) + AdamW (embeddings, head) | applying Muon to *everything* diverges |
| Learning rate | peak 6e-4, 150-step warmup | |
| Schedule | warmup → stable → decay | not cosine: a WSD run can be extended without restarting |
| Weight decay | 0.1 | |
| Gradient clipping | 1.0 | one freak batch should not undo hours |

---

## Measured constraints

Everything above is shaped by one number, found by `bench/find_cliff.py`.

This machine reports a **Metal wired memory limit of 19.1 GB**. Cross it and macOS
begins paging to SSD — training does not crash, it just becomes glacial.

```
batch  tokens      step   throughput      eff    total
    4    4096     418ms      9801/s   6.89TF   7.94GB
    6    6144     617ms      9962/s   7.01TF  11.16GB
    8    8192     821ms      9981/s   7.02TF  14.52GB   ← chosen
   10   10240    1024ms      9997/s   7.03TF  18.14GB
   12   12288    1340ms      9170/s   6.45TF  20.35GB   ← over the limit
   16                    TIMEOUT after 120s
```

Two things fall out of this table:

**Throughput plateaus at batch 6.** Batches 6, 8 and 10 are within 0.35% of each
other, so the question is not "how large can we go" but "what is the cheapest way to
reach the plateau". Batch 8 sits at 99.8% of peak with 4.6 GB of headroom, and
divides 262,144 exactly.

**Batch 12 is already past the edge.** Throughput *fell* while the batch grew. That is
the failure signature regardless of how mild it looks.

One MPS-specific hazard worth stating loudly: **Metal compiles a separate GPU kernel
for every distinct tensor shape and never evicts them.** Variable-length inputs leak
memory indefinitely. Every shape in this project is fixed — constant sequence length,
constant batch size, padding rather than variation.

---

## Build ladder

Smallest first. A bug found in a two-hour run costs two hours; the same bug found
forty hours into the main run costs forty. Stages 01 and 02 exist so that nothing is
being exercised for the first time when the expensive run starts.

| | Stage | Output | Time |
|---|---|---|---|
| **00** | environment, tokenizer, data pipeline | 16k BPE vocab, sharded `uint16` tokens | — |
| **01** | nano — 16.9M params on TinyStories | a model that demonstrably learns | ~1.9 hrs |
| **02** | micro — 33.6M, architecture ablations | design choices settled by measurement | ~1.9 hrs × 3 seeds |
| **03** | **pretrain — 97.5M over 1.95B tokens** | **base model** | **~2.26 days** |
| **04** | supervised finetuning on SmolTalk | an assistant that answers questions | ~4–8 hrs |
| **05** | quantization, KV cache, serving | int8/int4 + GGUF builds | — |
| **06** | publish to HuggingFace | weights, model card, demo | — |

Stages 03 and 04 correspond to pretraining and finetuning in the standard LLM
pipeline. Reinforcement learning — the third stage in production models — is out of
budget and deliberately skipped.

---

## Repository

```
hunchGPT/
├── hunch/              the package
│   ├── tokenizer/      BPE, written from scratch
│   ├── data/           download, shard, memory-mapped loader
│   ├── model/          config, attention, transformer, KV cache
│   ├── train/          loop, schedule, checkpointing, profiling
│   ├── eval/           perplexity, benchmark harness
│   ├── post/           SFT, chat template, LoRA
│   └── export/         HuggingFace format, GGUF, quantization
├── bench/              find_cliff.py and its results
├── configs/            nano.yaml, micro.yaml, hunch-98m.yaml
└── reference/          build plan, glossary, pipeline explainer
```

Runtime output — `data/`, `checkpoints/`, `runs/` — is generated, not authored, and
stays out of version control. A single checkpoint would also exceed GitHub's 100 MB
file limit.

## Setup

```bash
git clone git@github.com:Heyy-Himanshuu/hunchGPT.git
cd hunchGPT
uv venv --python 3.13 .venv
uv pip install -e .

.venv/bin/python bench/find_cliff.py      # find your own memory cliff
```

Clone over SSH. HTTPS resolves to a different GitHub identity on the development
machine and is rejected with a 403.

## Reference

Three documents in [`reference/`](reference/), written to be read in this order:

- **`llm-pipeline.html`** — how ChatGPT-class models are built, end to end
- **`build-plan.html`** — the full plan, with every measured number and its provenance
- **`glossary.html`** — every term used here, explained from zero, filterable

## Acknowledgements

The approach follows Andrej Karpathy's nanoGPT and nanochat, and the *Deep Dive into
LLMs like ChatGPT* lecture. Architecture and optimizer choices draw on
`modded-nanogpt` and its speedrun reproductions, and on HuggingFace's SmolLM2
data-centric training report.
