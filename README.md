# hunchGPT

A 218M-parameter language model built from scratch: tokenizer, model, training loop,
evaluation, chat fine-tuning, quantization, a KV cache and a llama.cpp port, all written
rather than imported.

Named for what a next-token predictor actually emits.

> **The point is the pipeline, not the model.** A 218M model is not going to be useful.
> Building every layer of one, and measuring why each number is what it is, is the
> deliverable.

**Weights:** [huggingface.co/himanshuurathii/hunch-218m](https://huggingface.co/himanshuurathii/hunch-218m)

```bash
pip install git+https://github.com/Heyy-Himanshuu/hunchGPT
```

```python
from hunch import load, reply
model, tok = load("himanshuurathii/hunch-218m")
print(reply(model, tok, [{"role": "user", "content": "Who are you?"}], top_p=0.9, repetition_penalty=1.15))
# I'm hunch, a small language model.
```

---

## Results

![hunch-218m against GPT-2, GPT-2 Medium, OPT-125M and Pythia-160M on four benchmarks](assets/benchmarks.png)

Every model above was scored by the same code on one MacBook ([`hunch/eval/suite.py`](hunch/eval/suite.py)):
zero-shot, fp32, base models, full test sets. Numbers copied from different papers are not
comparable, since each used its own prompts and normalisation, so every model was re-measured.

| | hunch 218M | GPT-2 124M | GPT-2 Medium 355M | OPT 125M | Pythia 160M |
|---|---|---|---|---|---|
| HellaSwag | 34.7 | 29.7 | **38.3** | 29.9 | 29.2 |
| Winogrande | 51.6 | 50.4 | **53.0** | 51.4 | 52.5 |
| ARC-Easy | **46.5** | 38.4 | 42.4 | 38.7 | 38.8 |
| LAMBADA | 33.7 | 33.7 | **43.9** | 38.9 | 35.7 |
| **Average** | 41.6 | 38.1 | **44.4** | 39.7 | 39.0 |
| Training tokens | 4.36B | undisclosed | undisclosed | 180B | 300B |

- **Beats GPT-2 124M** on three benchmarks and ties on LAMBADA (the two models get
  different passages right; the totals happen to match). hunch is also larger: 218M against 124M.
- **Best average of the models under 200M**, on 40–70× fewer training tokens than OPT and Pythia.
- **GPT-2 Medium (355M, 1.6× larger) still wins overall**; hunch leads it only on ARC-Easy.
- Winogrande is close to chance (50%) for all five: it is too hard at this scale.

```bash
uv run --with transformers python -m hunch.eval.suite --model gpt2 --out runs/suite/gpt2.json   # or --model hunch
uv run python scripts/benchmark_table.py                                                        # redraws the image
```

### The model in numbers

| | |
|---|---|
| Parameters | 218,139,648 |
| Pre-training | 4.36B tokens of FineWeb-Edu, ~8 h on one RTX PRO 6000 (96 GB) |
| Final validation loss | 2.744 |
| **HellaSwag** (acc_norm, all 10,042) | **34.7%**, against GPT-2 124M's 29.7% and chance at 25% |
| Chat | SFT on smol-smoltalk (val loss 2.04 → 1.35) + an identity LoRA |
| int8 / int4 weights | 34.7% / 34.1% HellaSwag (int8 is free) |
| llama.cpp, Q4_K_M | 143 MB, 684 tokens/s on an M5 Pro MacBook (PyTorch: 212) |

What it is like to talk to: fluent, knows what it is, and wrong about facts with
complete confidence. Asked why the sky is blue, it explains that the atmosphere's gases
are blue.

---

## The pipeline

| Stage | What was built | Where |
|---|---|---|
| **0 · Tokenizer & data** | byte-level BPE from scratch (16,384 tokens, 4.34 bytes/token), a fast encoder checked identical to it, sharded `uint16` FineWeb-Edu, a memory-mapped loader | `hunch/tokenizer`, `hunch/data` |
| **1 · Model & loop** | the transformer, Muon + AdamW, warmup–stable–decay schedule, bf16, gradient accumulation, bit-exact resume | `hunch/model`, `hunch/train` |
| **2 · Pre-training** | one run on a rented GPU; survived losing the box mid-run by resuming from a local checkpoint | `scripts/daytona.py` |
| **3 · Evaluation** | HellaSwag, zero-shot, length-normalised; a four-benchmark suite that scores hunch and any Hugging Face model with the same code | `hunch/eval` |
| **4 · Post-training** | chat format with reply-only loss, SFT, LoRA, DPO | `hunch/post` |
| **5 · Inference** | temperature / top-k / top-p / repetition penalty, KV cache, int8/int4 quantization, GGUF + a new llama.cpp architecture | `hunch/model`, `hunch/export`, `llama.cpp/` |
| **6 · Publishing** | safetensors on the Hugging Face Hub, model card, a local Gradio chat demo | `hunch/hub.py`, `hf/`, `space/` |

[`PLAN.md`](PLAN.md) has every step with its measured numbers.

### Findings worth the time

- **LoRA forgets without replay.** Teaching the model its name on templated identity Q&As
  made it answer "218 million parameters" to *What is the capital of France?*. Mixing in the
  model's own answers to everyday questions fixed it: 4.2M trainable parameters, a
  16.8 MB adapter, one minute on a laptop.
- **DPO helped the metric and hurt the model.** Held-out preference accuracy rose from
  50% to 67.5%, but answers got longer, and at 218M longer means repetitive (one answer
  went from 25 to 152 words). Preferred answers in UltraFeedback tend to be longer, and
  DPO learns that. The SFT model ships instead.
- **int8 costs nothing; int4 costs half a point.** Per-group scales barely beat per-row:
  these weights have few outliers (quantization error is a flat ~9.7% across layers).
- **The KV cache is exact in fp32** and differs in bf16 only at genuine ties. 2.3x faster
  at 400 tokens, no gain at 100.
- **Sampling matters at this size.** With greedy decoding 22% of 4-word phrases are repeats;
  temperature 0.7, top-p 0.9 and a 1.15 repetition penalty bring it to 0%.

---

## Architecture

| | | |
|---|---|---|
| Layers | 16 | |
| Width (`d_model`) | 1024 | |
| Attention heads | 16 | head size 64, full multi-head (no GQA) |
| Context | 1024 tokens | |
| Vocabulary | 16,384 | our own BPE |
| MLP | 4×, ReLU², no gate | |
| Biases | none | |

```
        ┌──────────────── attention ─────────────────┐   ┌────── MLP ──────┐

  x ──┬─► RMSNorm ─► QKV ─► QK-norm ─► RoPE ─► SDPA ─► out ─► + ─┬─► RMSNorm ─► up
      │                                         (causal)       ▲   │             ↓
      │                                                        │   │           ReLU²
      └──────────────────────── residual ──────────────────────┘   │             ↓
                                                                    │           down
                                                                    └────────────► + ──► x'
```

```
  16 layers × (4·d² attention + 8·d² MLP)     201,326,592
  token embedding 16,384 × 1024                16,777,216
  RMSNorm + QK-norm weights                        35,840
                                              ─────────────
                                              218,139,648
```

| Choice | Why |
|---|---|
| **RoPE** | position as a rotation of queries and keys; relative distance falls out of the maths |
| **Pre-norm RMSNorm** | cheaper than LayerNorm; normalising before each block keeps deep stacks trainable |
| **QK-norm** | stops attention scores running away, which permits a higher learning rate |
| **ReLU²** | cheaper than SwiGLU and as good at this scale (nanochat's finding) |
| **Tied embeddings** | the output layer reuses the input table: 16.8M parameters saved |
| **Logit soft-cap ±15** | no single score can dominate; cheap stability |
| **Zero-init output projections** | each block starts as a no-op and learns its way out |
| **No GQA** | GQA shrinks the KV cache, which is 64 MB here: not worth the capacity |

### Training settings

| | |
|---|---|
| Tokens per step | 262,144 (micro-batch 32 × 1024 × 8 accumulation) |
| Steps | 16,632 |
| Optimizer | Muon (matrices, lr 0.02) + AdamW (embeddings and norms, lr 0.006) |
| Schedule | 150-step warmup, stable, last 20% linear decay |
| Precision | bf16 autocast, `torch.compile` |
| Gradient clipping | 1.0 |

### Running in llama.cpp

Stock llama.cpp has no architecture matching hunch, so [`llama.cpp/hunch.patch`](llama.cpp/hunch.patch)
adds one (190 lines): Qwen3-style QK-norm attention, NEOX RoPE, an ungated ReLU² MLP, a
tanh soft-cap, and a tokenizer split rule that groups digits in twos. The converter
([`hunch/export/gguf.py`](hunch/export/gguf.py)) folds the model's width^-0.5 logit scale
into the final norm, so the graph needs no extra step. Tokenization and 60 greedy tokens
match PyTorch exactly.

```bash
bash llama.cpp/build.sh                                  # clone, patch, build
python -m hunch.export.gguf --adapter runs/lora/adapter.pt --out hunch-f16.gguf   # SFT + identity LoRA
third_party/llama.cpp/build/bin/llama-quantize hunch-f16.gguf hunch-q4_k_m.gguf Q4_K_M
```

---

## Repository

```
hunchGPT/
├── hunch/              the package
│   ├── tokenizer/      BPE, written from scratch
│   ├── data/           download, shard, memory-mapped loader
│   ├── model/          config, transformer, KV cache, sampling
│   ├── train/          training loop, schedule, checkpoints
│   ├── eval/           HellaSwag, the four-benchmark suite
│   ├── post/           chat format, SFT, DPO, LoRA, identity data
│   ├── export/         quantization, GGUF
│   └── hub.py          Hugging Face save/load
├── tests/              71 tests
├── llama.cpp/          the hunch architecture as a patch, and a build script
├── hf/                 the model card
├── space/              a Gradio chat demo: uv run --with gradio python space/app.py
├── scripts/            GPU box control, the benchmark table, concept demos
├── assets/             images for this README
├── bench/              the Mac's memory cliff
└── reference/          build plan, glossary, pipeline explainer
```

`data/`, `checkpoints/`, `runs/` and `third_party/` are generated and stay out of git.

## Setup

```bash
git clone https://github.com/Heyy-Himanshuu/hunchGPT.git
cd hunchGPT
uv sync
uv run pytest -q
uv run python -m hunch.post.chat --ckpt runs/sft/sft.pt     # after training, or use load() above
```

The pre-training and SFT runs need a large GPU. Everything else (tests, LoRA, evaluation,
quantization, llama.cpp) runs on a 24 GB MacBook. On Apple silicon, `bench/find_cliff.py`
finds the batch size where Metal starts paging to disk (19.1 GB on the development
machine): past it training does not crash, it crawls.

## Acknowledgements

The approach follows Andrej Karpathy's nanoGPT and nanochat and his *Deep Dive into LLMs
like ChatGPT* lecture. Architecture and optimizer choices draw on `modded-nanogpt`, and
data choices on Hugging Face's SmolLM2 report. Data: FineWeb-Edu, smol-smoltalk,
UltraFeedback, HellaSwag, ARC, Winogrande, LAMBADA. Comparison models: GPT-2 (OpenAI),
OPT (Meta), Pythia (EleutherAI).
