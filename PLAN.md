# hunchGPT — the plan

Building a language model from scratch to learn how the whole thing works.

**The model is not the goal.** A 218-million-parameter model trained on a laptop
budget will not be useful for anything. Understanding every layer of how it was
built is the entire point. If we finish with a working model that I do not
understand, the project failed.

---

## 1. How we work

Agreed 27 September 2026, after an explanation went badly:

- **One concept per sitting.** Not three. Not "while we're here, also".
- **Every concept gets code.** Explain it, write a few lines, run them, look at the
  actual numbers together.
- **No term used before it is defined.** Including ones that look basic: vector,
  weight, gradient, batch, tensor.
- **Build the smallest thing that uses the idea**, rather than describing the idea.
- **Check before moving on.** If something is unclear, we stop there. Going back is
  cheaper than going forward on a shaky foundation.
- **Long answers are a failure**, not thoroughness.

I have no machine-learning background. The plan assumes that, all the way through.

---

## 2. Where we are

| | |
|---|---|
| ✅ Environment set up | Python 3.13, PyTorch 2.14, package installed |
| ✅ Machine benchmarked | found where this Mac runs out of memory and slows down |
| ✅ Concept 1 learned | what a model is: formula, dials, examples, wrongness score |
| ✅ Concept 2 learned | how the dials get adjusted: slope, gradient descent, learning rate |
| ✅ Concept 3 learned | letting PyTorch do the adjusting: optimizer, zero_grad, SGD vs Adam |
| ✅ Concept 4 learned | softmax: logits into percentages, only gaps matter, temperature |
| ✅ Concept 5 learned | cross-entropy: -log(prob of right answer), averaged; perplexity |
| ✅ Concept 6 learned | activation functions: stacked layers collapse without a bend; ReLU, ReLU² |
| ✅ Concept 7 learned | normalisation: sizes explode/vanish over depth; RMSNorm and its dials |
| ✅ Concept 8 learned | residual connections: x = x + block(x) keeps input and slopes alive |
| ✅ Concepts 9–19 overviewed | brief overview only (27 Dec 2026); details learned while building |
| ✅ Tokenizer | 16,384-token BPE vocabulary, written from scratch |
| ◐ Data pipeline | code done and tested; the bulk run happens on Daytona |
| ✅ Model + training loop | written, tested, smoke-run on the Mac |

---

## 3. The concepts

These are the ideas needed to understand what we are building. Each is small. The
trouble only comes from meeting several at once.

We do not learn all of these before writing code. We learn one, then use it.

### A. What a model is, and how it learns

1. ✅ **The four parts of a model** — a formula with blanks, the blanks themselves,
   examples of the truth, and a score for how wrong it is
2. ✅ **Adjusting the dials** — how a model improves instead of being told the answer
3. ✅ **Doing it with PyTorch** — letting the library handle the adjustment maths

### B. Turning numbers into predictions

4. ✅ **Softmax** — turning a list of raw scores into percentages that add up to 100
5. ✅ **Cross-entropy** — the wrongness score used when predicting the next word
6. ✅ **Activation functions** — why a network needs a bend in it, or depth is pointless
7. ✅ **Normalisation** — stopping numbers from growing out of control as they pass
   through many steps
8. ✅ **Residual connections** — why each step adds to its input rather than replacing
   it, and why deep networks do not work without this

### C. Attention: how words consult other words

9. **Embeddings** — turning a word into a list of numbers
10. **Query, key, value** — the mechanism that lets one word pull information from
    another
11. **Causal masking** — stopping a word from seeing the answer that comes after it
12. **Multiple heads** — running attention several ways at once
13. **Position** — how a model knows word order at all

### D. The whole machine

14. **A block** — attention plus a small network, stacked sixteen times
15. **Shapes** — following the numbers through the model, with their sizes
16. **Memory** — which steps are expensive and why

### E. Training for real

17. **Batches** — why we process many examples at once, and what to do when they
    do not fit
18. **Checkpoints** — saving a run so it survives being interrupted
19. **Reading a training run** — what a loss curve shows, and what going wrong
    looks like

---

## 4. The build

**Revised 27 December 2026: compressed plan.** Go straight to hunch-218m on a
Daytona GPU box (1× RTX PRO 6000 Blackwell, 96 GB). Stage 1 shrinks to a short
smoke test on that box. Stage 2's experiments are skipped: the README's choices
are used as they stand. DPO is added to Stage 4.

| | Stage | Where |
|---|---|---|
| 0 | tokenizer + data | Mac, then Daytona for the bulk encoding |
| 1 | model + training loop, smoke-tested at tiny size | Mac, then Daytona |
| 2 | ~~design experiments~~ (skipped) | — |
| 3 | hunch-218m pretraining | Daytona |
| 4 | SFT, LoRA, DPO | Daytona |
| 5 | quantize, GGUF | Mac |
| 6 | publish, rewrite README around results | — |

### Stage 0 — Foundations · on the Mac · in progress

Get the machine ready, then build the two things everything depends on: something
that turns text into numbers, and a pipeline that feeds those numbers to a model.

- ✅ Virtual environment, dependencies, importable package
- ✅ Benchmark: find where this Mac runs out of memory
- ✅ Write byte-pair encoding from scratch, build a 16,384-word vocabulary (4.34 bytes/token on held-out text)
- ✅ Fast bulk encoder using that same vocabulary (pure Python is too slow for 8.7 GB)
- ◐ Download FineWeb-Edu, convert to numbers, save in chunks (code written and tested; runs on Daytona)
- ✅ A loader that reads those chunks fast enough to keep a GPU busy

**Done when** a sentence can be turned into numbers and back again exactly, and
8.7 GB of prepared text sits on disk.

### Stage 1 — the model and training loop · Mac, smoke test on Daytona

Write the model and training loop once, at full generality. Prove they work with a
tiny configuration before spending GPU-hours on the real one.

- ✅ Write the model (218,139,648 parameters, checked by test)
- ✅ Write the training loop (Muon + AdamW, WSD schedule, bf16, grad accumulation)
- ✅ Make it memorise a single batch — the test that catches a broken loop in a minute
- ✅ Save and restore progress (Ctrl-C saves; resume is bit-exact, checked by test)
- ✅ Short smoke-test run on Daytona, watching the wrongness score fall
- ✅ Generate text and read what it wrote
- ✅ Benchmark speed on Daytona: 156k tokens/s, so ~7.8 hours for the main run

**Done when** a tiny model's loss falls, kill-and-resume continues smoothly, and the
speed of the 218M configuration is measured.

### Stage 2 — ~~settling the design~~ · skipped (27 Dec 2026)

Same small model, different job. Swap the textbook parts for modern ones, and prove
each change helps by measuring rather than trusting a paper.

- ⬜ Replace components one at a time
- ⬜ Make generation reuse earlier work instead of redoing it
- ⬜ Port the code to run on a rented GPU as well as the Mac
- ⬜ Test four design questions, five runs each, because a single run proves nothing

**Done when** every choice in the final design has a measurement behind it.

### Stage 3 — hunch-218m, the main run · rented GPU

218 million dials over 4.36 billion words. 15 to 37 hours. By now nothing in the
code is new.

- ✅ Final settings, from the README's design choices
- ✅ Launched 27 Dec 2026 ~15:55 UTC. First-hour checks passed: English at step 1000 (val loss 3.39), kill-and-resume at step 253 continued smoothly, speed matches the benchmark
- ✅ Watched for trouble. On 28 Dec the box became unreachable (Daytona's connection returned HTTP 502) and was stopped, which destroyed it along with its copy of the final checkpoint. Resumed on a new box from the step-10,500 copy on the Mac; finished 30 Dec at step 16,632, final val loss 2.744
- ✅ Compared against GPT-2: HellaSwag acc_norm **0.347** over all 10,042 validation examples (acc 0.310), against GPT-2 124M's ~0.295 and random 0.25. Scored with the lead author's Hugging Face copy, since the GitHub repo is blocked by a wikiHow DMCA notice

**The first-hour checks**, which replace a separate rehearsal run:

| when | check |
|---|---|
| 10 min | generate text — is it English-shaped, or garbage? |
| 45 min | kill it and restart it — does the wrongness score continue smoothly? |
| 1 hr | is it running as fast as the benchmark predicted? |

If any check fails, kill it. An hour lost, not a day and a half.

### Stage 4 — teaching it to answer · rented GPU

What comes out of Stage 3 continues text rather than answering questions. Ask it
something and it may invent five more questions, because that is what a web page
looks like.

- ✅ Define a format that marks who is speaking (`hunch/post/chat.py`, using the chat tokens reserved in the tokenizer)
- ✅ Score it only on its own replies, not on the question (targets outside assistant turns are -100)
- ✅ Train on a set of conversations: SFT on smol-smoltalk (Apache-2.0, 453,720 conversations, one pass, 14,178 steps, ~65 min on one RTX PRO 6000, 30 Dec 2026). Validation loss 2.04 → 1.35. It now answers and stops; longer answers still repeat and invent facts
- ✅ Train a small add-on version, megabytes instead of a full copy: LoRA (`hunch/post/lora.py`), rank 16 on every linear layer, 4.2M trainable parameters (1.9%), a 16.8 MB adapter instead of an 873 MB copy, trained in about a minute on the Mac. Taught the SFT model its identity (it used to claim to be a 9-year-old from the Midwest). The first try forgot everything else ("capital of France?" → "218 million parameters"); mixing in the SFT model's own answers to everyday questions (replay) fixed it
- ✅ DPO (kept SFT as the chat model): prefer good answers over bad ones, from preference pairs. First run 30 Dec 2026 (`hunch/post/dpo.py`): UltraFeedback (MIT), 52,120 pairs after skipping ties, beta 0.1, ~20 min on one GPU. Held-out preference accuracy 50% → 67.5%, val loss 0.693 → 0.602. But answers got longer and, at 218M, the extra length is often repetition (France: 25 → 152 words): the classic DPO length bias, since chosen replies tend to be longer. Decision: keep the SFT model; a length-normalised retry is optional later

**Done when** it answers a question instead of continuing your sentence.

### Stage 5 — making it small and fast · on the Mac

- ✅ Control how adventurous its word choices are (`hunch/model/sample.py`): temperature, top-k, top-p, repetition penalty. On the SFT model, temperature 0.7 + top-p 0.9 + penalty 1.15 cut repeated 4-word phrases from 22% (greedy) to 0%; now the chat defaults
- ✅ Reuse work across tokens: KV cache in the attention layer. Identical to recomputing in fp32 (bf16 only differs at exact ties); 2.3x faster at 400 tokens on the Mac (92 → 212 tokens/s)
- ✅ Shrink the model and measure what accuracy that costs (`hunch/export/quantize.py`, base model, HellaSwag acc_norm): fp32 873 MB 34.66% · int8 219 MB **34.70%** (free) · int4 110 MB 34.05% · int4 groups of 32 123 MB 34.19%. Smaller groups barely help: these weights have few outliers
- ✅ Export to a format that runs without Python: GGUF + a new `hunch` architecture in llama.cpp (`llama.cpp/hunch.patch`, 190 lines: Qwen3-style QK-norm attention, NEOX RoPE, ungated ReLU², tanh soft-cap, and a tokenizer split rule with 2-digit numbers). Checks: tokenization identical on tricky text; 60 greedy tokens identical to PyTorch in f32. Chat model (SFT + identity LoRA merged): F16 437 MB · Q8_0 232 MB · Q4_K_M 143 MB. On the Mac's GPU, Q4_K_M generates 684 tokens/s vs 212 for PyTorch with KV cache

**Done when** it holds a conversation on an ordinary computer with no graphics card.

### Stage 6 — publishing

- ✅ Export to a standard format: safetensors in the Hugging Face layout (`hunch/hub.py`); `from hunch import load` loads it from the Hub
- ✅ Write an honest description, including what it cannot do (`hf/README.md`)
- ✅ Upload the model and the vocabulary: huggingface.co/himanshuurathii/hunch-218m (chat + base safetensors, tokenizer, GGUF F16/Q8_0/Q4_K_M)
- ⏭ Put a chat demo online: skipped. The Gradio app (`space/`) works locally, but Hugging Face now needs a paid PRO plan to host Gradio Spaces
- ✅ Rewrite the README around real results

**Done when** a stranger can load it with two lines of code.

---

## 5. The model

**hunch-218m** — 16 layers, 1024 wide, 16 attention heads, 1024 words of context.

```
  16 layers × 12 × 1024²        201,326,592     92.3%
  vocabulary table              16,777,216       7.7%
  normalisation                     35,840       0.0%
                                ───────────────
                                 218,139,648 dials
```

Training needs **4.36 billion words** (8.7 GB on disk). That number is not chosen —
there is a known result that says model size and training data should grow together
at about 20 words per dial, so the parameter count fixes it.

| | |
|---|---|
| nano | 16.9M dials · 0.34B words · ~15 min · free, on the Mac |
| hunch-218m | 218.1M dials · 4.36B words · 15–37 hrs · rented GPU |

### What this machine can do

Measured, not guessed:

- The Mac achieves about **7 TFLOPS** in real training
- It runs out of usable memory at **19.1 GB**, after which everything slows by
  roughly 4×
- It has enough memory for the full 218M model. It would simply take **10.9 days**,
  which is why the main run is rented

Those numbers are specific to this Mac. They do not transfer to a rented GPU, so the
benchmark gets re-run there.

### What it will and will not do

It will write fluent English and follow simple instructions. It will not reason
reliably, do arithmetic, or be factually trustworthy. At this size those are limits
of capacity, not of effort.

---

## 6. Reference

In `reference/`:

- `roadmap.html` — this plan, laid out visually
- `llm-pipeline.html` — how models like ChatGPT are built, start to finish
- `glossary.html` — every term used in this project, explained from nothing,
  searchable
- `build-plan.html` — the detailed measurements behind each number
  *(out of date: still describes the earlier 97.5M model)*
