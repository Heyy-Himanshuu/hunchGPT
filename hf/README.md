---
license: apache-2.0
language:
- en
library_name: hunch
pipeline_tag: text-generation
tags:
- from-scratch
- educational
- gguf
- llama.cpp
datasets:
- HuggingFaceFW/fineweb-edu
- HuggingFaceTB/smol-smoltalk
- openbmb/UltraFeedback
---

# hunch-218m

A 218M-parameter language model built from scratch as a learning project: tokenizer,
model, training loop, evaluation, chat fine-tuning, quantization and a llama.cpp port,
all written by hand. Code: [github.com/Heyy-Himanshuu/hunchGPT](https://github.com/Heyy-Himanshuu/hunchGPT).

**It is a toy.** It writes fluent English and often gets simple facts wrong. Use it to
see how a small model is made, not to get answers.

## Use it

```bash
pip install git+https://github.com/Heyy-Himanshuu/hunchGPT
```

```python
from hunch import load, reply
model, tok = load("himanshuurathii/hunch-218m")
print(reply(model, tok, [{"role": "user", "content": "Give me two tips for learning to cook."}],
            temperature=0.7, top_p=0.9, repetition_penalty=1.15))
```

`load(..., variant="base")` gives the pre-trained model before chat training.

**llama.cpp.** The `gguf/` folder has the chat model as F16, Q8_0 and Q4_K_M. Stock
llama.cpp does not know this architecture yet; build it with the 190-line patch from the
GitHub repo (`bash llama.cpp/build.sh`), then:

```bash
llama-cli -m hunch-218m-chat-q4_k_m.gguf -p "Who are you?" -st --temp 0.7 --top-p 0.9 --repeat-penalty 1.15
```

## Files

| File | What |
|---|---|
| `model.safetensors` | chat model: SFT, with the identity LoRA merged in (fp32) |
| `base/model.safetensors` | pre-trained model (fp32) |
| `config.json` | shape |
| `tokenizer.json` | the BPE merges (16,384 tokens) |
| `gguf/hunch-218m-chat-{f16,q8_0,q4_k_m}.gguf` | chat model for llama.cpp |

## Architecture

Decoder-only transformer, 16 layers, width 1024, 16 heads (head size 64), context 1024,
vocabulary 16,384. Pre-norm RMSNorm, RoPE (base 10,000), QK-norm, ReLU² MLP (4x, no gate),
no biases, tied input/output embeddings, logits scaled by width^-0.5 and soft-capped at
15·tanh(x/15). 218,139,648 parameters.

## Training

| Step | Data | Compute | Result |
|---|---|---|---|
| Tokenizer | FineWeb-Edu sample | Mac | byte-level BPE, 16,384 tokens, 4.34 bytes/token |
| Pre-training | FineWeb-Edu, 4.36B tokens (16,632 steps × 262,144) | ~8 h, 1× RTX PRO 6000 (96 GB) | val loss 2.744 |
| SFT | smol-smoltalk, 453,720 conversations, 1 epoch | ~65 min, same GPU | val loss 2.04 → 1.35 |
| Identity LoRA | 300 templated Q&A about itself + 240 replays of its own everyday answers, 2 epochs | ~1 min, Mac | knows it is hunch, keeps other answers |
| DPO (not shipped) | UltraFeedback, 52,120 pairs | ~20 min | preference acc 50% → 67.5%, but answers grew long and repetitive, so SFT is kept |

Optimiser: Muon for matrices, AdamW for the rest, warmup–stable–decay schedule, bf16.

## Evaluation

HellaSwag (all 10,042 validation examples, zero-shot, length-normalised accuracy):

| Model | acc_norm |
|---|---|
| random | 25.0% |
| GPT-2 124M | ~29.5% |
| **hunch-218m base** | **34.7%** |
| hunch-218m, int8 weights | 34.7% |
| hunch-218m, int4 weights | 34.1% |

Speed on an M5 Pro MacBook (llama.cpp, Metal, generating 128 tokens): F16 380 tokens/s,
Q8_0 538, Q4_K_M 684; PyTorch with a KV cache, 212.

## Limitations

- Gets facts wrong with confidence (it once placed Paris "in the department of Lille").
- Long answers drift and repeat; sampling with a repetition penalty helps.
- English only, 1,024-token context, no tool use.
- No safety training beyond what the SFT data teaches. Don't put it in front of users.

## Chat format

```
<|bos|><|user_start|>question<|user_end|><|assistant_start|>answer<|assistant_end|>
```

`<|system_start|>…<|system_end|>` is reserved but was not trained on.

## Licence

Apache-2.0 for the weights and code. Training data: FineWeb-Edu (ODC-By), smol-smoltalk
(Apache-2.0), UltraFeedback (MIT).
