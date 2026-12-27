"""
Concept 5: cross-entropy -- the wrongness score for guessing the next token.

After softmax the model hands us percentages. We also know which token really
came next. Cross-entropy asks one question:

    "What percentage did you give to the RIGHT answer?"

and turns it into a penalty:   loss = -log(that percentage)

This is the "loss" every training script in this project prints.
"""

import math
import torch
import torch.nn.functional as F

# ---- 1. the penalty for each percentage -----------------------------------------
print("1. penalty = -log(percentage given to the right answer)")
for p in [1.0, 0.9, 0.5, 0.1, 0.01, 0.0001]:
    print(f"   gave the right answer {p:8.2%}   ->   loss {abs(math.log(p)):5.2f}")
print("   (sure and right costs 0; sure and WRONG costs a lot, without limit)")

# ---- 2. one prediction, by hand and by PyTorch ---------------------------------
letters = ["i", "u", "e", "o", "a"]
logits = torch.tensor([2.0, 1.7, 1.5, 0.3, -1.0])     # Concept 4's scores after 'L'
probs = torch.softmax(logits, dim=0)
truth = letters.index("u")                            # the text really said "Lu..."

print(f"\n2. model gave 'u' {probs[truth]:.1%}")
print(f"   by hand:           {-torch.log(probs[truth]).item():.4f}")
# F.cross_entropy takes RAW scores and does the softmax itself.
print(f"   F.cross_entropy:   {F.cross_entropy(logits, torch.tensor(truth)).item():.4f}")

# ---- 3. the printed loss is the AVERAGE over many predictions ------------------
# Four guesses, four true answers. Each gets its own penalty; loss is the mean.
batch_logits = logits.repeat(4, 1)                    # same scores, 4 times
batch_truth = torch.tensor([0, 1, 2, 4])              # true next: i, u, e, a
each = -torch.log(torch.softmax(batch_logits, dim=1)[range(4), batch_truth])
print("\n3. four predictions")
for t, l in zip(batch_truth, each):
    print(f"   truth '{letters[t]}'   loss {l:.2f}")
print(f"   average {each.mean():.4f}   F.cross_entropy {F.cross_entropy(batch_logits, batch_truth):.4f}")

# ---- 4. reading the number: e ** loss = "how many choices it is torn between" --
# This is called PERPLEXITY.
print("\n4. what your training numbers meant")
for label, loss in [("know nothing, 70 characters", math.log(70)),
                    ("your bigram model, step 0", 4.624),
                    ("your bigram model, finished", 2.305),
                    ("your averaging model, finished", 2.924),
                    ("know nothing, 16,384 tokens (Stage 1+)", math.log(16384))]:
    print(f"   {label:<40} loss {loss:5.2f}   ~ torn between {math.exp(loss):6.1f} choices")
