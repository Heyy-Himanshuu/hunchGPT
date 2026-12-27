"""Train the 4,900-parameter model and check it against the counting answer."""

import torch
import torch.nn.functional as F
from hunch.tokenizer.char import CharTokenizer
from hunch.model.simplest import SimplestModel

torch.manual_seed(0)
text = open("data_sample.txt").read()
tok = CharTokenizer(text)
ids = torch.tensor(tok.encode(text))
inputs, targets = ids[:-1], ids[1:]

# ---- the best possible answer, from counting -------------------------------
counts = torch.zeros(tok.vocab_size, tok.vocab_size)
counts.index_put_((inputs, targets), torch.ones(len(inputs)), accumulate=True)
count_probs = counts / counts.sum(dim=1, keepdim=True).clamp(min=1)
best_loss = -torch.log(count_probs[inputs, targets]).mean().item()
print(f"best possible loss for this model (from counting): {best_loss:.3f}\n")

# ---- training ---------------------------------------------------------------
model = SimplestModel(tok.vocab_size)
learning_rate = 50.0

for step in range(5001):
    logits = model(inputs)                          # 1. predict
    loss = F.cross_entropy(logits, targets)         # 2. how wrong
    loss.backward()                                 # 3. gradients

    with torch.no_grad():                           # 4. nudge every parameter
        for p in model.parameters():
            p -= learning_rate * p.grad
            p.grad.zero_()

    if step in (0, 300, 1000, 2000, 5000):
        print(f"step {step:>3}   loss {loss.item():.3f}")

# ---- check against counting -------------------------------------------------
L = tok.char_to_id["L"]
trained = torch.softmax(model(torch.tensor([L]))[0], dim=0)
print("\nafter 'L':      trained    counted")
for c in "iueoa":
    j = tok.char_to_id[c]
    print(f"   L -> {c!r}     {100*trained[j]:5.1f}%     {100*count_probs[L, j]:5.1f}%")

# ---- generate ---------------------------------------------------------------
torch.manual_seed(1)
cur, out = tok.char_to_id["O"], []
with torch.no_grad():
    for _ in range(250):
        probs = torch.softmax(model(torch.tensor([cur]))[0], dim=0)
        cur = torch.multinomial(probs, 1).item()
        out.append(cur)
print("\ngenerated text:\n" + "O" + tok.decode(out))
