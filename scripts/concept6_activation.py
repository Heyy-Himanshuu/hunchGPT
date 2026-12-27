"""
Concept 6: activation functions -- why a network needs a bend.

A LAYER (nn.Linear) multiplies its input by a grid of dials and adds some more:
    output = input * dials + extra
That is a straight-line formula. Stack two straight-line formulas and you get...
another straight-line formula. Depth buys nothing.

An ACTIVATION FUNCTION goes between layers and bends the line. The simplest:
    ReLU(x) = x if x > 0, else 0       ("keep positives, zero the negatives")
"""

import torch
import torch.nn as nn

torch.manual_seed(0)

# ---- 1. two layers with nothing between them collapse into one ------------------
a = nn.Linear(1, 8)
b = nn.Linear(8, 1)
x = torch.tensor([[2.0]])
merged_w = b.weight @ a.weight                       # one combined grid of dials
merged_b = b.weight @ a.bias + b.bias
print("1. two stacked layers vs one merged layer, input 2.0")
print(f"   two layers:    {b(a(x)).item():.6f}")
print(f"   one layer:     {(x @ merged_w.T + merged_b).item():.6f}")

# ---- 2. what ReLU does ----------------------------------------------------------
vals = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
print(f"\n2. ReLU   in  {vals.tolist()}")
print(f"          out {torch.relu(vals).tolist()}")
print(f"   ReLU²  out {(torch.relu(vals) ** 2).tolist()}   <- the one hunch-218m uses")

# ---- 3. the test: learn a curve -------------------------------------------------
# Target: y = x², a U-shape. A straight line cannot follow a U.
xs = torch.linspace(-2, 2, 41).unsqueeze(1)
ys = xs ** 2

def train(model, name):
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(3000):
        loss = ((model(xs) - ys) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    preds = model(torch.tensor([[-2.0], [-1.0], [0.0], [1.0], [2.0]])).squeeze().tolist()
    print(f"   {name:<26} loss {loss.item():.4f}   guesses " +
          "  ".join(f"{p:5.2f}" for p in preds))

print("\n3. learn y = x²            (right answers:            4.00   1.00   0.00   1.00   4.00)")
train(nn.Linear(1, 1),                                   "one layer")
train(nn.Sequential(nn.Linear(1, 16), nn.Linear(16, 1)), "two layers, no bend")
train(nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1)), "two layers + ReLU")
