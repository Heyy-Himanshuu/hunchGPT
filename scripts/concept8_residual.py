"""
Concept 8: residual connections -- adding instead of replacing.

A plain deep network REPLACES the list of numbers at every layer:
    x = layer(x)
A residual network ADDS each layer's output onto what was already there:
    x = x + layer(x)

The second one gives the slopes (Concept 2) a straight road back to the first
layers. Without it, slopes must squeeze through every layer on the way back, and
by layer 1 almost nothing is left -- so the early dials barely learn.
"""

import torch
import torch.nn as nn

torch.manual_seed(0)
WIDTH = 64


class Block(nn.Module):
    """RMSNorm -> Linear -> ReLU -> Linear: a tiny version of hunch's MLP."""
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(WIDTH)
        self.up = nn.Linear(WIDTH, WIDTH * 4)
        self.down = nn.Linear(WIDTH * 4, WIDTH)

    def forward(self, x):
        return self.down(torch.relu(self.up(self.norm(x))))


class Net(nn.Module):
    def __init__(self, depth, residual):
        super().__init__()
        self.inp = nn.Linear(1, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(depth))
        self.out = nn.Linear(WIDTH, 1)
        self.residual = residual

    def forward(self, x):
        x = self.inp(x)
        for b in self.blocks:
            x = x + b(x) if self.residual else b(x)     # <- the only difference
        return self.out(x)


xs = torch.linspace(-3, 3, 200).unsqueeze(1)
ys = torch.sin(2 * xs)                                    # a wavy target to learn

# ---- 1. before any training: what survives 32 blocks? ---------------------------
# spread: how different the outputs are for different inputs. ~0 means the network
#         answers the same thing whatever x is -- the input got washed out.
# slope:  how much slope reaches the very FIRST layer, so it can learn.
print("1. before training                    output spread    slope at first layer")
for depth in [4, 16, 32]:
    for residual in [False, True]:
        torch.manual_seed(0)
        net = Net(depth, residual)
        out = net(xs)
        ((out - ys) ** 2).mean().backward()
        kind = "residual" if residual else "plain   "
        print(f"   {depth:2} blocks, {kind}              {out.std().item():8.4f}"
              f"         {net.inp.weight.grad.abs().mean().item():.4f}")

# ---- 2. does it actually learn? 32 blocks, same training for both ---------------
print("\n2. train 32 blocks for 1500 steps to fit a wave")
for residual in [False, True]:
    torch.manual_seed(0)
    net = Net(32, residual)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for step in range(1501):
        loss = ((net(xs) - ys) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step in (0, 500, 1500):
            kind = "residual" if residual else "plain   "
            print(f"   {kind}   step {step:4}   loss {loss.item():.6f}")
print("   (guessing a flat line scores about 0.5)")
