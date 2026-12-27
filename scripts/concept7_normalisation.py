"""
Concept 7: normalisation -- keeping numbers from growing out of control.

Each token travels through the model as a list of numbers (hunch-218m: 1024 of
them). Every layer multiplies that list by its dials. Multiply by "a bit more
than 1" sixteen times and the numbers explode; "a bit less than 1" and they
shrink to nothing. Either way, training breaks.

To talk about how big a list is, we use its SIZE (properly: RMS, root mean square):
    size = square root of (average of each number squared)

RMSNorm fixes the size: divide the list by its own size, so it comes out at 1.
"""

import torch
import torch.nn as nn

torch.manual_seed(0)
WIDTH, LAYERS = 1024, 16
size = lambda v: v.pow(2).mean().sqrt().item()

def run(scale, norm):
    """Push one list of numbers through 16 layers; report its size after each."""
    x = torch.randn(WIDTH)
    sizes = []
    for _ in range(LAYERS):
        if norm:
            x = x / x.pow(2).mean().sqrt()               # RMSNorm, by hand
        w = torch.randn(WIDTH, WIDTH) * scale / WIDTH ** 0.5
        x = torch.relu(w @ x)
        sizes.append(size(x))
    return sizes

def show(label, sizes):
    print(f"   {label:<34}" + " ".join(f"{s:9.2e}" for s in sizes[3::4]))

# ---- 1. without normalisation ---------------------------------------------------
print(f"1. size of the numbers after layer:  {'4':>9} {'8':>9} {'12':>9} {'16':>9}")
show("dials slightly too big (x2.0)", run(2.0, norm=False))
show("dials slightly too small (x1.0)", run(1.0, norm=False))
print("   (it started at about 1.0)")

# ---- 2. with RMSNorm before every layer -----------------------------------------
print("\n2. same, with RMSNorm before every layer")
show("dials slightly too big (x2.0)", run(2.0, norm=True))
show("dials slightly too small (x1.0)", run(1.0, norm=True))

# ---- 3. PyTorch's RMSNorm matches, and has dials of its own ----------------------
x = torch.randn(WIDTH) * 37                               # some badly-sized list
norm = nn.RMSNorm(WIDTH)
print(f"\n3. a list of size {size(x):.1f}")
print(f"   by hand:      size {size(x / x.pow(2).mean().sqrt()):.4f}")
print(f"   nn.RMSNorm:   size {size(norm(x)):.4f}")
# After fixing the size, RMSNorm multiplies by one learnable dial per position,
# so the model can still make some numbers louder than others where that helps.
print(f"   its own dials: {norm.weight.numel()} (one per number, all start at 1.0)")
