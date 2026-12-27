"""
Concept 3: letting PyTorch do the adjusting.

Concept 2's loop, written by hand, was:
    1. predict          guess = dial * km
    2. how wrong        loss
    3. slopes           loss.backward()
    4. nudge            dial -= lr * slope

PyTorch has a ready-made object for step 4, called an OPTIMIZER.
You hand it the dials once; afterwards `optimizer.step()` nudges all of them.
"""

import torch

km    = torch.tensor([1.0, 5.0, 10.0, 21.1, 42.2])
miles = torch.tensor([0.621, 3.107, 6.214, 13.11, 26.22])
LR, STEPS = 0.0002, 30

# ---- 1. by hand, as in Concept 2 (but with PyTorch's exact slopes) ------------
dial = torch.tensor(0.3, requires_grad=True)
for step in range(STEPS):
    loss = ((dial * km - miles) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        dial -= LR * dial.grad        # the nudge, written out
    dial.grad.zero_()                 # wipe the slope, ready for next step
by_hand = dial.item()

# ---- 2. the same thing with an optimizer --------------------------------------
# SGD = "stochastic gradient descent", PyTorch's name for exactly our nudge rule.
dial = torch.tensor(0.3, requires_grad=True)
optimizer = torch.optim.SGD([dial], lr=LR)     # "these are the dials you look after"
for step in range(STEPS):
    loss = ((dial * km - miles) ** 2).mean()
    optimizer.zero_grad()             # wipe old slopes
    loss.backward()                   # compute new slopes
    optimizer.step()                  # nudge every dial it looks after
print("1-2. same 30 steps, two ways")
print(f"     by hand:     dial {by_hand:.6f}")
print(f"     optimizer:   dial {dial.item():.6f}")

# ---- 3. why zero_grad matters -------------------------------------------------
# PyTorch ADDS new slopes onto old ones instead of replacing them.
# Forget to wipe, and every step uses the sum of all past slopes.
dial = torch.tensor(0.3, requires_grad=True)
optimizer = torch.optim.SGD([dial], lr=LR)
print("\n3. the same loop, but forgetting optimizer.zero_grad()")
for step in range(STEPS):
    loss = ((dial * km - miles) ** 2).mean()
    loss.backward()
    optimizer.step()
    if step % 5 == 0:
        print(f"     step {step:2}   dial {dial.item():8.4f}   stored slope {dial.grad.item():9.1f}")
print("     (target is 0.621)")

# ---- 4. swapping the nudge rule is one line -----------------------------------
# Smarter rules exist. Adam adjusts each dial's step size by itself -- we study
# how in Stage 2. Here, just notice nothing else in the loop changes.
dial = torch.tensor(0.3, requires_grad=True)
optimizer = torch.optim.Adam([dial], lr=0.01)  # <- the changed line
for step in range(100):                        # (Adam moves ~lr per step, so it needs more)
    loss = ((dial * km - miles) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(f"\n4. Adam, 100 steps:   dial {dial.item():.4f}")
