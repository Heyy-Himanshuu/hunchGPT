"""
Concept 2: how the dials get adjusted.

A model with ONE dial. It must discover how to turn kilometres into miles,
given only examples. The true answer is 0.621 -- the model is never told that.

    formula:   miles = dial * km
    wrongness: average of (guess - truth) squared   ("loss")

The question this file answers: if you cannot see the right dial setting,
how do you know which way to turn it?
"""

import torch

km    = torch.tensor([1.0, 5.0, 10.0, 21.1, 42.2])
miles = torch.tensor([0.621, 3.107, 6.214, 13.11, 26.22])   # the examples of the truth

def loss(dial):
    guess = dial * km
    return ((guess - miles) ** 2).mean().item()

# ---- 1. the wrongness score depends on where the dial is ---------------------
print("1. try some dial settings by hand")
for d in [0.0, 0.3, 0.6, 0.621, 0.9]:
    print(f"   dial {d:5.3f}  ->  loss {loss(d):8.3f}")

# ---- 2. which way is downhill? nudge it and see -------------------------------
# Move the dial a tiny bit. If the loss goes up, turning that way was wrong.
# "change in loss / size of nudge" is called the SLOPE (or GRADIENT).
print("\n2. find the slope by nudging, starting from dial = 0.3")
d, tiny = 0.3, 0.0001
slope = (loss(d + tiny) - loss(d)) / tiny
print(f"   slope = {slope:.1f}   (negative: turning UP lowers the loss)")

# ---- 3. the whole trick: step against the slope, repeat ------------------------
# new dial = dial - step_size * slope
# step_size is called the LEARNING RATE. This loop is GRADIENT DESCENT.
print("\n3. repeat: measure slope, step against it")
lr = 0.0002
for step in range(31):
    slope = (loss(d + tiny) - loss(d)) / tiny
    if step % 3 == 0:
        print(f"   step {step:2}   dial {d:.4f}   loss {loss(d):8.4f}   slope {slope:8.2f}")
    d = d - lr * slope

# ---- 4. PyTorch computes the same slope, exactly and for every dial at once ----
# Nudging costs one extra run of the model PER DIAL. Your 218M model has
# 218 million dials. loss.backward() gets all slopes in one pass instead.
print("\n4. PyTorch's slope vs our nudged slope, at dial = 0.3")
dial = torch.tensor(0.3, requires_grad=True)
L = ((dial * km - miles) ** 2).mean()
L.backward()
print(f"   nudging:  {(loss(0.3 + tiny) - loss(0.3)) / tiny:.2f}")
print(f"   PyTorch:  {dial.grad.item():.2f}")
