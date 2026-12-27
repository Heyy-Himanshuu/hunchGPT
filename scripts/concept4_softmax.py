"""
Concept 4: softmax -- turning raw scores into percentages.

A model's final output is one raw score per possible next token. These scores
are called LOGITS. They can be any number: negative, huge, anything. They do not
add up to 100%. To pick a next token we need real percentages.

Softmax does the conversion, in two moves:
    1. e ** score   (makes every score positive, keeps bigger ones bigger)
    2. divide each by the total   (makes them add up to 1, i.e. 100%)
"""

import torch

letters = ["i", "u", "e", "o", "a"]
logits = torch.tensor([2.0, 1.7, 1.5, 0.3, -1.0])   # raw scores for what follows 'L'

def show(title, values):
    row = "  ".join(f"{l}:{v:6.1%}" for l, v in zip(letters, values))
    print(f"{title:<28}{row}   total {values.sum():.0%}")

print(f"{'raw scores (logits)':<28}" + "  ".join(f"{l}:{v:6.2f}" for l, v in zip(letters, logits)))

# ---- 1. the obvious idea fails ------------------------------------------------
# Divide each score by the total. A negative score becomes a negative percentage.
show("\n1. divide by total", logits / logits.sum())

# ---- 2. softmax, by hand --------------------------------------------------------
positive = torch.exp(logits)            # e ** score: always positive
show("\n2. softmax by hand", positive / positive.sum())

# ---- 3. PyTorch's version gives the same ----------------------------------------
show("3. torch.softmax", torch.softmax(logits, dim=0))

# ---- 4. only the GAPS between scores matter ------------------------------------
# Add 100 to every score: percentages do not change at all.
show("\n4. every score + 100", torch.softmax(logits + 100, dim=0))

# ---- 5. stretching the gaps changes confidence ---------------------------------
# Multiply the scores: bigger gaps -> more sure of the top choice.
# Dividing by a number before softmax is called TEMPERATURE. Stage 5 uses it
# to control how adventurous the model's word choices are.
show("\n5. scores x 0.3 (timid)", torch.softmax(logits * 0.3, dim=0))
show("   scores x 1   (normal)", torch.softmax(logits * 1.0, dim=0))
show("   scores x 5   (bold)", torch.softmax(logits * 5.0, dim=0))
