"""
Muon: momentum, then orthogonalise the update.

AdamW scales each number in an update separately. Muon treats a weight matrix as a
matrix: it takes the momentum-smoothed gradient and replaces it with the nearest
"orthogonal" matrix -- same directions, every direction given equal strength. In
practice this trains transformers' hidden matrices in roughly half the steps.

The orthogonalisation uses five Newton-Schulz iterations (a few matrix multiplies)
instead of an exact SVD, which is far too slow. Coefficients from Keller Jordan's
modded-nanogpt, where Muon was introduced.

Use Muon only for 2-D hidden matrices. Embeddings, the output layer and norm
weights go to AdamW -- applying Muon to everything diverges.
"""

import torch


@torch.no_grad()
def orthogonalise(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.device.type != "cpu" else G.float()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)     # make the largest stretch <= 1
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    if tall:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.0,
                 ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(g)
                buf = state["momentum"]
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                update = orthogonalise(g, group["ns_steps"]).to(p.dtype)
                # wide and tall matrices get the same effective step size
                scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"] * scale)
