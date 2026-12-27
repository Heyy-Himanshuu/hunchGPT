"""
Warmup -> stable -> decay ("WSD") learning-rate schedule.

    1.0 |     ________________________
        |    /                        \\
        |   /                          \\
    0.0 |__/                            \\__
         warmup        stable          decay

Returns a multiplier on each optimizer's base learning rate. Unlike a cosine
schedule, the stable phase does not depend on the total length, so a run can be
extended without restarting: only the decay phase needs to know where it ends.
"""


def wsd(step: int, total: int, warmup: int, decay_frac: float = 0.2, floor: float = 0.0) -> float:
    if step < warmup:
        return (step + 1) / warmup
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    progress = (step - decay_start) / max(1, total - decay_start)
    return max(floor, 1.0 - progress * (1 - floor))
