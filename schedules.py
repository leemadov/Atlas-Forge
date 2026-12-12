import math


def rate(base, kind, step, horizon):
    fraction = min(step / max(horizon, 1), 1)
    return (
        base
        * {
            "Constant": 1,
            "Cosine": 0.5 * (1 + math.cos(math.pi * fraction)),
            "Linear": 1 - fraction,
            "Step": 0.5 ** (step // max(1, horizon // 4)),
        }[kind]
    )
