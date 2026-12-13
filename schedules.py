import math


def default_lr(optimizer):
    if optimizer == "Lion":
        return 0.0001
    if optimizer == "modded-nanoGPT":
        return 0.0036
    return 0.0006 if optimizer == "nanoGPT (AdamW)" else 0.001


def default_schedule(optimizer):
    return "Warmdown" if optimizer == "modded-nanoGPT" else "Constant"


def rate(base, kind, step, horizon):
    fraction = min(step / max(horizon, 1), 1)
    return (
        base
        * {
            "Constant": 1,
            "Warmdown": min(1, (1 - fraction) * 5100 / 1450),
            "Cosine": 0.5 * (1 + math.cos(math.pi * fraction)),
            "Linear": 1 - fraction,
            "Step": 0.5 ** (step // max(1, horizon // 4)),
        }[kind]
    )
