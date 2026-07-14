"""Learning-rate schedulers.

Implements a linear-warmup + cosine-decay schedule, a very common recipe for
training vision/NLP models from scratch (stabilizes early optimizer steps,
then anneals smoothly to a low final LR).
"""
from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def build_scheduler(
    optimizer: Optimizer,
    name: str,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
) -> LambdaLR | None:
    if name == "none":
        return None

    if name == "cosine_warmup":
        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
            progress = min(progress, 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return LambdaLR(optimizer, lr_lambda)

    raise ValueError(f"Unknown scheduler: {name}")
