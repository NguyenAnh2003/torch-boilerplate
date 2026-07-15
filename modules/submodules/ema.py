from __future__ import annotations

from copy import deepcopy
from typing import Any
import torch
import torch.nn as nn


class ModelEMA:
    """Maintains a shadow copy of a model whose weights are an exponential
    moving average of the online model's weights.

    Usage:
        ema = ModelEMA(model, decay=0.999)
        ... after each optimizer.step():
        ema.update(model)
        ... for evaluation:
        ema.module.eval()
    """

    def __init__(
        self, model: nn.Module, decay: float = 0.999, device: str | Any = None
    ):
        self.module = deepcopy(model).eval()
        self.decay = decay
        if device is not None:
            self.module.to(device)
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, ema_v in self.module.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(self.decay).add_(model_v, alpha=1.0 - self.decay)
            else:
                # Buffers like num_batches_tracked / integer types: just copy.
                ema_v.copy_(model_v)

    def state_dict(self) -> dict:
        return self.module.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        self.module.load_state_dict(state_dict)
