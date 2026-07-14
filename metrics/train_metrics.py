from __future__ import annotations

import torch


class AverageMeter:
    """Tracks a running average of a scalar value (e.g. loss, accuracy)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


@torch.no_grad()
def accuracy(
    logits: torch.Tensor, targets: torch.Tensor, topk: tuple[int, ...] = (1,)
) -> list[float]:
    """Computes top-k accuracy (%) for the given logits and integer targets."""
    maxk = max(topk)
    batch_size = targets.size(0)

    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))

    results = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        results.append((correct_k * 100.0 / batch_size).item())
    return results


class EarlyStopping:
    """Stops training when a monitored metric has stopped improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4, mode: str = "max"):
        assert mode in ("max", "min")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best: float | None = None
        self.counter = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        """Update with the latest metric value. Returns True if this is a new best."""
        is_best = False
        if self.best is None:
            self.best = value
            is_best = True
        else:
            improved = (
                (value > self.best + self.min_delta)
                if self.mode == "max"
                else (value < self.best - self.min_delta)
            )
            if improved:
                self.best = value
                self.counter = 0
                is_best = True
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.should_stop = True
        return is_best
