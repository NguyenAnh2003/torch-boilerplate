from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed all relevant RNGs for reproducible runs.

    Args:
        seed: base seed value.
        deterministic: if True, force deterministic cuDNN algorithms
            (slower, but bit-for-bit reproducible on the same hardware).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        # Favor throughput; cuDNN autotunes the best kernels for fixed input shapes.
        torch.backends.cudnn.benchmark = True


def worker_init_fn(worker_id: int) -> None:
    """Ensures DataLoader workers get distinct, reproducible seeds."""
    base_seed = torch.initial_seed() % 2**32
    np.random.seed(base_seed + worker_id)
    random.seed(base_seed + worker_id)
