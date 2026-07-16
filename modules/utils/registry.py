from __future__ import annotations

from typing import Callable

import torch.nn as nn
from omegaconf import DictConfig

_MODEL_REGISTRY: dict[str, Callable[[DictConfig], nn.Module]] = {}


def register_model(name: str) -> Callable:
    def decorator(builder: Callable[[DictConfig], nn.Module]) -> Callable:
        if name in _MODEL_REGISTRY:
            raise ValueError(f"Model '{name}' is already registered.")
        _MODEL_REGISTRY[name] = builder
        return builder

    return decorator


def build_model(cfg: DictConfig) -> nn.Module:
    import models
    if cfg.target not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model target '{cfg.target}'. Available: {sorted(_MODEL_REGISTRY)}"
        )
    return _MODEL_REGISTRY[cfg.target](cfg)


from torch.utils.data import Dataset

DatasetBuilder = Callable[[DictConfig], tuple[Dataset, Dataset, Dataset | None]]
_DATASET_REGISTRY: dict[str, DatasetBuilder] = {}


def register_dataset(name: str) -> Callable[[DatasetBuilder], DatasetBuilder]:
    """Decorator to register a dataset builder under `name`.

    The builder receives the `data` config block (cfg.data in the top-level
    config) and must return a (train_dataset, val_dataset, test_dataset)
    tuple. test_dataset may be None if there is no held-out test split.
    """

    def decorator(builder: DatasetBuilder) -> DatasetBuilder:
        if name in _DATASET_REGISTRY:
            raise ValueError(f"Dataset '{name}' is already registered.")
        _DATASET_REGISTRY[name] = builder
        return builder

    return decorator


def build_datasets(cfg: DictConfig) -> tuple[Dataset, Dataset, Dataset | None]:
    if cfg.name not in _DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset '{cfg.name}'. Available: {sorted(_DATASET_REGISTRY)}. "
            "Register one with @register_dataset(...) in src/data/."
        )
    return _DATASET_REGISTRY[cfg.name](cfg)
