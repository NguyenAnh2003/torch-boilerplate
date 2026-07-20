from __future__ import annotations

from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from modules.submodules.distributed import DistributedContext
from modules.utils.seed import worker_init_fn
from typing import Optional, Tuple
from data.data_modeling import BaseModelDataset

class DataModule:
    """DDP-aware DataLoader factory. Resolves the actual train/val/test
    datasets via the registry, keyed off `cfg.name` — it has no knowledge of
    any specific dataset itself.
    """

    def __init__(self, cfg: DictConfig, dist_ctx: DistributedContext, transform):
        self.cfg = cfg
        self.dist_ctx = dist_ctx
        self.train_dataset: Dataset = None
        self.val_dataset: Dataset = None
        self.test_dataset: Dataset = None
        self._train_sampler: DistributedSampler | None = None
        self.transform = transform
        self.setup()

    def build_datasets(self, cfg: DictConfig) -> Tuple[Dataset, Dataset, Dataset]:
        train_ds: Dataset = BaseModelDataset(cfg, self.transform)
        val_ds: Dataset = BaseModelDataset(cfg, self.transform)
        test_ds: Dataset = BaseModelDataset(cfg, self.transform)
        return train_ds, val_ds, test_ds

    def setup(self) -> None:
        self.train_dataset, self.val_dataset, self.test_dataset = self.build_datasets(self.cfg)

    def _make_loader(self, dataset: Dataset, shuffle: bool, batch_size: int, is_train: bool = False) -> DataLoader:
        sampler = None
        if self.dist_ctx.enabled:
            sampler = DistributedSampler(
                
                dataset, num_replicas=self.dist_ctx.world_size,
                rank=self.dist_ctx.rank, shuffle=shuffle,
            )
            if is_train:
                self._train_sampler = sampler
            shuffle = False  # sampler handles shuffling under DDP

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory,
            persistent_workers=self.cfg.persistent_workers and self.cfg.num_workers > 0,
            worker_init_fn=worker_init_fn,
            drop_last=is_train,
        )

    def train_dataloader(self) -> DataLoader:
        return self._make_loader(self.train_dataset, shuffle=True, batch_size=self.cfg.batch_size, is_train=True)

    def val_dataloader(self) -> DataLoader:
        return self._make_loader(self.val_dataset, shuffle=False, batch_size=self.cfg.batch_size)

    def test_dataloader(self) -> DataLoader | None:
        if self.test_dataset is None:
            return None
        return self._make_loader(self.test_dataset, shuffle=False, batch_size=self.cfg.batch_size)

    def set_epoch(self, epoch: int) -> None:
        """Required for correct shuffling under DistributedSampler. Call once per epoch."""
        if self._train_sampler is not None:
            self._train_sampler.set_epoch(epoch)
