from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


class CheckpointManager:
    def __init__(self, directory: str | Path, keep_last_k: int = 3):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_last_k = keep_last_k
        self._saved: list[Path] = []

    def save(self, state: dict[str, Any], epoch: int, is_best: bool = False) -> Path:
        path = self.directory / f"checkpoint_epoch{epoch:04d}.pt"
        torch.save(state, path)
        self._saved.append(path)
        logger.info("Saved checkpoint: %s", path)

        if is_best:
            best_path = self.directory / "checkpoint_best.pt"
            torch.save(state, best_path)
            logger.info("Saved new best checkpoint: %s", best_path)

        self._rotate()
        return path

    def _rotate(self) -> None:
        while len(self._saved) > self.keep_last_k:
            stale = self._saved.pop(0)
            if stale.exists():
                stale.unlink()
                logger.debug("Removed old checkpoint: %s", stale)

    @staticmethod
    def load(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        # weights_only=False: our checkpoints intentionally bundle the OmegaConf
        # config alongside tensors. Only load checkpoints you trust the source of.
        return torch.load(path, map_location=map_location, weights_only=False)

    def latest(self) -> Path | None:
        checkpoints = sorted(self.directory.glob("checkpoint_epoch*.pt"))
        return checkpoints[-1] if checkpoints else None