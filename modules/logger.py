from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

try:
    from rich.logging import RichHandler

    _HAS_RICH = True
except ImportError:  # pragma: no cover
    _HAS_RICH = False


def setup_logging(level: str = "INFO", rank: int = 0) -> logging.Logger:
    """Configure the root logger. Non-main ranks are silenced to WARNING+."""
    effective_level = level if rank == 0 else "WARNING"
    handlers = (
        [RichHandler(rich_tracebacks=True)] if _HAS_RICH else [logging.StreamHandler()]
    )
    logging.basicConfig(
        level=effective_level,
        format=(
            "%(message)s"
            if _HAS_RICH
            else "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        ),
        datefmt="[%X]",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("torch_template")


class ExperimentLogger:
    """Thin wrapper unifying TensorBoard and (optional) Weights & Biases logging
    behind a single `.log_scalars(...)` call, active only on the main process.
    """

    def __init__(
        self,
        log_dir: str | Path,
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: str | None = None,
        wandb_config: dict | None = None,
        is_main_process: bool = True,
    ):
        self.is_main_process = is_main_process
        self._tb_writer = None
        self._wandb = None

        if not is_main_process:
            return

        if use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self._tb_writer = SummaryWriter(log_dir=str(log_dir))

        if use_wandb:
            import wandb

            wandb.init(project=wandb_project, config=wandb_config, dir=str(log_dir))
            self._wandb = wandb

    def log_scalars(self, metrics: dict[str, Any], step: int) -> None:
        if not self.is_main_process:
            return
        if self._tb_writer is not None:
            for key, value in metrics.items():
                self._tb_writer.add_scalar(key, value, step)
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.close()
        if self._wandb is not None:
            self._wandb.finish()
