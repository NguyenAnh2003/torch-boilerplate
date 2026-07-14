from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

from modules.submodules.checkpoint import CheckpointManager
from modules.submodules.distributed import DistributedContext, reduce_mean
from modules.submodules.ema import ModelEMA
from modules.submodules.logger import ExperimentLogger
from modules.submodules.schedulers import build_scheduler
from modules.metrics.train_metrics import AverageMeter, EarlyStopping, accuracy

logger = logging.getLogger(__name__)


@dataclass
class TrainState:
    epoch: int = 0
    global_step: int = 0
    best_metric: float | None = None


class Trainer:
    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        dist_ctx: DistributedContext,
        exp_logger: ExperimentLogger,
    ):
        self.cfg = cfg
        self.device = device
        self.dist_ctx = dist_ctx
        self.exp_logger = exp_logger
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.state = TrainState()

        self.raw_model = model.to(device)
        if cfg.train.compile:
            self.raw_model = torch.compile(self.raw_model)  # type: ignore[assignment]

        self.model: nn.Module = self.raw_model
        if dist_ctx.enabled:
            self.model = DDP(
                self.raw_model,
                device_ids=[dist_ctx.local_rank] if device.type == "cuda" else None,
                find_unused_parameters=cfg.distributed.get(
                    "find_unused_parameters", False
                ),
            )

        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.optimizer = self._build_optimizer()

        steps_per_epoch = len(train_loader) // max(1, cfg.train.grad_accum_steps)
        total_steps = steps_per_epoch * cfg.train.epochs
        warmup_steps = steps_per_epoch * cfg.train.scheduler.warmup_epochs
        self.scheduler = build_scheduler(
            self.optimizer,
            name=cfg.train.scheduler.name,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr_ratio=cfg.train.scheduler.min_lr_ratio,
        )

        self.amp_enabled = cfg.train.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp_enabled)

        self.ema: ModelEMA | None = None
        if cfg.train.ema.enabled:
            self.ema = ModelEMA(
                self.raw_model, decay=cfg.train.ema.decay, device=device
            )

        self.early_stopper: EarlyStopping | None = None
        if cfg.train.early_stopping.enabled:
            self.early_stopper = EarlyStopping(
                patience=cfg.train.early_stopping.patience,
                min_delta=cfg.train.early_stopping.min_delta,
                mode=cfg.train.early_stopping.mode,
            )

        self.ckpt_manager = CheckpointManager(
            directory=Path(cfg.output_dir) / cfg.train.checkpoint.dir,
            keep_last_k=cfg.train.checkpoint.keep_last_k,
        )

        if cfg.train.resume_from:
            self._resume(cfg.train.resume_from)

    # ------------------------------------------------------------------ #
    # Setup helpers
    # ------------------------------------------------------------------ #
    def _build_optimizer(self) -> torch.optim.Optimizer:
        cfg = self.cfg.train
        # Don't weight-decay biases / norm layers — standard best practice.
        decay, no_decay = [], []
        for name, param in self.raw_model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or name.endswith(".bias"):
                no_decay.append(param)
            else:
                decay.append(param)

        groups = [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

        if cfg.optimizer == "adamw":
            return torch.optim.AdamW(groups, lr=cfg.lr)
        if cfg.optimizer == "sgd":
            return torch.optim.SGD(
                groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=True
            )
        raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

    def _resume(self, path: str) -> None:
        state = self.ckpt_manager.load(path, map_location=str(self.device))
        self.raw_model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state.get("scheduler") is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        if self.ema is not None and state.get("ema") is not None:
            self.ema.load_state_dict(state["ema"])
        self.scaler.load_state_dict(state["scaler"])
        self.state = TrainState(**state["train_state"])
        logger.info("Resumed from %s at epoch %d", path, self.state.epoch)

    def _save_checkpoint(self, is_best: bool) -> None:
        if not self.dist_ctx.is_main_process:
            return
        state: dict[str, Any] = {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "scaler": self.scaler.state_dict(),
            "train_state": vars(self.state),
            "config": self.cfg,
        }
        self.ckpt_manager.save(state, epoch=self.state.epoch, is_best=is_best)

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def fit(self) -> None:
        cfg = self.cfg.train
        for epoch in range(self.state.epoch, cfg.epochs):
            self.state.epoch = epoch
            if hasattr(self.train_loader, "sampler") and hasattr(
                self.train_loader.sampler, "set_epoch"
            ):
                self.train_loader.sampler.set_epoch(epoch)

            train_metrics = self._run_epoch(train=True)
            val_metrics = self._run_epoch(train=False)

            if self.dist_ctx.is_main_process:
                merged = {f"train/{k}": v for k, v in train_metrics.items()}
                merged.update({f"val/{k}": v for k, v in val_metrics.items()})
                merged["lr"] = self.optimizer.param_groups[0]["lr"]
                self.exp_logger.log_scalars(merged, step=epoch)
                logger.info(
                    "Epoch %d | train_loss=%.4f train_acc=%.2f | val_loss=%.4f val_acc=%.2f",
                    epoch,
                    train_metrics["loss"],
                    train_metrics["acc"],
                    val_metrics["loss"],
                    val_metrics["acc"],
                )

            monitored = (
                val_metrics["acc"]
                if cfg.early_stopping.monitor == "val_acc"
                else val_metrics["loss"]
            )
            is_best = False
            if self.early_stopper is not None:
                is_best = self.early_stopper.step(monitored)
            elif self.state.best_metric is None or monitored > self.state.best_metric:
                is_best = True
                self.state.best_metric = monitored

            if is_best:
                self.state.best_metric = monitored

            should_save = (epoch % cfg.checkpoint.save_every_n_epochs == 0) or (
                epoch == cfg.epochs - 1
            )
            if should_save:
                self._save_checkpoint(is_best=is_best and cfg.checkpoint.save_best)

            if self.early_stopper is not None and self.early_stopper.should_stop:
                logger.info(
                    "Early stopping triggered at epoch %d (best=%.4f)",
                    epoch,
                    self.early_stopper.best,
                )
                break

    def _run_epoch(self, train: bool) -> dict[str, float]:
        loader = self.train_loader if train else self.val_loader
        self.model.train(train)

        loss_meter, acc_meter = AverageMeter(), AverageMeter()
        grad_accum = self.cfg.train.grad_accum_steps
        pbar = tqdm(
            loader,
            disable=not self.dist_ctx.is_main_process,
            desc=f"{'train' if train else 'val'} epoch {self.state.epoch}",
        )

        self.optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            for step, (inputs, targets) in enumerate(pbar):
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                with torch.autocast(
                    device_type=self.device.type, enabled=self.amp_enabled
                ):
                    logits = self.model(inputs)
                    loss = self.criterion(logits, targets)
                    if train:
                        loss = loss / grad_accum

                if train:
                    self.scaler.scale(loss).backward()
                    if (step + 1) % grad_accum == 0:
                        if self.cfg.train.grad_clip_norm:
                            self.scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(
                                self.raw_model.parameters(),
                                self.cfg.train.grad_clip_norm,
                            )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad(set_to_none=True)
                        if self.scheduler is not None:
                            self.scheduler.step()
                        if self.ema is not None:
                            self.ema.update(self.raw_model)
                        self.state.global_step += 1

                batch_loss = loss.detach() * (grad_accum if train else 1)
                batch_loss = reduce_mean(batch_loss, self.dist_ctx)
                top1 = accuracy(logits.detach(), targets, topk=(1,))[0]

                loss_meter.update(batch_loss.item(), n=inputs.size(0))
                acc_meter.update(top1, n=inputs.size(0))
                pbar.set_postfix(loss=loss_meter.avg, acc=acc_meter.avg)

        return {"loss": loss_meter.avg, "acc": acc_meter.avg}

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, use_ema: bool = False) -> dict[str, float]:
        """Standalone evaluation pass (e.g. against the held-out test set)."""
        model = (
            self.ema.module if (use_ema and self.ema is not None) else self.raw_model
        )
        model.eval()

        loss_meter, acc_meter = AverageMeter(), AverageMeter()
        for inputs, targets in tqdm(
            loader, desc="evaluate", disable=not self.dist_ctx.is_main_process
        ):
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with torch.autocast(device_type=self.device.type, enabled=self.amp_enabled):
                logits = model(inputs)
                loss = self.criterion(logits, targets)
            top1 = accuracy(logits, targets, topk=(1,))[0]
            loss_meter.update(loss.item(), n=inputs.size(0))
            acc_meter.update(top1, n=inputs.size(0))

        return {"loss": loss_meter.avg, "acc": acc_meter.avg}
