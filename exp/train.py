"""Main training entry point.

Single GPU / CPU:
    python train.py

Override config from CLI (Hydra):
    python train.py model=resnet data=cifar10 train.lr=1e-3 train.epochs=100

Multi-GPU (DDP) on one node with 4 GPUs:
    torchrun --nproc_per_node=4 train.py distributed.enabled=true

Resume from a checkpoint:
    python train.py train.resume_from=outputs/.../checkpoints/checkpoint_best.pt
"""

from __future__ import annotations

import logging

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from data.datamodule import DataModule
from utils.registry import build_model
from modules.trainer import Trainer
from modules.distributed import cleanup_distributed, setup_distributed
from modules.logger import ExperimentLogger, setup_logging
from utils.seed import seed_everything


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # setup_distributed() auto no-ops (returns a disabled context) unless launched via torchrun,
    # so it's always safe to call regardless of cfg.distributed.enabled.
    dist_ctx = setup_distributed(backend=cfg.distributed.backend)

    logger = setup_logging(level=cfg.logging.level, rank=dist_ctx.rank)
    if dist_ctx.is_main_process:
        logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    seed_everything(
        cfg.seed + dist_ctx.rank
    )  # decorrelate augmentation streams across ranks

    if cfg.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available; falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(
            cfg.device if not dist_ctx.enabled else f"cuda:{dist_ctx.local_rank}"
        )

    datamodule = DataModule(cfg.data, dist_ctx)
    datamodule.setup()
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    model = build_model(cfg.model)
    if dist_ctx.is_main_process:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(
            "Model '%s' — %.2fM trainable parameters", cfg.model.name, n_params / 1e6
        )

    exp_logger = ExperimentLogger(
        log_dir=cfg.output_dir,
        use_tensorboard=cfg.logging.tensorboard,
        use_wandb=cfg.logging.wandb,
        wandb_project=cfg.logging.wandb_project,
        wandb_config=OmegaConf.to_container(cfg, resolve=True),
        is_main_process=dist_ctx.is_main_process,
    )

    trainer = Trainer(
        cfg=cfg,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        dist_ctx=dist_ctx,
        exp_logger=exp_logger,
    )

    try:
        trainer.fit()
    finally:
        exp_logger.close()
        cleanup_distributed(dist_ctx)


if __name__ == "__main__":
    main()
