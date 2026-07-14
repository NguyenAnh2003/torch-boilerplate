from __future__ import annotations

import logging

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from data.datamodule import DataModule
from modules.utils.registry import build_model
from modules.submodules.checkpoint import CheckpointManager
from modules.submodules.distributed import DistributedContext
from modules.submodules.ema import ModelEMA
from modules.submodules.logger import setup_logging
from modules.metrics.train_metrics import AverageMeter
from modules.utils.seed import seed_everything

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    setup_logging(level=cfg.logging.level)
    seed_everything(cfg.seed)

    checkpoint_path = cfg.get("checkpoint")
    if not checkpoint_path:
        raise ValueError("Pass checkpoint=<path> on the command line.")

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    dist_ctx = DistributedContext(enabled=False)

    datamodule = DataModule(cfg.data, dist_ctx)
    datamodule.setup()
    test_loader = datamodule.test_dataloader()

    model = build_model(cfg.model).to(device)
    state = CheckpointManager.load(checkpoint_path, map_location=str(device))

    use_ema = cfg.get("eval_ema", False)
    if use_ema and state.get("ema") is not None:
        ema = ModelEMA(model, device=device)
        ema.load_state_dict(state["ema"])
        model = ema.module
        logger.info("Evaluating EMA weights.")
    else:
        model.load_state_dict(state["model"])
        logger.info("Evaluating raw model weights.")

    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()

    with torch.no_grad():
        for inputs, targets in test_loader:
            pass

    logger.info("Test loss=%.4f | Test acc=%.2f%%", loss_meter.avg, acc_meter.avg)


if __name__ == "__main__":
    main()
