import argparse
from omegaconf import OmegaConf, DictConfig

def add_training_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=50)
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--weight-decay", type=float, default=0.05)
    g.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    g.add_argument(
        "--momentum", type=float, default=0.9, help="used only when --optimizer sgd"
    )

    g.add_argument(
        "--scheduler",
        type=str,
        default="cosine_warmup",
        choices=["cosine_warmup", "none"],
    )
    g.add_argument("--warmup-epochs", type=int, default=5)
    g.add_argument("--min-lr-ratio", type=float, default=0.01)

    g.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="automatic mixed precision",
    )
    g.add_argument("--grad-accum-steps", type=int, default=1)
    g.add_argument("--grad-clip-norm", type=float, default=1.0)

    g.add_argument("--ema", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--ema-decay", type=float, default=0.999)

    g.add_argument(
        "--early-stopping", action=argparse.BooleanOptionalAction, default=True
    )
    g.add_argument("--early-stopping-patience", type=int, default=10)
    g.add_argument("--early-stopping-min-delta", type=float, default=0.001)
    g.add_argument(
        "--early-stopping-monitor",
        type=str,
        default="val_loss",
    )
    g.add_argument(
        "--early-stopping-mode", type=str, default="max", choices=["max", "min"]
    )

    g.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    g.add_argument("--save-every-n-epochs", type=int, default=1)
    g.add_argument("--keep-last-k", type=int, default=3)
    g.add_argument("--save-best", action=argparse.BooleanOptionalAction, default=True)

    g.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="wrap the model with torch.compile",
    )
    g.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="path to a checkpoint to resume training from",
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="defaults to '<model>_<data>' if not set",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="root directory; a timestamped run folder is created inside it",
    )

    dist = parser.add_argument_group("distributed")
    dist.add_argument(
        "--distributed", action=argparse.BooleanOptionalAction, default=False
    )
    dist.add_argument(
        "--dist-backend", type=str, default="nccl", choices=["nccl", "gloo"]
    )
    dist.add_argument(
        "--find-unused-parameters", action=argparse.BooleanOptionalAction, default=False
    )

    log = parser.add_argument_group("logging")
    log.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    log.add_argument(
        "--tensorboard", action=argparse.BooleanOptionalAction, default=True
    )
    log.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    log.add_argument("--wandb-project", type=str, default="torch-template")
    log.add_argument("--log-every-n-steps", type=int, default=50)

def add_model_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("model")
    g.add_argument(
        "--model",
        type=str,
        default="",
        help="which model target to build",
    )
    g.add_argument("--num-classes", type=int, default=10)

    # resnet-specific
    g.add_argument(
        "--variant",
        type=str,
        default="",
    )
    g.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=False)


def add_data_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("data")
    g.add_argument(
        "--data-train",
        type=str,
        default="",
        help="which dataset to use",
    )
    g.add_argument(
        "--data-val",
        type=str,
        default="",
        help="which dataset to use",
    )
    g.add_argument(
        "--data-test",
        type=str,
        default="",
        help="which dataset to use",
    )
    g.add_argument("--data-root", type=str, default="./data")
    g.add_argument("--num-workers", type=int, default=4)
    g.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument(
        "--persistent-workers", action=argparse.BooleanOptionalAction, default=True
    )
    g.add_argument("--batch-size", type=int, default=128)
    g.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="torch-template training CLI")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", type=str, default="cuda", choices=["cuda", "cpu", "mps"]
    )

    return parser

def get_configs(yml_path: str) -> DictConfig:
    return OmegaConf.load(yml_path)