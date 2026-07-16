from torch.utils.data import Dataset
from omegaconf import OmegaConf, DictConfig
from dataclasses import dataclass
import torch
from typing import Optional, Callable
from modules.submodules.tokenizers import build_tokenizer

@dataclass
class ItemOutput:
    transcript: torch.IntTensor
    labels: torch.IntTensor

class BaseModelDataset(Dataset):
    def __init__(self, cfg: DictConfig, transform: Optional[Callable]) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.tokenizer = build_tokenizer(self.cfg)
        self.dataset = self.setup_ds()
        self.transform = transform

    def setup_ds(self):
        return

    def __getitem__(self, idx: int):
        return

    def __len__(self) -> int:
        return len(self.dataset)