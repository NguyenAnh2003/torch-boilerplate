from torch.utils.data import Dataset
from omegaconf import OmegaConf, DictConfig

class BaseModelingDataset(Dataset):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.dataset = None
        self.tokenizer = None

    def __getitem__(self, idx: int):
        return

    def __len__(self) -> int:
        assert self.dataset is not None
        return len(self.dataset)