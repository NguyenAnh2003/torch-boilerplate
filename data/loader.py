from torch.utils.data import DataLoader, Dataset


class TorchDataset(Dataset):
    def __init__(self):
        self.dataset = None

    def __getitem__(self, idx):
        return

    def __len__(self):
        return len(self.dataset)


class TorchLoader(DataLoader):
    def __init__(self, *args, **kwargs):
        super(TorchLoader, self).__init__(*args, **kwargs)

    def collate_function(self, batch):
        pass