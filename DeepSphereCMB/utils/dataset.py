# StrictDeepSphere/utils/dataset.py
import torch
from torch.utils.data import Dataset

class HealpixDataset(Dataset):
    def __init__(self, maps, labels):
        self.maps = maps
        self.labels = labels

    def __len__(self):
        return len(self.maps)

    def __getitem__(self, idx):
        x = torch.tensor(self.maps[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y
