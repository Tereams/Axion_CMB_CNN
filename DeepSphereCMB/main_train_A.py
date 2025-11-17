# StrictDeepSphere/main_train_A.py

import numpy as np
import torch

from build_graph.build_laplacian import build_normalized_laplacian
from build_graph.build_pooling import build_parent_index

from models.deepsphere_A import DeepSphereA
from utils.dataset import HealpixDataset
from train.train_model import train_model
from torch.utils.data import DataLoader


def load_data():
    train_maps = np.load("training_data/train_maps.npy", mmap_mode="r")
    train_labels = np.load("training_data/train_A.npy", mmap_mode="r")

    val_maps = np.load("training_data/val_maps.npy", mmap_mode="r")
    val_labels = np.load("training_data/val_A.npy", mmap_mode="r")

    train = HealpixDataset(train_maps, train_labels)
    val = HealpixDataset(val_maps, val_labels)
    return train, val


def main():
    print("Building Laplacians...")
    L128 = build_normalized_laplacian(128)
    L32  = build_normalized_laplacian(32)
    L16  = build_normalized_laplacian(16)
    L8   = build_normalized_laplacian(8)

    print("Building parent pooling indices...")
    p128to64 = build_parent_index(128)  # 128 → 64
    p64to32  = build_parent_index(64)   # 64 → 32
    p32to16  = build_parent_index(32)   # 32 → 16
    p16to8   = build_parent_index(16)   # 16 → 8

    print("Loading data...")
    train_set, val_set = load_data()

    train_loader = DataLoader(train_set, batch_size=8, shuffle=True)
    val_loader   = DataLoader(val_set, batch_size=8)

    print("Building A-network model...")
    model = DeepSphereA(
        L128, L32, L16, L8,
        p128to64, p64to32, p32to16, p16to8
    )

    print("Training A-network...")
    train_model(model, train_loader, val_loader, device="cuda")


if __name__ == "__main__":
    main()
