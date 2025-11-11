import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from model import AxionCNN
from tqdm import tqdm

class AxionDataset(Dataset):
    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = np.load(f"data/images/sample_{int(row.id):04d}.npy")
        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor([row.xi, row.Gmu], dtype=torch.float32)
        return img, label

def train():
    dataset = AxionDataset("data/labels.csv")
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = AxionCNN()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(10):
        running_loss = 0.0
        for img, label in tqdm(loader, desc=f"Epoch {epoch+1}"):
            pred = model(img)
            loss = loss_fn(pred, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}: Loss = {running_loss/len(loader):.4f}")

    torch.save(model.state_dict(), "axion_cnn.pth")
    print("✅ Model saved as axion_cnn.pth")

if __name__ == "__main__":
    train()
