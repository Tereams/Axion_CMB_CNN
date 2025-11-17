# StrictDeepSphere/train/train_model.py

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

def train_model(model, train_loader, val_loader, lr=5e-3, epochs=200, decay=0.96, patience=8, device="cuda"):
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_loss = 1e9
    wait = 0

    history = {"train": [], "val": []}
    for ep in range(epochs):

        # LR decay
        for g in opt.param_groups:
            g['lr'] *= decay

        # ---- TRAIN ----
        model.train()
        train_loss = 0
        for x, y in tqdm(train_loader):
            x = x.to(device)
            y = y.to(device)

            opt.zero_grad()
            pred = model(x)
            loss = loss_fn(pred.squeeze(), y)
            loss.backward()
            opt.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ---- VAL ----
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss += loss_fn(pred.squeeze(), y).item()
        val_loss /= len(val_loader)

        print(f"[Epoch {ep}] Train={train_loss:.4f}  Val={val_loss:.4f}")

        # ---- ADD: save history ----
        history["train"].append(train_loss)
        history["val"].append(val_loss)

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            wait = 0
            torch.save({
                "model": model.state_dict(),
                "history": history
            }, "best.pt")
            print(" → saved best model")
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping.")
                break

    return model
