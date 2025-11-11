import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from model import AxionCNN
import pandas as pd
import os

# ---------- Grad-CAM ----------
def gradcam(model, img_tensor, target_index=0):
    """Compute Grad-CAM heatmap for one channel."""
    model.eval()
    img_tensor = img_tensor.unsqueeze(0)  # (1, 1, H, W)
    gradients = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    def forward_hook(module, input, output):
        activations.append(output)

    # Register hooks on last conv layer
    hook_f = model.conv3.register_forward_hook(forward_hook)
    hook_b = model.conv3.register_backward_hook(backward_hook)

    output = model(img_tensor)
    loss = output[0, target_index]  # choose xi(0) or Gmu(1)
    model.zero_grad()
    loss.backward()

    grads = gradients[0].detach()
    acts = activations[0].detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * acts).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = cam.squeeze().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min())

    hook_f.remove()
    hook_b.remove()

    return cam

# ---------- Visualization utilities ----------
def show_gradcam(image_path, model_path="axion_cnn.pth", target_index=0):
    """Overlay Grad-CAM heatmap on input image."""
    img = np.load(image_path)
    img_t = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
    model = AxionCNN()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))

    cam = gradcam(model, img_t, target_index)
    plt.figure(figsize=(5, 5))
    plt.imshow(img, cmap="gray")
    plt.imshow(cam, cmap="inferno", alpha=0.5)
    plt.title("Grad-CAM (target=%s)" % ("xi" if target_index==0 else "Gmu"))
    plt.axis("off")
    plt.savefig(f"outputs/gradcam_{os.path.basename(image_path).replace('.npy','.png')}")
    plt.show()

# ---------- Scatter plot of predicted vs true ----------
def plot_predictions(model_path="axion_cnn.pth", csv_path="data/labels.csv"):
    from train import AxionDataset
    from torch.utils.data import DataLoader
    model = AxionCNN()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    ds = AxionDataset(csv_path)
    loader = DataLoader(ds, batch_size=32)
    preds, truths = [], []
    for img, label in loader:
        with torch.no_grad():
            p = model(img)
        preds.append(p.numpy())
        truths.append(label.numpy())

    preds = np.concatenate(preds)
    truths = np.concatenate(truths)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = ["xi", "Gmu"]
    for i in range(2):
        axes[i].scatter(truths[:, i], preds[:, i], alpha=0.6)
        axes[i].plot([truths[:, i].min(), truths[:, i].max()],
                     [truths[:, i].min(), truths[:, i].max()], 'r--')
        axes[i].set_xlabel(f"True {labels[i]}")
        axes[i].set_ylabel(f"Predicted {labels[i]}")
        axes[i].set_title(f"{labels[i]} prediction")
    plt.tight_layout()
    plt.savefig("outputs/prediction_scatter.png")
    plt.show()

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    show_gradcam("data/images/sample_0045.npy", target_index=0)
    plot_predictions()
