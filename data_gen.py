import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import pandas as pd
import os
import argparse

def generate_background(size=64, smooth=1.5):
    """Generate a smooth random background to mimic CMB structure."""
    img = np.random.randn(size, size)
    return gaussian_filter(img, sigma=smooth)

def add_string_disturbances(img, num_strings=5, strength=0.3):
    """Add random linear disturbances to simulate axion strings."""
    h, w = img.shape
    for _ in range(num_strings):
        x0, y0 = np.random.randint(0, w), np.random.randint(0, h)
        angle = np.random.uniform(0, np.pi)
        length = np.random.randint(w//2, w)
        dx, dy = np.cos(angle), np.sin(angle)

        for t in np.linspace(-length/2, length/2, length):
            x, y = int(x0 + t*dx), int(y0 + t*dy)
            if 0 <= x < w and 0 <= y < h:
                img[y, x] += np.random.uniform(-strength, strength)
    return img

def generate_sample(size=64):
    """Generate a single birefringence map and its parameters."""
    # Physical-like parameters
    xi = np.random.uniform(1.0, 10.0)          # string density
    Gmu = np.random.uniform(1e-9, 1e-6)        # string tension
    strength = np.log10(Gmu) + 9               # control noise amplitude

    img = generate_background(size)
    img = add_string_disturbances(img, num_strings=int(xi), strength=strength*0.05)
    img = (img - img.min()) / (img.max() - img.min())  # normalize
    return img, xi, Gmu

def main(args):
    os.makedirs("data/images", exist_ok=True)
    records = []
    for i in range(args.num_samples):
        img, xi, Gmu = generate_sample(args.img_size)
        np.save(f"data/images/sample_{i:04d}.npy", img)
        records.append({"id": i, "xi": xi, "Gmu": Gmu})
    pd.DataFrame(records).to_csv("data/labels.csv", index=False)
    print(f"✅ Generated {args.num_samples} samples at data/images/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--img_size", type=int, default=64)
    args = parser.parse_args()
    main(args)
