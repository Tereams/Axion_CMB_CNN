# ==========================================
# visualize_lcm.py
# Usage: python visualize_lcm.py path/to/map_000000.npy
# Output: raw_map.png, smoothed_map.png, gradient_map.png
# ==========================================

import sys
import numpy as np
import matplotlib.pyplot as plt
import healpy as hp
from scipy.ndimage import gaussian_filter


# -------------------------------------------------
# -------------------------------------------------
def inspect_and_normalize(m):
    vmin = float(m.min())
    vmax = float(m.max())
    mean = float(m.mean())
    std  = float(m.std())

    print(f"[stats] min={vmin:.3e}, max={vmax:.3e}, mean={mean:.3e}, std={std:.3e}")

    if std < 1e-10:
        print("[WARN] std 太小，说明这张 map 几乎是常数，画出来只能是一块颜色。")
        return m

    m_norm = (m - mean) / std
    print("[info] 已做标准化 (m - mean) / std")
    return m_norm


# ------------------------------------------------
# -------------------------------------------------
def save_raw_map(m, out="raw_map.png"):
    plt.figure(figsize=(10, 5))
    hp.mollview(
        m,
        title="Raw Birefringence Map (normalized)",
        unit="arb. units",
        cmap="inferno",
        min=np.percentile(m, 1),
        max=np.percentile(m, 99)
    )
    hp.graticule()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved {out}")


# -------------------------------------------------
# -------------------------------------------------
def save_smoothed_map(m, sigma=1.5, out="smoothed_map.png"):
    m_smooth = gaussian_filter(m, sigma=sigma)

    plt.figure(figsize=(10, 5))
    hp.mollview(
        m_smooth,
        title=f"Smoothed Map (Gaussian σ={sigma}, normalized input)",
        unit="arb. units",
        cmap="inferno",
        min=np.percentile(m_smooth, 1),
        max=np.percentile(m_smooth, 99)
    )
    hp.graticule()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved {out}")

    return m_smooth


# -------------------------------------------------
# -------------------------------------------------
def healpix_to_grid(m, nlat=256, nlon=512):
    theta = np.linspace(1e-3, np.pi - 1e-3, nlat)
    phi   = np.linspace(0, 2*np.pi, nlon)

    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")

    pix = hp.ang2pix(
        hp.get_nside(m),
        theta_grid,
        phi_grid
    )

    return m[pix], theta_grid, phi_grid


# -------------------------------------------------
# -------------------------------------------------
def compute_gradient(grid):
    gx, gy = np.gradient(grid)
    return np.sqrt(gx**2 + gy**2)


def save_gradient_map(m, out="gradient_map.png"):
    grid, theta_grid, phi_grid = healpix_to_grid(m)

    grad = compute_gradient(grid)

    vmin = np.percentile(grad, 5)
    vmax = np.percentile(grad, 99)

    plt.figure(figsize=(10, 4))

    plt.imshow(
        grad,
        origin="lower",
        aspect="auto",
        extent=[0, 360, 0, 180],
        vmin=vmin,
        vmax=vmax
    )
    plt.xlabel("Longitude [deg]")
    plt.ylabel("Colatitude [deg]")
    plt.title("Gradient Magnitude (equirectangular)")
    plt.colorbar(label="|∇m|")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"[+] Saved {out}")


# -------------------------------------------------
# 5. main
# -------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python visualize_lcm.py path/to/map_000000.npy")
        return

    path = sys.argv[1]
    print(f"[+] Loading map: {path}")
    m_raw = np.load(path)

    m = inspect_and_normalize(m_raw)

    save_raw_map(m)
    save_smoothed_map(m, sigma=1.5)
    save_gradient_map(m)

    print("[✓] All done!")


if __name__ == "__main__":
    main()
