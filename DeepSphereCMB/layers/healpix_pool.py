# StrictDeepSphere/layers/healpix_pool.py
import torch

def healpix_pool(x, parent_idx, mode='mean'):
    # x: (B, Npix, C)
    B, N, C = x.shape
    Np = parent_idx.max().item() + 1

    out = torch.zeros((B, Np, C), device=x.device)

    if mode == 'mean':
        out.index_add_(1, parent_idx, x)
        counts = torch.bincount(parent_idx, minlength=Np).float().to(x.device)
        out = out / counts[None, :, None]

    return out
