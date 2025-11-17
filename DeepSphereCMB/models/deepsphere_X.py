# StrictDeepSphere/models/deepsphere_X.py
import torch
import torch.nn as nn

from layers.fast_chebconv import FastChebConv
from layers.healpix_pool import healpix_pool


class DeepSphereX(nn.Module):
    """
    Strict implementation of DeepSphere X-network (Table 4).
    Requires Laplacians at nside 128, 64, 32.
    And pooling indices: 128→64, 64→32
    """
    def __init__(self,
                 L128, L32, L16, L8,
                 p128to64, p64to32, p32to16, p16to8,
                 device="cuda"):
        super().__init__()

        # -------- Stage 1: conv1, conv2 @ nside = 128 --------
        self.conv1 = FastChebConv(1,   16, K=5, laplacian=L128)
        self.conv2 = FastChebConv(16,  32, K=5, laplacian=L128)

        # -------- Stage 2: conv3, conv4 @ nside = 32 --------
        # (after 128→64→32 pooling)
        self.conv3 = FastChebConv(32,  64,  K=5, laplacian=L32)
        self.conv4 = FastChebConv(64,  128, K=5, laplacian=L32)

        # -------- Stage 3: conv5, conv6 @ nside = 16 --------
        self.conv5 = FastChebConv(128, 256, K=5, laplacian=L16)
        self.conv6 = FastChebConv(256, 512, K=5, laplacian=L16)

        # -------- Stage 4: conv7, conv8 @ nside = 8 --------
        self.conv7 = FastChebConv(512, 512, K=5, laplacian=L8)
        self.conv8 = FastChebConv(512, 512, K=5, laplacian=L8)

        # pooling indices (all on CPU)
        self.p128 = p128to64
        self.p64  = p64to32
        self.p32  = p32to16
        self.p16  = p16to8

        self.relu = nn.ReLU()

        self.fc1 = nn.Linear(512, 128).to(device)
        self.fc2 = nn.Linear(128, 1).to(device)

    def forward(self, x):
         # x: (B, 196608)
        x = x.to("cpu")
        x = x.unsqueeze(-1)  # (B, Npix, 1)

        # -------- 128 level (Npix=196608) --------
        x = self.relu(self.conv1(x))     # (B, 196608, 16)
        x = self.relu(self.conv2(x))     # (B, 196608, 32)

        # MaxPool p=2  (paper): 128 → 32
        # Implemented as: 128→64→32
        x = healpix_pool(x, self.p128)   # (B, 49152, 32)  nside=64
        x = healpix_pool(x, self.p64)    # (B, 12288, 32)  nside=32

        # -------- 32 level (Npix=12288) --------
        x = self.relu(self.conv3(x))     # (B, 12288, 64)
        x = self.relu(self.conv4(x))     # (B, 12288, 128)

        # MaxPool p=1 (paper): 32 → 16
        x = healpix_pool(x, self.p32)    # (B, 3072, 128)  nside=16

        # -------- 16 level (Npix=3072) --------
        x = self.relu(self.conv5(x))     # (B, 3072, 256)
        x = self.relu(self.conv6(x))     # (B, 3072, 512)

        # MaxPool p=1 (paper): 16 → 8
        x = healpix_pool(x, self.p16)    # (B, 768, 512)   nside=8

        # -------- 8 level (Npix=768) --------
        x = self.relu(self.conv7(x))     # (B, 768, 512)
        x = self.relu(self.conv8(x))     # (B, 768, 512)

        # Global average pooling
        x = x.mean(dim=1)                # (B, 512)

        # Dense layers on GPU
        x = x.to(self.device)
        x = self.relu(self.fc1(x))       # (B, 128)
        return self.fc2(x)               # (B, 1)
    
    def to(self, device):
        # only move fc layer
        self.fc1 = self.fc1.to(device)
        self.fc2 = self.fc2.to(device)
        self.device = device
        return self
