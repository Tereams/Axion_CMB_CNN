# StrictDeepSphere/models/deepsphere_A.py
import torch
import torch.nn as nn

from layers.fast_chebconv import FastChebConv
from layers.healpix_pool import healpix_pool


class DeepSphereA(nn.Module):
    """
    Strict implementation of DeepSphere A-network (Table 3).
    Requires Laplacians at nside 128, 64, 32.
    And pooling indices: 128→64, 64→32
    """
    def __init__(self,
                 L128, L32, L16, L8,
                 p128to64, p64to32, p32to16, p16to8,
                 device="cuda"):
        super().__init__()

         # ----- Stage 1: @128 -----
        self.conv1 = FastChebConv(1, 8, K=5, laplacian=L128)

        # ----- Stage 2: @32 -----
        self.conv2 = FastChebConv(8, 16, K=5, laplacian=L32)
        self.conv3 = FastChebConv(16, 16, K=5, laplacian=L32)

        # ----- Stage 3: @16 -----
        self.conv4 = FastChebConv(16, 32, K=5, laplacian=L16)
        self.conv5 = FastChebConv(32, 32, K=5, laplacian=L16)

        # ----- Stage 4: @8 -----
        self.conv6 = FastChebConv(32, 64, K=5, laplacian=L8)

        # Pooling maps
        self.p128 = p128to64
        self.p64  = p64to32
        self.p32  = p32to16
        self.p16  = p16to8

        self.relu = nn.ReLU()
        self.fc   = nn.Linear(64, 1).to(device)

    def forward(self, x):
        # x: (B, 196608)
        x = x.to('cpu')
        x = x.unsqueeze(-1)  # (B, N, 1)
        # ----- @128 -----
        x = self.relu(self.conv1(x))    # (B, 196608, 8)
        # Table 3: MaxPool(p=2) → 12288
        x = healpix_pool(x, self.p128)  # 128→64
        x = healpix_pool(x, self.p64)   # 64→32

        # ----- @32 -----
        x = self.relu(self.conv2(x))    # (B, 12288, 16)
        x = self.relu(self.conv3(x))    # (B, 12288, 16)
        x = healpix_pool(x, self.p32)   # 32→16

        # ----- @16 -----
        x = self.relu(self.conv4(x))    # (B, 3072, 32)
        x = self.relu(self.conv5(x))    # (B, 3072, 32)
        x = healpix_pool(x, self.p16)   # 16→8

        # ----- @8 -----
        x = self.relu(self.conv6(x))    # (B, 768, 64)

        # GAP
        x = x.mean(dim=1)               # (B, 64)

        x = x.to(self.device)
        return self.fc(x)
    
    def to(self, device):
        # only move fc layer
        self.fc = self.fc.to(device)
        self.device = device
        return self
