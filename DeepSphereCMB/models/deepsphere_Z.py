import torch
import torch.nn as nn

from layers.fast_chebconv import FastChebConv
from layers.healpix_pool import healpix_pool


class DeepSphereZ(nn.Module):
    def __init__(self,
                 L128, L32, L8,
                 p128to64, p64to32, p32to16, p16to8,
                 device='cuda'):
        super().__init__()

        self.device = device  # GPU device for final dense layers

        # Chebyshev convolutions stay on CPU
        self.conv1 = FastChebConv(1, 40, K=32, laplacian=L128).to('cpu') # CPU
        self.conv2 = FastChebConv(40, 20, K=10, laplacian=L32).to('cpu')  # CPU
        self.conv3 = FastChebConv(20, 10, K=5,  laplacian=L8).to('cpu')  # CPU

        # Pooling index must stay on CPU
        self.p128 = p128to64   # 128 -> 64
        self.p64  = p64to32    # 64 -> 32
        self.p32  = p32to16    # 32 -> 16
        self.p16  = p16to8     # 16 -> 8

        # ReLU is lightweight; no problem on CPU
        self.relu = nn.ReLU()

        # Final dense layer lives on GPU
        self.fc = nn.Linear(10, 1).to(device)

    def forward(self, x):
        # x: (B, N)
        # 1 move input to CPU for Chebyshev conv
        x = x.to('cpu')
        x = x.unsqueeze(-1)  # (B, N, 1)

        # 2 CPU sparse Chebyshev convolution
        x = self.relu(self.conv1(x))
        x = healpix_pool(x, self.p128)
        x = healpix_pool(x, self.p64)

        x = self.relu(self.conv2(x))
        x = healpix_pool(x, self.p32)
        x = healpix_pool(x, self.p16)

        x = self.relu(self.conv3(x))  # shape (B, 16k, 10)

        # 3 Global average pooling on CPU
        x = x.mean(dim=1)  # (B, 10)

        # 4 Move final vector to GPU
        x = x.to(self.device)

        # 5 Final prediction on GPU
        return self.fc(x)
    
    def to(self, device):
        # only move fc layer
        self.fc = self.fc.to(device)
        self.device = device
        return self