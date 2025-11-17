# StrictDeepSphere/models/deepsphere_Z.py
import torch
import torch.nn as nn

from layers.fast_chebconv import FastChebConv
from layers.healpix_pool import healpix_pool

class DeepSphereZ(nn.Module):
    def __init__(self, L128, L64, L16, p128to64, p64to16):
        super().__init__()

        self.conv1 = FastChebConv(1, 40, K=32, laplacian=L128)
        self.conv2 = FastChebConv(40, 20, K=10, laplacian=L64)
        self.conv3 = FastChebConv(20, 10, K=5,  laplacian=L16)

        self.p128 = p128to64
        self.p64  = p64to16

        self.relu = nn.ReLU()
        self.fc = nn.Linear(10, 1)

    def forward(self, x):
        x = x.unsqueeze(-1)  # (B, N, 1)

        x = self.relu(self.conv1(x))
        x = healpix_pool(x, self.p128)

        x = self.relu(self.conv2(x))
        x = healpix_pool(x, self.p64)

        x = self.relu(self.conv3(x))
        x = x.mean(dim=1)

        return self.fc(x)
