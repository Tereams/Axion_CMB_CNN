# StrictDeepSphere/layers/fast_chebconv.py
import torch
import torch.nn as nn

@torch.jit.script
def cheb_sparse_mm(L, X):
    # TorchScript wrapper for sparse.mm
    return torch.sparse.mm(L, X)

class FastChebConv(nn.Module):

    def __init__(self, in_ch, out_ch, K, laplacian):
        super().__init__()
        self.K = K

        # sparse Laplacian stays on CPU
        self.L = laplacian.to('cpu')
        self.theta = nn.Parameter(torch.randn(K, in_ch, out_ch) * 0.1)

    def forward(self, x):
        # x: (B, N, Cin)
        B, N, Cin = x.shape
        Cout = self.theta.shape[-1]

        # T_0
        Tkm2 = x
        out = torch.einsum("bnc,kco->bno", Tkm2, self.theta[0:1])

        if self.K == 1:
            return out

        # T_1 = L @ T_0 (batched sparse.mm)
        Tkm1 = torch.empty_like(Tkm2)
        for b in range(B):
            Tkm1[b] = cheb_sparse_mm(self.L, Tkm2[b])

        out = out + torch.einsum("bnc,kco->bno", Tkm1, self.theta[1:2])

        # Higher-order Chebyshev recursion
        for k in range(2, self.K):
            Tk = torch.empty_like(Tkm1)

            # batched sparse.mm again
            for b in range(B):
                Tk[b] = 2 * cheb_sparse_mm(self.L, Tkm1[b]) - Tkm2[b]

            out = out + torch.einsum("bnc,kco->bno", Tk, self.theta[k:k+1])

            Tkm2, Tkm1 = Tkm1, Tk

        return out