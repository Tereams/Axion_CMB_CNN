# StrictDeepSphere/layers/fast_chebconv.py
import torch
import torch.nn as nn

def kron_laplacian(L, B):
    """
    Construct block-diagonal Laplacian for batch operation:
    L_big = kron(I_B, L)
    """
    I = torch.eye(B, device=L.device).to_sparse()
    return torch.kron(I, L)  # sparse ⊗ sparse → sparse

class FastChebConv(nn.Module):
    def __init__(self, in_ch, out_ch, K, laplacian):
        super().__init__()
        self.K = K
        self.L = laplacian.to('cpu')  # torch sparse Laplacian
        self.theta = nn.Parameter(torch.randn(K, in_ch, out_ch) * 0.1)

    def forward(self, x):
        # x: (B, Npix, in_ch)
        B, N, C_in = x.shape
        C_out = self.theta.shape[-1]

        # ------------------------------
        # Build block-diagonal L_big (B*N, B*N)
        # ------------------------------
        # Construction cost negligible compared to K sparse.mm
        L_big = kron_laplacian(self.L, B)   # sparse CPU

        T_k_minus_2 = x                        # T0
        out = torch.einsum("bnc,kco->bno", T_k_minus_2, self.theta[0:1])

        if self.K == 1:
            return out

        # Compute T1 = Lx
        # T_k_minus_1 = torch.stack([torch.sparse.mm(self.L, T_k_minus_2[b]) for b in range(B)])
        # out = out + torch.einsum("bnc,kco->bno", T_k_minus_1, self.theta[1:2])
        # ----------------------------------------------------
        # Compute T1 = L T0  (one sparse.mm batch)
        # ----------------------------------------------------
        T0_flat = T_k_minus_2.reshape(B*N, C_in)         # (B*N, C)
        T1_flat = torch.sparse.mm(L_big, T0_flat)        # (B*N, C)
        T_k_minus_1 = T1_flat.reshape(B, N, C_in)        # (B, N, C)

        out = out + torch.einsum("bnc,kco->bno",
                                 T_k_minus_1, self.theta[1:2])
        
        for k in range(2, self.K):
            # T_k = torch.stack([
                # torch.sparse.mm(self.L, T_k_minus_1[b]) for b in range(B)
            # ]) * 2 - T_k_minus_2
            # T_k = 2 L T_{k-1} - T_{k-2}
            Tk_minus_1_flat = T_k_minus_1.reshape(B*N, C_in)
            L_Tk_minus_1_flat = torch.sparse.mm(L_big, Tk_minus_1_flat)

            T_k = 2 * L_Tk_minus_1_flat.reshape(B, N, C_in) - T_k_minus_2

            out = out + torch.einsum("bnc,kco->bno", T_k, self.theta[k:k+1])

            T_k_minus_2 = T_k_minus_1
            T_k_minus_1 = T_k

        return out
