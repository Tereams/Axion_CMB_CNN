# StrictDeepSphere/build_graph/build_pooling.py
import healpy as hp
import numpy as np
import torch

def build_parent_index(nside_in):
    """Compute parent pixel index for nside -> nside/2 pooling."""
    nside_out = nside_in // 2
    npix_in = hp.nside2npix(nside_in)
    parent = np.zeros(npix_in, dtype=np.int64)

    for i in range(npix_in):
        theta, phi = hp.pix2ang(nside_in, i)
        parent[i] = hp.ang2pix(nside_out, theta, phi)

    return torch.tensor(parent, dtype=torch.long)
