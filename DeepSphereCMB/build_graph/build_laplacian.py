# StrictDeepSphere/build_graph/build_laplacian.py
import healpy as hp
import numpy as np
import torch
from scipy.sparse import coo_matrix

def build_healpix_adjacency(nside):
    npix = hp.nside2npix(nside)
    rows, cols = [], []

    for i in range(npix):
        neigh = hp.get_all_neighbours(nside, i)
        neigh = neigh[neigh >= 0]
        for j in neigh:
            rows.append(i)
            cols.append(j)

    rows = np.array(rows)
    cols = np.array(cols)

    # make undirected
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(npix, npix))
    A = (A + A.T)
    A.data[:] = 1  # ensure binary adjacency
    A.eliminate_zeros()
    return A

def build_normalized_laplacian(nside):
    A = build_healpix_adjacency(nside)
    deg = np.array(A.sum(axis=1)).flatten()

    D_inv_sqrt = 1.0 / np.sqrt(deg + 1e-9)
    D_inv_sqrt_mat = coo_matrix((D_inv_sqrt, (np.arange(len(deg)), np.arange(len(deg)))), shape=A.shape)

    I = coo_matrix(
        (np.ones_like(deg), (np.arange(len(deg)), np.arange(len(deg)))),
        shape=A.shape
    )
    L = I - D_inv_sqrt_mat @ A @ D_inv_sqrt_mat
    
    # convert to torch sparse
    L = L.tocoo()
    coords = np.vstack((L.row, L.col)).astype(np.int64)
    indices = torch.from_numpy(coords)
    # indices = torch.tensor([L.row, L.col], dtype=torch.long)
    values = torch.tensor(L.data, dtype=torch.float32)
    L_torch = torch.sparse_coo_tensor(indices, values, size=L.shape)
    L_torch = L_torch.coalesce()
    return L_torch
