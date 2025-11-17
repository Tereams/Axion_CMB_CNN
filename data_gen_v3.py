import os
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import healpy as hp
from tqdm import tqdm

# ==========================================
# Cosmology constants
# ==========================================
H0 = 67.0
Omega_r = 9e-5
Omega_m = 0.3
Omega_L = 0.7
c = 3e5

MAX_LOOPS = 256   # <-- static loop count for JAX


def H_np(z):
    return H0*np.sqrt(Omega_r*(1+z)**4 + Omega_m*(1+z)**3 + Omega_L)


# ==========================================
# A. PRECOMPUTATION (CPU)
# ==========================================
z_grid = np.linspace(0, 1100, 5000)

chi_grid = np.zeros_like(z_grid)
for i, z in enumerate(z_grid):
    zs = np.linspace(0, z, 300)
    integrand = 1.0 / H_np(zs)
    chi_grid[i] = np.trapezoid(integrand, zs) * c

p_grid = H_np(z_grid)**2 * (1+z_grid)**(-3) * chi_grid**2
cdf = np.cumsum(p_grid)
cdf /= cdf[-1]

I_exact = np.trapezoid(p_grid, z_grid)

# convert to jax arrays
z_grid_j = jnp.array(z_grid)
chi_grid_j = jnp.array(chi_grid)
cdf_j = jnp.array(cdf)
I_exact_j = jnp.array(I_exact)


# ==========================================
# GPU interpolation
# ==========================================
def chi(z):
    return jnp.interp(z, z_grid_j, chi_grid_j)

def H(z):
    return H0 * jnp.sqrt(Omega_r*(1+z)**4 + Omega_m*(1+z)**3 + Omega_L)


# ==========================================
# Random sampling
# ==========================================
def sample_z(key):
    u = jax.random.uniform(key)
    return jnp.interp(u, cdf_j, z_grid_j)

def sample_params(key):
    k1, k2, k3 = jax.random.split(key, 3)

    log_zeta = jax.random.uniform(k1, minval=jnp.log10(0.3), maxval=jnp.log10(3.0))
    log_A    = jax.random.uniform(k2, minval=jnp.log10(0.1), maxval=jnp.log10(1.0))
    log_xi   = jax.random.uniform(k3, minval=jnp.log10(3.0), maxval=jnp.log10(30.0))

    return log_zeta, log_A, log_xi


# ==========================================
# Angular distance
# ==========================================
def ang_dist(th0, ph0, th, ph):
    return jnp.arccos(
        jnp.sin(th0)*jnp.sin(th)*jnp.cos(ph-ph0) +
        jnp.cos(th0)*jnp.cos(th)
    )


# ==========================================
# Single map generator (STATIC loops)
# ==========================================
@jax.jit
def generate_lcm_map(key, th, ph, loop_keys):
    """
    loop_keys: shape (MAX_LOOPS, 2)
    """

    # sample parameters
    log_zeta, log_A, log_xi = sample_params(key)

    zeta0 = 10**log_zeta
    A0    = 10**log_A
    xi0   = 10**log_xi

    # Expected loop count
    mean_N = 2 * xi0 / zeta0 * I_exact_j

    # Poisson draw → dynamic
    Nloops = jax.random.poisson(key, mean_N)

    # Static mask
    mask = (jnp.arange(MAX_LOOPS) < Nloops).astype(jnp.float32)

    # Each loop
    def loop_fn(k):
        z = sample_z(k)

        rco = zeta0 * (1+z) / H(z)
        s   = chi(z)

        radius = rco / s

        th0 = jnp.arccos(2*jax.random.uniform(k)-1)
        ph0 = 2*jnp.pi*jax.random.uniform(k)

        d = ang_dist(th0, ph0, th, ph)
        inside = d < radius

        sgn = jnp.where(jax.random.uniform(k)>0.5, 1, -1)

        return inside * (A0/137.0) * sgn

    loops = jax.vmap(loop_fn)(loop_keys)

    # mask invalid loops
    loops = loops * mask[:, None]

    m = jnp.sum(loops, axis=0)

    return m, log_zeta, log_A, log_xi


# ==========================================
# Healpix coords
# ==========================================
def prepare_healpix(nside=128):
    npix = hp.nside2npix(nside)
    th, ph = hp.pix2ang(nside, np.arange(npix))
    return jnp.array(th), jnp.array(ph)


# ==========================================
# FINAL: Dataset Generator
# ==========================================
def generate_dataset(
    outdir="lcm_dataset",
    N=1000,
    nside=128,
    seed=42,
    batch=32,
):

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(f"{outdir}/maps", exist_ok=True)

    th_j, ph_j = prepare_healpix(nside)

    key = jax.random.PRNGKey(seed)

    records = []
    steps = (N + batch - 1) // batch

    print(f"Dataset size = {N}, batch = {batch}, steps = {steps}")

    idx = 0

    for _ in tqdm(range(steps)):

        key, subkey = jax.random.split(key)

        # Create batch * MAX_LOOPS static keys
        all_keys = jax.random.split(subkey, batch * MAX_LOOPS).reshape(batch, MAX_LOOPS, 2)

        # One key per map
        map_keys = jax.random.split(subkey, batch)

        # Vectorized map generation
        ms, Zs, As, Xs = jax.vmap(
            generate_lcm_map,
            in_axes=(0, None, None, 0)
        )(map_keys, th_j, ph_j, all_keys)

        # Save maps
        for i in range(batch):
            if idx >= N:
                break

            np.save(f"{outdir}/maps/map_{idx:06d}.npy", np.array(ms[i]))

            Z = float(Zs[i])
            A = float(As[i])
            X = float(Xs[i])

            A_rep = np.log10((10**A)**2 * (10**X))
            X_rep = np.log10((10**X)**2 / (10**A))

            records.append({
                "id": idx,
                "log10_zeta0": Z,
                "log10_A": A,
                "log10_xi0": X,
                "Z": Z,
                "A_rep": A_rep,
                "X": X_rep
            })

            idx += 1

    df = pd.DataFrame(records)
    df.to_csv(f"{outdir}/labels.csv", index=False)

    print("Complete!")
    print(f"Maps saved in: {outdir}/maps/")
    print(f"Labels: {outdir}/labels.csv")


# Run
generate_dataset(
    outdir="lcm_data_10k",
    N=1000,
    nside=128,
    batch=64,
    seed=123
)
