import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from numpy.lib.format import open_memmap


def prepare_training_data_stream(
    data_dir="lcm_data_10k",
    out_dir="training_data",
    val_ratio=0.2,
):
    print("Reading labels...")
    df = pd.read_csv(f"{data_dir}/labels.csv")
    df = df.sort_values(by="id").reset_index(drop=True)

    N = len(df)
    print(f"Total samples: {N}")

    # -----------------------------------------
    # Shuffle & split
    # -----------------------------------------
    rng = np.random.default_rng(seed=42)
    indices = np.arange(N)
    rng.shuffle(indices)

    split = int(N * (1 - val_ratio))
    train_idx = indices[:split]
    val_idx   = indices[split:]

    # -----------------------------------------
    # Prepare output directory
    # -----------------------------------------
    os.makedirs(out_dir, exist_ok=True)

    # Inspect map shape
    first_map = np.load(f"{data_dir}/maps/map_{df.loc[0,'id']:06d}.npy")
    map_shape = first_map.shape  # e.g. (196608,)
    print("Single map shape:", map_shape)

    # -----------------------------------------
    # Create .npy files via open_memmap
    # -----------------------------------------
    def create_memmap(name, idx_list):
        n = len(idx_list)

        mmap_maps = open_memmap(
            f"{out_dir}/{name}_maps.npy",
            dtype=np.float32, mode="w+",
            shape=(n, *map_shape)
        )
        mmap_Z = open_memmap(
            f"{out_dir}/{name}_Z.npy",
            dtype=np.float32, mode="w+",
            shape=(n,)
        )
        mmap_A = open_memmap(
            f"{out_dir}/{name}_A.npy",
            dtype=np.float32, mode="w+",
            shape=(n,)
        )
        mmap_X = open_memmap(
            f"{out_dir}/{name}_X.npy",
            dtype=np.float32, mode="w+",
            shape=(n,)
        )
        return mmap_maps, mmap_Z, mmap_A, mmap_X

    print("Allocating memmaps...")
    train_maps, train_Z, train_A, train_X = create_memmap("train", train_idx)
    val_maps,   val_Z,   val_A,   val_X   = create_memmap("val",   val_idx)

    # -----------------------------------------
    # Worker: write a split
    # -----------------------------------------
    def write_split(maps_mmap, Z_mmap, A_mmap, X_mmap, idx_list):
        for out_i, df_i in enumerate(tqdm(idx_list)):
            map_path = f"{data_dir}/maps/map_{df.loc[df_i,'id']:06d}.npy"
            m = np.load(map_path).astype(np.float32)

            maps_mmap[out_i] = m
            Z_mmap[out_i] = df.loc[df_i, "Z"]
            A_mmap[out_i] = df.loc[df_i, "A_rep"]
            X_mmap[out_i] = df.loc[df_i, "X"]

    # -----------------------------------------
    # Write training set
    # -----------------------------------------
    print("Writing training set...")
    write_split(train_maps, train_Z, train_A, train_X, train_idx)

    train_maps.flush(); train_Z.flush(); train_A.flush(); train_X.flush()

    # -----------------------------------------
    # Write validation set
    # -----------------------------------------
    print("Writing validation set...")
    write_split(val_maps, val_Z, val_A, val_X, val_idx)

    val_maps.flush(); val_Z.flush(); val_A.flush(); val_X.flush()

    print("Done!")
    print(f"Training data saved in: {out_dir}/")


if __name__ == "__main__":
    prepare_training_data_stream(
        data_dir="lcm_data_10k",
        out_dir="training_data",
        val_ratio=0.2,
    )
