import numpy as np
import jax.random as jrand

def load_md17(name="ethanol", root="data/MD17"):
    from torch_geometric.datasets import MD17
    ds = MD17(root=root, name=name)
    total = len(ds)
    return ds, total

def make_splits(ds, total, cfg):
    rng = np.random.default_rng(cfg["seed"])

    n_train, n_val, n_test = cfg["n_train"], cfg["n_val"], cfg["n_test"]
    n_needed = n_train + n_val + n_test

    idx = rng.choice(total, size=n_needed, replace=False)

    split_indices = {
        "train": idx[:n_train],
        "val": idx[n_train : n_train + n_val],
        "test": idx[n_train + n_val :],
    }

    z = ds[0].z.numpy()

    splits = {}
    for name, indices in split_indices.items():
        pos, energy, force = [], [], []
        for i in indices:
            item = ds[int(i)]
            e = item.energy if getattr(item, "energy", None) is not None else item.y
            pos.append(item.pos.numpy())
            energy.append(e.squeeze().item())
            force.append(item.force.numpy())

        splits[name] = {
            "pos": np.stack(pos),
            "energy": np.array(energy, dtype=np.float64),
            "force": np.stack(force),
        }

    return splits, z

def normalize(splits):
    E_mean = float(np.mean(splits["train"]["energy"]))
    F_std = float(np.std(splits["train"]["force"]))

    for split_data in splits.values():
        split_data["energy"] = (split_data["energy"] - E_mean) / F_std
        split_data["force"] = split_data["force"] / F_std

        for k in ("pos", "energy", "force"):
            split_data[k] = split_data[k].astype(np.float32)

    return splits, E_mean, F_std

def batches(split, batch_size, key):
    pos = split["pos"]
    E = split["energy"]
    F = split["force"]
    n = pos.shape[0]

    perm = np.asarray(jrand.permutation(key, n)) 
    for start in range(0, n - batch_size + 1, batch_size):
        ids = perm[start : start + batch_size]
        yield pos[ids], E[ids], F[ids]