import jax
import numpy as np
import jax.numpy as jnp
import jax.random as jrand
from jax import lax
from solver import (simulate, NX, L, T_SAVE)

def random_initial_condition(key):
    x = jnp.linspace(0, L, NX, endpoint=False)
    k_ra, k_rp, k_ua, k_up = jrand.split(key, 4)
    ks = jnp.arange(1, 4)

    amp_rho = jrand.uniform(k_ra, (3,), minval=-0.3, maxval=0.3)
    ph_rho = jrand.uniform(k_rp, (3,), minval=0.0, maxval=2.0 * jnp.pi)

    amp_u = jrand.uniform(k_ua, (3,), minval=-0.5, maxval=0.5)
    ph_u = jrand.uniform(k_up, (3,), minval=0.0, maxval=2.0 * jnp.pi)

    phase_arg = 2.0 * jnp.pi * ks[:, None] * x[None, :] / L

    rho = 1.0 + jnp.sum(amp_rho[:, None] * jnp.sin(phase_arg + ph_rho[:, None]), axis=0)
    u = jnp.sum(amp_u[:, None] * jnp.sin(phase_arg + ph_u[:, None]), axis=0)

    rho = jnp.clip(rho, 0.2, None)
    m = rho * u

    return jnp.stack([rho, m])

def generate_dataset(n_traj, seed=0, chunk=50):
    keys = jrand.split(jrand.PRNGKey(seed), n_traj)
    U0s = jax.vmap(random_initial_condition)(keys)

    pieces = []
    for start in range(0, n_traj, chunk):
        batch = jax.vmap(simulate)(U0s[start:start + chunk])
        pieces.append(np.asarray(batch))

    return np.concatenate(pieces, axis=0)

def compute_normalization(trajs):
    mean = trajs.mean(axis=(0, 1, 3), keepdims=True)
    std = trajs.std(axis=(0, 1, 3), keepdims=True)

    return {"mean": mean, "std": std}

def normalize(trajs, stats):
    return (trajs - stats["mean"]) / stats["std"]

def denormalize(trajs, stats):
    return trajs * stats["std"] + stats["mean"]

def split_dataset(trajs, frac_train=0.8, frac_val=0.1):
    n = trajs.shape[0]
    n_tr = int(frac_train * n)
    n_va = int(frac_val * n)

    train = trajs[:n_tr]
    val = trajs[n_tr:n_tr + n_va]
    test = trajs[n_tr + n_va:]

    return train, val, test

def sample_batch(trajs, key, batch_size, seq_len):
    trajs = jnp.asarray(trajs)
    N, T = trajs.shape[0], trajs.shape[1]
    k1, k2 = jrand.split(key)

    idx = jrand.randint(k1, (batch_size,), 0, N)
    starts = jrand.randint(k2, (batch_size,), 0, T - seq_len)

    def get_window(i, s):
        return lax.dynamic_slice(trajs[i], (s, 0, 0), (seq_len + 1, 2, NX))

    return jax.vmap(get_window)(idx, starts)

def save_dataset(path, trajs):
    np.savez_compressed(path, trajs=trajs)

def load_dataset(path):
    return np.load(path)["trajs"]
