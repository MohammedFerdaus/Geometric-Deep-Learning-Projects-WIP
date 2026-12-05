import jax.numpy as jnp

def pair_geometry(pos):
    diff = pos[None, :, :] - pos[:, None, :] 
    n = pos.shape[0]
    mask = ~jnp.eye(n, dtype=bool)

    sq = jnp.sum(diff ** 2, axis=-1)
    sq_safe = jnp.where(mask, sq, 1.0)

    d = jnp.sqrt(sq_safe)
    r_hat = jnp.where(mask[..., None], diff / d[..., None], 0.0)

    return d, r_hat, mask

def cosine_cutoff(d, rc):
    
    return jnp.where(d < rc, 0.5 * (jnp.cos(jnp.pi * d / rc) + 1.0), 0.0)

def rbf(d, n_rbf, rc):
    n = jnp.arange(1, n_rbf + 1, dtype=d.dtype)
    d_col = d[..., None]
    
    return jnp.sin(n * jnp.pi * d_col / rc) / d_col