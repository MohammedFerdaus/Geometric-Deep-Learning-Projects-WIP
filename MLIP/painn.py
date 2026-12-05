import jax
import jax.numpy as jnp
import jax.random as jrand
import radial

def init_linear(key, n_in, n_out, bias=True):
    W = jrand.normal(key, (n_in, n_out)) * jnp.sqrt(1.0 / n_in)
    if bias:
        return (W, jnp.zeros(n_out))
    
    return W

def init_mlp(key, sizes):
    keys = jrand.split(key, len(sizes) - 1)
    
    return [init_linear(k, a, b) for k, (a, b) in zip(keys, zip(sizes[:-1], sizes[1:]))]

def apply_mlp(layers, x):
    for W, b in layers[:-1]:
        x = jax.nn.silu(x @ W + b)
    W_last, b_last = layers[-1]
    
    return x @ W_last + b_last

def init_params(key, cfg, n_species):
    F = cfg["hidden"]
    n_rbf = cfg["n_rbf"]
    n_layers = cfg["n_layers"]

    keys = jrand.split(key, 2 + n_layers)
    k_emb, k_ro = keys[0], keys[1]

    embed = jrand.normal(k_emb, (n_species, F))

    layers = []
    for lk in keys[2:]:
        k1, k2, k3, k4, k5 = jrand.split(lk, 5)
        layers.append({
            "msg_phi": init_mlp(k1, [F, F, 3 * F]),
            "msg_W": init_linear(k2, n_rbf, 3 * F, bias=True),
            "upd_U": init_linear(k3, F, F, bias=False),
            "upd_V": init_linear(k4, F, F, bias=False),
            "upd_mlp": init_mlp(k5, [2 * F, F, 3 * F]),
        })

    readout = init_mlp(k_ro, [F, max(F // 2, 1), 1])

    return {
        "embed": embed,
        "layers": layers,
        "readout": readout,
    }

def message_block(layer, s, v, d, r_hat, mask, rbf_feat, fcut, F):
    phi = apply_mlp(layer["msg_phi"], s)
    W, bW = layer["msg_W"]
    wf = (rbf_feat @ W + bW) * fcut[..., None]

    x = phi[None, :, :] * wf
    a, b, c = jnp.split(x, 3, axis=-1)
    ds = jnp.sum(jnp.where(mask[..., None], a, 0.0), axis=1)

    dv_from_v = jnp.sum(jnp.where(mask[..., None, None], b[..., None] * v[None, :, :, :], 0.0), axis=1)
    dv_from_r = jnp.sum(jnp.where(mask[..., None, None], c[..., None] * r_hat[:, :, None, :], 0.0), axis=1)

    return s + ds, v + dv_from_v + dv_from_r

def update_block(layer, s, v):
    Uv = jnp.einsum("fg,ngx->nfx", layer["upd_U"], v)
    Vv = jnp.einsum("fg,ngx->nfx", layer["upd_V"], v)

    vnorm = jnp.sqrt(jnp.sum(Vv ** 2, axis=-1) + 1e-8)
    h = jnp.concatenate([s, vnorm], axis=-1)

    a_vv, a_sv, a_ss = jnp.split(apply_mlp(layer["upd_mlp"], h), 3, axis=-1)

    dv = a_vv[..., None] * Uv
    ds = a_ss + a_sv * jnp.sum(Uv * Vv, axis=-1)

    return s + ds, v + dv

def energy(params, pos, z, cfg):
    F = cfg["hidden"]
    N = pos.shape[0]

    d, r_hat, mask = radial.pair_geometry(pos)
    fcut = radial.cosine_cutoff(d, cfg["cutoff"]) * mask
    rbf_feat = radial.rbf(d, cfg["n_rbf"], cfg["cutoff"])

    s = params["embed"][z]
    v = jnp.zeros((N, F, 3), dtype=s.dtype)

    for layer in params["layers"]:
        s, v = message_block(layer, s, v, d, r_hat, mask, rbf_feat, fcut, F)
        s, v = update_block(layer, s, v)

    e_atom = apply_mlp(params["readout"], s)[:, 0]
    
    return jnp.sum(e_atom)

def energy_and_forces(params, pos, z, cfg):
    E, dEdx = jax.value_and_grad(energy, argnums=1)(params, pos, z, cfg)
    
    return E, -dEdx