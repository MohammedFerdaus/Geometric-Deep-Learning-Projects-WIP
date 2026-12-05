import os
import pickle as pkl
import jax
import jax.numpy as jnp
import jax.random as jrand
import numpy as np
import optax

import data
import painn

CFG_SIGNATURE_KEYS = ("hidden", "n_layers", "n_rbf", "cutoff", "n_train",
                      "batch_size", "lr", "epochs", "lambda_E", "seed")

def make_batched_predictor(z, cfg):
    def single(params, x):
        return painn.energy_and_forces(params, x, z, cfg)
    return jax.vmap(single, in_axes=(None, 0))

def make_loss(z, cfg):
    batched = make_batched_predictor(z, cfg)
    lambda_e = cfg["lambda_E"]

    def loss_fn(params, pos, E_true, F_true):
        E_pred, F_pred = batched(params, pos)
        lE = jnp.mean((E_pred - E_true) ** 2)
        lF = jnp.mean((F_pred - F_true) ** 2)
        
        return lambda_e * lE + lF, (lE, lF)
    return loss_fn


def make_optimizer(cfg, steps_per_epoch):
    total_steps = max(1, cfg["epochs"] * steps_per_epoch)
    sched = optax.cosine_decay_schedule(init_value=cfg["lr"], decay_steps=total_steps)
    
    return optax.chain(optax.clip_by_global_norm(10.0), optax.adam(sched))

def make_step(opt, loss_fn):
    @jax.jit
    def step(params, opt_state, pos, E, F):
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, pos, E, F)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        
        return params, opt_state, loss, aux
    return step

def make_eval(z, cfg, F_std):
    batched = make_batched_predictor(z, cfg)

    @jax.jit
    def pred_chunk(params, pos_chunk):
        return batched(params, pos_chunk)

    def evaluate(params, split, chunk=100):
        pos, E, F = split["pos"], split["energy"], split["force"]
        n = pos.shape[0]
        n_atoms = F.shape[1]

        total_abs_E = 0.0
        total_abs_F = 0.0

        for i in range(0, n, chunk):
            E_p, F_p = pred_chunk(params, pos[i : i + chunk])
            total_abs_E += float(jnp.sum(jnp.abs(E_p - E[i : i + chunk])))
            total_abs_F += float(jnp.sum(jnp.abs(F_p - F[i : i + chunk])))

        E_mae = total_abs_E / n
        F_mae = total_abs_F / (n * n_atoms * 3)
        
        return E_mae * F_std, F_mae * F_std
    return evaluate

def _to_np(tree):
    return jax.tree_util.tree_map(np.asarray, tree)

def _to_jnp(tree):
    return jax.tree_util.tree_map(jnp.asarray, tree)

def save_checkpoint(path, cfg, params, opt_state, epoch, history, best_val_F, best_params, key):
    state = {
        "cfg_sig": {k: cfg[k] for k in CFG_SIGNATURE_KEYS},
        "epoch": int(epoch),                     
        "history": history,
        "best_val_F": float(best_val_F),
        "key": np.asarray(key),
        "params": _to_np(params),
        "opt_state": _to_np(opt_state),
        "best_params": _to_np(best_params)
    }

    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pkl.dump(state, f)
    os.replace(tmp, path)

def load_checkpoint(path, cfg):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        state = pkl.load(f)
    if state["cfg_sig"] != {k: cfg[k] for k in CFG_SIGNATURE_KEYS}:
        print("Checkpoint was made with a different config, so starting fresh.")
        
        return None
    return state

def train(params, splits, z, cfg, F_std, ckpt_path="checkpoint.pkl", ckpt_every=5, resume=True):
    loss_fn = make_loss(z, cfg)
    
    steps_per_epoch = cfg["n_train"] // cfg["batch_size"]
    opt = make_optimizer(cfg, steps_per_epoch)
    opt_state = opt.init(params)
    
    step = make_step(opt, loss_fn)
    evaluate = make_eval(z, cfg, F_std)

    key = jrand.PRNGKey(cfg["seed"])
    history = {"train_loss": [], "val_E": [], "val_F": [], "val_epoch": []}
    best_val_F, best_params = float("inf"), params
    start_epoch = 0

    state = load_checkpoint(ckpt_path, cfg) if resume else None
    if state is not None:
        params = _to_jnp(state["params"])
        opt_state = _to_jnp(state["opt_state"])
        
        best_params = _to_jnp(state["best_params"])
        best_val_F = state["best_val_F"]
        
        history = state["history"]
        key = jnp.asarray(state["key"])
        
        start_epoch = state["epoch"] + 1
        print(f"Resuming from epoch {start_epoch}")

    epoch = start_epoch
    try:
        for epoch in range(start_epoch, cfg["epochs"]):
            key, sub = jrand.split(key)
            losses = []
            for pos, E, F in data.batches(splits["train"], cfg["batch_size"], sub):
                params, opt_state, loss, aux = step(params, opt_state, pos, E, F)
                losses.append(loss)

            epoch_loss = float(jnp.mean(jnp.stack(losses)))
            history["train_loss"].append(epoch_loss)

            if epoch % 10 == 0 or epoch == cfg["epochs"] - 1:
                vE, vF = evaluate(params, splits["val"])
                vE_val, vF_val = float(vE), float(vF)
                
                history["val_E"].append(vE_val)
                history["val_F"].append(vF_val)
                history["val_epoch"].append(epoch)

                if vF_val < best_val_F:
                    best_val_F = vF_val
                    best_params = jax.tree_util.tree_map(jnp.array, params)

                print(f"ep {epoch:3d}  loss {epoch_loss:.4f}  val E {vE_val:.3f}  val F {vF_val:.3f}")

            if (epoch + 1) % ckpt_every == 0 or epoch == cfg["epochs"] - 1:
                save_checkpoint(ckpt_path, cfg, params, opt_state, epoch, history,
                                best_val_F, best_params, key)

    except KeyboardInterrupt:
        save_checkpoint(ckpt_path, cfg, params, opt_state, epoch - 1, history,
                        best_val_F, best_params, key)
        print("\nInterrupted. Checkpoint saved, so run again to resume.")
        raise

    return best_params, history

def save_params(params, path):
    with open(path, "wb") as f:
        pkl.dump(jax.tree_util.tree_map(np.asarray, params), f)

def load_params(path):
    with open(path, "rb") as f:
        return jax.tree_util.tree_map(jnp.asarray, pkl.load(f))