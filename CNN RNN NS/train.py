import os
import pickle
import time
import numpy as np
import jax
import optax
import jax.numpy as jnp
import jax.random as jrand
from jax import lax
from data import sample_batch

sample_batch_jit = jax.jit(sample_batch, static_argnums=(2, 3))   

def count_params(params):
    leaves = jax.tree_util.tree_leaves(params)

    return sum(l.size for l in leaves)

def scan_rollout(params, model, x_in, use_true):
    L, B, _, nx = x_in.shape
    state0 = model["init_state"](params, B, nx)

    def body(carry, xs):
        state, prev = carry
        x_true, flag = xs

        x = jnp.where(flag, x_true, prev)
        new_state, pred = model["step"](params, state, x)

        return ((new_state, pred), pred)

    _, preds = lax.scan(body, (state0, x_in[0]), (x_in, use_true))

    return preds

def window_loss(params, model, window, n_warm):
    x_in = jnp.swapaxes(window[:, :-1], 0, 1)
    targets = jnp.swapaxes(window[:, 1:], 0, 1)

    L = x_in.shape[0]
    use_true = jnp.arange(L) < n_warm

    preds = scan_rollout(params, model, x_in, use_true)

    return jnp.mean((preds - targets) ** 2)

def make_train_step(model, optimizer, n_warm):
    def loss_fn(params, window):
        return window_loss(params, model, window, n_warm)

    @jax.jit
    def train_step(params, opt_state, window):
        loss, grads = jax.value_and_grad(loss_fn)(params, window)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        return params, opt_state, loss

    return train_step

def make_val_fn(model, n_warm):
    @jax.jit
    def val_fn(params, window):
        return window_loss(params, model, window, n_warm)

    return val_fn

def save_checkpoint(path, params, opt_state, history, epoch, key, target_hit):
    payload = {
        "params": jax.tree_util.tree_map(np.asarray, params),
        "opt_state": jax.tree_util.tree_map(np.asarray, opt_state),
        "history": history,
        "epoch": epoch,
        "key": np.asarray(key),
        "target_hit": target_hit,
    }
    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(payload, f)
    os.replace(tmp_path, path)      

def load_checkpoint(path):
    with open(path, "rb") as f:
        payload = pickle.load(f)

    payload["params"] = jax.tree_util.tree_map(jnp.asarray, payload["params"])
    payload["opt_state"] = jax.tree_util.tree_map(jnp.asarray, payload["opt_state"])
    payload["key"] = jnp.asarray(payload["key"])

    return payload

def train(model, trajs_train, trajs_val, phases, seq_len, batch_size, lr, seed,
          steps_per_epoch=100, print_every_epochs=5, ckpt_every_epochs=5,
          target_loss=None, ckpt_path="checkpoint.pkl", resume=True):
    key = jrand.PRNGKey(seed)
    key, k_init = jrand.split(key)

    params = model["init_params"](k_init)

    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
    opt_state = optimizer.init(params)

    history = {"train": [], "val": [], "step": []}
    epoch_count = 0
    target_hit = False

    if resume and os.path.exists(ckpt_path):
        ck = load_checkpoint(ckpt_path)
        params, opt_state, history = ck["params"], ck["opt_state"], ck["history"]
        epoch_count = ck["epoch"]
        key = ck["key"]
        target_hit = ck["target_hit"]
        print(f"resumed from epoch {epoch_count}")

    t0 = time.time()
    done = 0                                    
    for n_epochs, n_warm in phases:
        train_step = make_train_step(model, optimizer, n_warm)
        val_fn = make_val_fn(model, n_warm)

        for _ in range(n_epochs):
            done += 1
            if done <= epoch_count:             
                continue

            losses = []
            for _ in range(steps_per_epoch):
                key, k_b = jrand.split(key)
                window = sample_batch_jit(trajs_train, k_b, batch_size, seq_len)
                params, opt_state, loss = train_step(params, opt_state, window)
                losses.append(loss)             

            epoch_count = done
            key, k_v = jrand.split(key)
            vwindow = sample_batch_jit(trajs_val, k_v, batch_size, seq_len)
            vloss = float(val_fn(params, vwindow))
            tloss = float(jnp.mean(jnp.stack(losses)))

            history["train"].append(tloss)
            history["val"].append(vloss)
            history["step"].append(epoch_count * steps_per_epoch)

            if epoch_count % print_every_epochs == 0:
                print(f"epoch {epoch_count:4d} | warm {n_warm:2d} | train {tloss:.3e} | "
                      f"val {vloss:.3e} | {time.time() - t0:.0f}s")

            if target_loss is not None and (not target_hit) and vloss < target_loss:
                target_hit = True
                print(f"*** target {target_loss:.3e} reached at epoch {epoch_count} "
                      f"(val {vloss:.3e}); training continues ***")
                save_checkpoint(ckpt_path.replace(".pkl", "_target.pkl"),
                                params, opt_state, history, epoch_count, key, target_hit)

            if epoch_count % ckpt_every_epochs == 0:
                save_checkpoint(ckpt_path, params, opt_state, history, epoch_count, key, target_hit)

    save_checkpoint(ckpt_path, params, opt_state, history, epoch_count, key, target_hit)

    return params, history