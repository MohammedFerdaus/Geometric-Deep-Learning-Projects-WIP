import jax
import jax.numpy as jnp
from train import scan_rollout
from data import denormalize
from solver import DX

def free_rollout(params, model, traj, n_warm):
    T = traj.shape[1]
    x_in = jnp.swapaxes(traj[:, :-1], 0, 1)
    use_true = jnp.arange(T - 1) < n_warm
    preds = scan_rollout(params, model, x_in, use_true)

    return jnp.swapaxes(preds, 0, 1)

def relative_error_vs_time(pred, true):
    num = jnp.sqrt(((pred - true) ** 2).sum(axis=(2, 3)))
    den = jnp.sqrt((true ** 2).sum(axis=(2, 3)))

    return jnp.mean(num / den, axis=0)

def conservation_drift(traj):
    mass = jnp.sum(traj[:, :, 0, :], axis=-1) * DX
    mom = jnp.sum(traj[:, :, 1, :], axis=-1) * DX

    d_mass = jnp.mean(jnp.abs(mass - mass[:, :1]), axis=0)
    d_mom = jnp.mean(jnp.abs(mom - mom[:, :1]), axis=0)

    return {"mass": d_mass, "momentum": d_mom}

def evaluate_model(params, model, trajs_test, stats, n_warm):
    preds_n = free_rollout(params, model, trajs_test, n_warm)
    preds = denormalize(preds_n, stats)

    true_full = denormalize(trajs_test, stats)
    true = true_full[:, 1:]

    full_pred = jnp.concatenate([true_full[:, :1], preds], axis=1)

    return {
        "pred": preds,
        "err": relative_error_vs_time(preds, true),
        "drift": conservation_drift(full_pred),
        "min_rho": float(preds[:, :, 0].min())
        }