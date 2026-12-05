import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import md, train

def plot_training(history):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].semilogy(history["train_loss"])
    ax[0].set_xlabel("epoch")
    ax[0].set_title("train loss")

    ax[1].semilogy(history["val_epoch"], history["val_F"], "o-", label="force MAE (kcal/mol/Å)")
    ax[1].semilogy(history["val_epoch"], history["val_E"], "s-", label="energy MAE (kcal/mol)")
    ax[1].set_xlabel("epoch")
    ax[1].legend()

    fig.tight_layout()

    return fig, ax

def plot_parity(params, split, z, cfg, F_std, batch_size=100):
    batched = jax.jit(train.make_batched_predictor(z, cfg))

    pos = np.asarray(split["pos"])
    E_true = np.asarray(split["energy"]).reshape(-1) * F_std
    F_true = np.asarray(split["force"]) * F_std

    E_preds, F_preds = [], []
    for start in range(0, len(pos), batch_size):
        pos_chunk = jnp.asarray(pos[start : start + batch_size])
        e_chunk, f_chunk = batched(params, pos_chunk)
        E_preds.append(np.asarray(e_chunk).reshape(-1))
        F_preds.append(np.asarray(f_chunk))

    E_pred = np.concatenate(E_preds, axis=0) * F_std
    F_pred = np.concatenate(F_preds, axis=0) * F_std

    f_true_flat = F_true.ravel()
    f_pred_flat = F_pred.ravel()

    f_mae = np.mean(np.abs(f_pred_flat - f_true_flat))
    e_mae = np.mean(np.abs(E_pred - E_true))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))

    ax[0].scatter(f_true_flat, f_pred_flat, s=1, alpha=0.3)
    f_min = min(f_true_flat.min(), f_pred_flat.min())
    f_max = max(f_true_flat.max(), f_pred_flat.max())
    ax[0].plot([f_min, f_max], [f_min, f_max], "k--", linewidth=1)
    ax[0].set_aspect("equal", adjustable="box") 
    ax[0].set_xlabel("True Force (kcal/mol/Å)")
    ax[0].set_ylabel("Predicted Force (kcal/mol/Å)")
    ax[0].set_title(f"Force Parity (MAE: {f_mae:.4f} kcal/mol/Å)")

    ax[1].scatter(E_true, E_pred, s=8, alpha=0.5)
    e_min = min(E_true.min(), E_pred.min())
    e_max = max(E_true.max(), E_pred.max())
    ax[1].plot([e_min, e_max], [e_min, e_max], "k--", linewidth=1)
    ax[1].set_xlabel("True ΔE (kcal/mol)")
    ax[1].set_ylabel("Predicted ΔE (kcal/mol)")
    ax[1].set_title(f"Energy Parity (MAE: {e_mae:.4f} kcal/mol)")

    fig.tight_layout()

    return fig, ax

def plot_energy_conservation(traj):
    t = np.asarray(traj["t"]) / 1000.0
    ke = np.asarray(traj["ke"])
    pe = np.asarray(traj["pe"])
    tot = np.asarray(traj["total"])
    temp = np.asarray(traj["temp"])

    fig, ax = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    ax[0].plot(t, ke, label="KE")
    ax[0].plot(t, pe, label="PE")
    ax[0].set_ylabel("Energy (kcal/mol)")
    ax[0].legend()

    ax[1].plot(t, tot - tot[0])
    ax[1].set_ylabel("ΔE_total (kcal/mol)")

    ax[2].plot(t, temp)
    ax[2].set_ylabel("T (K)")
    ax[2].set_xlabel("t (ps)")

    fig.tight_layout()

    return fig, ax

def dt_sweep(force_fn, pos0, vel0, masses, dts, T_total_fs=1000.0):
    dts = np.asarray(dts, dtype=np.float64)
    results = []
    for dt in dts:
        n_steps = max(1, int(T_total_fs / dt))
        traj = md.run_nve(force_fn, pos0, vel0, masses, float(dt), n_steps)
        tot = np.asarray(traj["total"], dtype=np.float64)
        results.append(np.std(tot - tot[0]))

    results = np.asarray(results, dtype=np.float64)
    slope = np.polyfit(np.log(dts), np.log(results), 1)[0]

    return slope, results

def plot_dt_sweep(dts, results, slope):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(dts, results, "o-")
    ax.set_xlabel("dt (fs)")
    ax.set_ylabel("std(ΔE_total) (kcal/mol)")
    ax.set_title(f"Timestep Sweep (log-log slope = {slope:.2f})")
    fig.tight_layout()

    return fig, ax

def compare_bond_distribution(traj, ref_pos, bins=40):
    ref_pos = np.asarray(ref_pos)
    traj_pos = np.asarray(traj["pos"])

    d0 = np.linalg.norm(ref_pos[0, 2] - ref_pos[0, 3:], axis=-1)
    j = 3 + int(np.argmin(d0))

    r_md = np.linalg.norm(traj_pos[:, 2] - traj_pos[:, j], axis=-1)
    r_ref = np.linalg.norm(ref_pos[:, 2] - ref_pos[:, j], axis=-1)

    shared_bins = np.histogram_bin_edges(np.concatenate([r_md, r_ref]), bins=bins)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(r_md, bins=shared_bins, density=True, alpha=0.5, label="MD")
    ax.hist(r_ref, bins=shared_bins, density=True, alpha=0.5, label="Reference")
    ax.set_xlabel("Bond distance (Å)")
    ax.set_ylabel("Density")
    ax.legend()

    fig.tight_layout()

    return fig, ax