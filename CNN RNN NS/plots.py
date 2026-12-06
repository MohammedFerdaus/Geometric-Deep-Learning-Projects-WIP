import numpy as np
import matplotlib.pyplot as plt
from solver import (L, DT_SAVE)

def plot_loss_curves(histories, path, identity_loss=None, phase_step=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, h in histories.items():
        ax.semilogy(h["step"], h["val"], label=name)

    if identity_loss is not None:
        ax.axhline(identity_loss, color="gray", ls=":", label="identity (one-step)")
    if phase_step is not None:
        ax.axvline(phase_step, color="gray", ls="--", alpha=0.6, label="phase 2 starts")

    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss (MSE, normalized)")
    ax.set_title("Validation loss")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_error_vs_time(results, path, n_warm=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, r in results.items():
        err = np.asarray(r["err"])
        t = (np.arange(len(err)) + 1) * DT_SAVE
        ax.semilogy(t, err, label=name)

    if n_warm is not None:
        ax.axvline((n_warm + 1) * DT_SAVE, color="gray", ls=":", label="free-running starts")

    ax.set_xlabel("time")
    ax.set_ylabel("relative L2 error")
    ax.set_title("Rollout error vs time")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_spacetime(true, preds_by_model, path, sample=0):
    panels = {"true": np.asarray(true[sample, 1:, 0])}
    for name, p in preds_by_model.items():
        panels[name] = np.asarray(p[sample, :, 0])

    lo, hi = panels["true"].min(), panels["true"].max()

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4), sharey=True, squeeze=False)
    axes = axes[0]

    for ax, (name, arr) in zip(axes, panels.items()):
        n_t = arr.shape[0]
        im = ax.imshow(
            arr, origin="lower", aspect="auto", vmin=lo, vmax=hi,
            extent=[0, L, DT_SAVE, n_t * DT_SAVE],
        )
        ax.set_title(name)
        ax.set_xlabel("x")
    axes[0].set_ylabel("time")

    fig.colorbar(im, ax=list(axes), label="density")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_snapshots(true, preds_by_model, path, times=(10, 100, 250), sample=0):
    nx = true.shape[-1]
    x = np.linspace(0, L, nx, endpoint=False)

    fig, axes = plt.subplots(1, len(times), figsize=(5 * len(times), 4), sharey=True, squeeze=False)
    axes = axes[0]

    for ax, ti in zip(axes, times):
        ax.plot(x, np.asarray(true[sample, ti, 0]), "k-", label="true")
        for name, p in preds_by_model.items():
            ax.plot(x, np.asarray(p[sample, ti - 1, 0]), "--", label=name)
        ax.set_title(f"t = {ti * DT_SAVE:.2f}")
        ax.set_xlabel("x")
    axes[0].set_ylabel("density")
    axes[0].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_drift(results, true_drift, path):
    floor = 1e-16

    def curve(d):
        d = np.maximum(np.asarray(d), floor)
        return np.arange(len(d)) * DT_SAVE, d

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["mass", "momentum"]):
        t, d = curve(true_drift[key])
        ax.semilogy(t, d, "k-", label="solver")
        for name, r in results.items():
            t, d = curve(r["drift"][key])
            ax.semilogy(t, d, label=name)
        ax.set_title(key)
        ax.set_xlabel("time")
        ax.set_ylabel("mean |drift|")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)