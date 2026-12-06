import os
import jax
import jax.numpy as jnp
import jax.random as jrand
from data import *
import convlstm, cnn_baseline, train, rollout_eval, plots

SMOKE = True        # True = tiny test config, False = real run

def main():
    if SMOKE:
        N_TRAJ = 20
        path = "smoke.npz"
        SEQ_LEN, BATCH = 16, 8
        STEPS_PER_EPOCH = 5
        PHASES = [(3, 16), (3, 4)]              # (n_EPOCHS, n_warm)
        PRINT_EVERY, CKPT_EVERY = 1, 1
        tag = "_smoke"
    else:
        N_TRAJ = 1000
        path = "burgers_ns_traj.npz"
        SEQ_LEN, BATCH = 32, 32
        STEPS_PER_EPOCH = 100
        PHASES = [(40, 32), (40, 4)]
        PRINT_EVERY, CKPT_EVERY = 5, 5
        tag = ""

    LR = 1e-3
    N_WARM_EVAL = 8
    TARGET_FRAC = 0.1                           # target = this fraction of the identity baseline

    if os.path.exists(path):
        trajs = load_dataset(path)
    else:
        trajs = generate_dataset(N_TRAJ)
        save_dataset(path, trajs)

    train_raw, val_raw, test_raw = split_dataset(trajs, frac_train=0.8, frac_val=0.1)
    stats = compute_normalization(train_raw)

    train_n = jnp.asarray(normalize(train_raw, stats))
    val_n = jnp.asarray(normalize(val_raw, stats))
    test_n = jnp.asarray(normalize(test_raw, stats))

    # identity baseline: loss of predicting "next frame = current frame" (normalized units)
    vw = sample_batch(val_n, jrand.PRNGKey(123), 256, SEQ_LEN)
    identity_loss = float(jnp.mean((vw[:, :-1] - vw[:, 1:]) ** 2))
    target_loss = TARGET_FRAC * identity_loss
    print(f"identity baseline (one-step val MSE): {identity_loss:.3e} | target: {target_loss:.3e}")

    models = {"convlstm": convlstm.MODEL, "cnn": cnn_baseline.MODEL}

    histories, results, trained = {}, {}, {}
    for name, model in models.items():
        params, hist = train.train(
            model, train_n, val_n, PHASES,
            seq_len=SEQ_LEN, batch_size=BATCH, lr=LR, seed=0,
            steps_per_epoch=STEPS_PER_EPOCH,
            print_every_epochs=PRINT_EVERY, ckpt_every_epochs=CKPT_EVERY,
            target_loss=target_loss, ckpt_path=f"ckpt_{name}{tag}.pkl",
        )
        trained[name] = params
        histories[name] = hist
        results[name] = rollout_eval.evaluate_model(params, model, test_n, stats, N_WARM_EVAL)
        print(f"{name:10s} params: {train.count_params(params):,d} | "
              f"final err: {float(results[name]['err'][-1]):.3e} | "
              f"min rho: {results[name]['min_rho']:.3f}")

    true_phys = denormalize(test_n, stats)
    true_drift = rollout_eval.conservation_drift(true_phys)
    preds_by_model = {name: r["pred"] for name, r in results.items()}

    plots.plot_loss_curves(histories, f"loss_curves{tag}.png",
                           identity_loss=identity_loss,
                           phase_step=PHASES[0][0] * STEPS_PER_EPOCH)
    plots.plot_error_vs_time(results, f"error_vs_time{tag}.png", n_warm=N_WARM_EVAL)
    plots.plot_spacetime(true_phys, preds_by_model, f"spacetime{tag}.png")
    plots.plot_snapshots(true_phys, preds_by_model, f"snapshots{tag}.png")
    plots.plot_drift(results, true_drift, f"drift{tag}.png")

if __name__ == "__main__":
    main()
