import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import jax.random as jrand

from config import CFG
import data
import painn
import train
import md
import analysis
import equivariance_test

# switches
TRAIN = False # False: reload params.pkl / meta.pkl and skip training
RESUME = True # pick up from checkpoint.pkl if it matches the current config
DO_MD = True
DO_DT_SWEEP = True # slow (several compiles); enable once the main run looks good
DO_BONDS = True
FORCE_LONG_RUN = False # True: run the long MD even if the safety checks fail

T_INIT = 300.0 # K
DT = 0.5 # fs
N_STEPS_SHORT = 2000 # 1 ps
N_STEPS_LONG = 20000 # 10 ps
DT_LIST = [0.1, 0.25, 0.5, 1.0]

# safety thresholds
CHECK_A_REL_TOL = 0.02 # allowed energy deviation as a fraction of the energy exchanged
MAX_PAIR_DIST = 6.0 # Ang, an ethanol molecule never gets this wide
MIN_PAIR_DIST = 0.7 # Ang, closer than this and atoms are collapsing
PE_MARGIN = 10.0 # kcal/mol allowed outside the training PE range

PARAMS_PATH = "params.pkl"
META_PATH = "meta.pkl"
CKPT_PATH = "checkpoint.pkl"
TRAJ_PATH = "traj.npz"
FIG_DIR = "figs"

# helpers
def net_force(force_fn, pos):
    return float(jnp.abs(force_fn(pos)[1].sum(axis=0)).max())

def rescale_to_temperature(vel, masses, T):
    ke = md.kinetic_energy(vel, masses)
    T_now = md.temperature(ke, masses.shape[0])
    return vel * jnp.sqrt(T / T_now)

def check_trajectory(traj, e_train, label):
    pos = traj["pos"]                                              # (T, N, 3)
    n = pos.shape[1]
    pd = jnp.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1)   # (T, N, N)
    max_pd = pd.max(axis=(1, 2))
    min_pd = (pd + 10.0 * jnp.eye(n)).min(axis=(1, 2))
    pe = traj["pe"]

    bad = (max_pd > MAX_PAIR_DIST) | (min_pd < MIN_PAIR_DIST) | ~jnp.isfinite(max_pd) | ~jnp.isfinite(pe)
    pe_lo, pe_hi = float(e_train.min()) - PE_MARGIN, float(e_train.max()) + PE_MARGIN
    pe_out = (pe < pe_lo) | (pe > pe_hi)

    print(f"{label}: max pair distance {float(jnp.nanmax(max_pd)):.2f} Ang (limit {MAX_PAIR_DIST}), "
          f"min pair distance {float(jnp.nanmin(min_pd)):.2f} Ang (limit {MIN_PAIR_DIST})")
    print(f"{label}: train PE range [{float(e_train.min()):.1f}, {float(e_train.max()):.1f}] | "
          f"MD PE range [{float(jnp.nanmin(pe)):.1f}, {float(jnp.nanmax(pe)):.1f}] kcal/mol")

    ok = True
    if bool(bad.any()):
        i = int(jnp.argmax(bad))
        print(f"{label}: BLOW-UP at step {i} (t = {float(traj['t'][i]):.1f} fs)")
        ok = False
    if bool(pe_out.any()):
        i = int(jnp.argmax(pe_out))
        frac = float(pe_out.mean()) * 100
        print(f"{label}: PE left the training range at step {i}; {frac:.1f}% of frames outside "
              f"(the model is extrapolating there)")
        ok = False
    if ok:
        print(f"{label}: stable")
    return ok

def save_fig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150)

def save_traj(traj, path):
    np.savez(path, **{k: np.asarray(v) for k, v in traj.items()})

def header(text):
    print(f"\n{text}")

# main
def main():
    # data
    header("Data")
    ds, total = data.load_md17()
    splits, z = data.make_splits(ds, total, CFG)
    test_pos = splits["test"]["pos"].copy() # raw positions (Angstrom)
    splits, E_mean, F_std = data.normalize(splits)
    z_j = jnp.asarray(z)
    e_train = splits["train"]["energy"] * F_std # training PE range, relative to dataset mean
    print("z:", z, "| train pos:", splits["train"]["pos"].shape, "| F_std:", f"{F_std:.3f}")

    # params and untrained equivariance check
    header("Equivariance (Untrained)")
    params = painn.init_params(jrand.PRNGKey(CFG["seed"]), CFG, n_species=int(z.max()) + 1)
    x_check = jnp.asarray(test_pos[0])
    equivariance_test.run_all_tests(params, x_check, z_j, jrand.PRNGKey(7), tol=1e-4)

    # train or load
    if TRAIN:
        header("Training")
        params, history = train.train(params, splits, z, CFG, F_std,
                                      ckpt_path=CKPT_PATH, ckpt_every=5, resume=RESUME)
        train.save_params(params, PARAMS_PATH)
        with open(META_PATH, "wb") as f:
            pickle.dump({"F_std": float(F_std), "E_mean": float(E_mean), "history": history}, f)
    else:
        header("Loading")
        params = train.load_params(PARAMS_PATH)
        with open(META_PATH, "rb") as f:
            meta = pickle.load(f)
        F_std, history = meta["F_std"], meta["history"]

    # quality checks
    header("Test Set Quality")
    evaluate = train.make_eval(z, CFG, F_std)
    test_E_mae, test_F_mae = evaluate(params, splits["test"])
    print(f"Test energy MAE: {test_E_mae:.3f} kcal/mol | test force MAE: {test_F_mae:.3f} kcal/mol/Ang")

    header("Equivariance (Trained)")
    equivariance_test.run_all_tests(params, x_check, z_j, jrand.PRNGKey(8), tol=1e-4)

    fig, _ = analysis.plot_training(history); save_fig(fig, "training.png")
    fig, _ = analysis.plot_parity(params, splits["test"], z_j, CFG, F_std); save_fig(fig, "parity.png")

    if not DO_MD:
        plt.show()
        return

    # MD setup
    header("MD Setup")
    masses = md.masses_from_z(z)
    force_fn = md.make_force_fn(params, z_j, CFG, F_std) # E_mean stays 0.0: PE is relative to dataset mean
    pos0 = jnp.asarray(test_pos[0])
    print(f"Net force at start: {net_force(force_fn, pos0):.2e} kcal/mol/Ang")

    # check A: zero velocity, total energy must be flat
    header("Check A: Zero Velocity, 100 Steps")
    traj0 = md.run_nve(force_fn, pos0, jnp.zeros((CFG["n_atoms"], 3), dtype=pos0.dtype), masses, DT, 100)
    dev = float(jnp.max(jnp.abs(traj0["total"] - traj0["total"][0])))
    ke_gain = float(traj0["ke"][-1] - traj0["ke"][0])
    rel_dev = dev / max(abs(ke_gain), 1.0)
    check_a_ok = bool(np.isfinite(dev)) and rel_dev < CHECK_A_REL_TOL
    print(f"Max |E_total - E_total(0)|: {dev:.2e} kcal/mol ({rel_dev * 100:.2f}% of the energy exchanged, "
          f"{'pass' if check_a_ok else 'FAIL'}, tol {CHECK_A_REL_TOL * 100:.0f}%)")
    print(f"PE: {float(traj0['pe'][0]):.3f} -> {float(traj0['pe'][-1]):.3f} | "
          f"KE: {float(traj0['ke'][0]):.3f} -> {float(traj0['ke'][-1]):.3f}")
    check_trajectory(traj0, e_train, "Check A")

    # thermal start
    vel0 = md.init_velocities(jrand.PRNGKey(3), masses, T_INIT)
    vel0 = rescale_to_temperature(vel0, masses, T_INIT)

    # check B: short thermal run
    header(f"Check B: {T_INIT:.0f} K, {N_STEPS_SHORT} Steps")
    traj_s = md.run_nve(force_fn, pos0, vel0, masses, DT, N_STEPS_SHORT)
    print("Drift:", {k: f"{v:.3e}" for k, v in md.drift_stats(traj_s).items()})
    check_b_ok = check_trajectory(traj_s, e_train, "Check B")
    fig, _ = analysis.plot_energy_conservation(traj_s); save_fig(fig, "energy_short.png")
    save_traj(traj_s, "traj_short.npz")

    # safety gate
    run_long = (check_a_ok and check_b_ok) or FORCE_LONG_RUN
    if not run_long:
        header("Safety")
        print("Skipping the long run because the checks above failed. "
              "Fix the model first, or set FORCE_LONG_RUN = True to run it anyway.")
        plt.show()
        return

    # long run
    header(f"Long Run: {N_STEPS_LONG} Steps ({N_STEPS_LONG * DT / 1000:.0f} ps)")
    traj = md.run_nve(force_fn, pos0, vel0, masses, DT, N_STEPS_LONG)
    save_traj(traj, TRAJ_PATH)
    print("Drift:", {k: f"{v:.3e}" for k, v in md.drift_stats(traj).items()})
    check_trajectory(traj, e_train, "Long Run")
    fig, _ = analysis.plot_energy_conservation(traj); save_fig(fig, "energy_long.png")

    # optional extras
    if DO_BONDS:
        fig, _ = analysis.compare_bond_distribution(traj, test_pos); save_fig(fig, "bonds.png")

    if DO_DT_SWEEP:
        header("Timestep Sweep")
        slope, results = analysis.dt_sweep(force_fn, pos0, vel0, masses, DT_LIST)
        print("dts:", DT_LIST, "| std(dE):", [f"{r:.2e}" for r in results], f"| slope {slope:.2f}")
        fig, _ = analysis.plot_dt_sweep(DT_LIST, results, slope); save_fig(fig, "dt_sweep.png")

    plt.show()

if __name__ == "__main__":
    main()