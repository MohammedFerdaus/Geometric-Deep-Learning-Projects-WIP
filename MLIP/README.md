# Project 05 — GNN + E(3)-Equivariance (Machine-Learned Interatomic Potential for MD)

Part of the **GDL Foundations** series — a structured sequence of geometric deep learning projects built from scratch in Python with JAX. The network, loss, equivariance tests, integrator, and analysis are written from scratch. Two conveniences are borrowed: `optax` for Adam, and PyTorch Geometric only to download and read the dataset.

**Series: Phase 1 Foundations**

1. CNN — Heat Equation Surrogate
2. RNN/LSTM — Reduced-Order Dynamics Model
3. GNN — Interatomic Property Predictor
4. E(3)-Equivariant Network — Rotation-Equivariant Force Field
5. **GNN + Equivariance — Machine-Learned Interatomic Potential** ← *you are here*
6. CNN + RNN — Spatiotemporal PDE Surrogate
7. GNN + Transformer — Long-Range Interaction Model

---

## The Problem

A molecular dynamics (MD) simulation needs the force on every atom at every timestep. Quantum-mechanical forces are accurate but expensive, so a *machine-learned interatomic potential* (MLIP) learns the energy surface from a modest number of calculations and replaces the expensive step inside the simulation.

This project trains an equivariant message-passing network on **MD17 ethanol** (9 atoms, DFT energies and forces), then runs an MD trajectory using only the learned potential. The network predicts one invariant scalar, the energy $E_\theta(x)$, and the forces are its negative gradient:

$$
F_i = -\frac{\partial E_\theta}{\partial x_i}
$$

This is the construction NequIP, MACE, and Allegro use. Forces that are the gradient of a scalar are conservative by construction, and an energy built from invariant quantities gives equivariant forces:

$$
E(Rx + t) = E(x), \qquad F(Rx + t) = R\,F(x), \qquad F(\pi x) = \pi F(x)
$$

The project has four parts: a data pipeline, a PaiNN-style network with scalar and vector features, a numerical equivariance test suite, and an NVE MD run with energy-conservation, stability, and timestep-convergence checks.

---

## Repository Structure

```
mlip/
├── config.py             — hyperparameters and MD constants (kcal/mol, Å, amu, fs)
├── data.py               — MD17 loading, random splits, shared-scale normalization, batching
├── radial.py             — dense pair geometry (masked diagonal), cosine cutoff, radial basis
├── painn.py              — parameter init, message block, update block, energy, autodiff forces
├── train.py              — force-matching loss, optax Adam, evaluation, checkpoint/resume
├── equivariance_test.py  — rotation / reflection / translation / permutation tests
├── md.py                 — velocity Verlet (jax.lax.scan), kinetic energy, temperature, drift stats
├── analysis.py           — training curves, parity, energy conservation, dt sweep, bond histogram
└── run.py                — control file: stages, switches, blow-up checks, safety gate
```

---

## Method 1 — Data

Ethanol, 9 atoms (`z = [6, 6, 8, 1, 1, 1, 1, 1, 1]`), from MD17 (generated at 500 K). 2,200 frames are drawn as **random indices over the whole trajectory** (1,000 train / 200 val / 1,000 test), since consecutive frames are 0.5 fs apart and nearly identical.

Energies and forces share one scale, the training force standard deviation $\sigma_F = 26.195$ kcal/mol/Å:

$$
\hat E = \frac{E - \bar E}{\sigma_F}, \qquad \hat F = \frac{F}{\sigma_F}
$$

Rescaling the two by different factors would break $F = -\partial E/\partial x$. The mean is subtracted in float64 before casting to float32, because raw energies are of order $10^5$ kcal/mol.

---

## Method 2 — The Network

Each atom carries **scalars** $s_i \in \mathbb{R}^F$ (invariant) and **vectors** $v_i \in \mathbb{R}^{F\times 3}$ (rotate with the molecule). This is the $\ell \le 1$ core of NequIP/MACE without spherical harmonics or tensor products. Scalars start as an embedding of the atomic number, vectors at zero. The graph is dense, fully connected, and masked (`(N, N, ...)` arrays, no edge lists).

Distances are expanded as $\mathrm{rbf}_n(d) = \sin(n\pi d/r_c)/d$ for $n = 1..20$, with cutoff $f_c(d) = \tfrac12[\cos(\pi d/r_c) + 1]$ and $r_c = 5$ Å. In the MD runs the largest pair distance (4.38 Å) stays below the cutoff.

**Message block** (receiver $i$, sender $j$; $x_{ij}$ splits into three $F$-channel parts):

$$
x_{ij} = \mathrm{MLP}_\phi(s_j)\odot W\,\mathrm{rbf}(d_{ij})\,f_c(d_{ij}), \qquad (a_{ij}, b_{ij}, c_{ij}) = \mathrm{split}(x_{ij})
$$

$$
s_i \leftarrow s_i + \sum_{j\neq i} a_{ij}, \qquad v_i \leftarrow v_i + \sum_{j\neq i}\left( b_{ij}\odot v_j + c_{ij}\odot \hat r_{ij} \right)
$$

**Update block** (mixes scalar and vector channels within each atom):

$$
(a^{vv}, a^{sv}, a^{ss}) = \mathrm{MLP}\big([\,s_i,\ \lVert V v_i \rVert\,]\big), \qquad v_i \leftarrow v_i + a^{vv}\odot U v_i, \qquad s_i \leftarrow s_i + a^{ss} + a^{sv}\odot\langle U v_i, V v_i\rangle
$$

After three rounds, $E = \sum_i \mathrm{MLP}_\text{out}(s_i)$.

### Why It Is Exactly Equivariant

- Every MLP sees only invariants: scalars, distances, vector norms, and dot products.
- Vectors are only scaled by invariant scalars, mixed across channels by **bias-free** linear maps $U, V$, or added to $\hat r_{ij}$ (which rotates like a vector). A bias on a vector channel would break equivariance.
- No cross products are used, so reflections are included: this is E(3), not just SE(3).
- The energy is a sum over atoms, so it is permutation invariant, and its gradient is equivariant.

The guarantee comes from the structure, not the weights, so it holds before and after training.

### Two Autodiff Details

- **Smooth activations.** Training differentiates the loss through the force computation, which needs second derivatives, so every MLP uses SiLU (ReLU's second derivative is zero).
- **The diagonal.** The self-pair has $d=0$, where $\sqrt{\cdot}$ has an infinite gradient and forces go NaN. The squared distance is set to 1.0 on the diagonal *before* the square root and masked afterward.

---

## Training

| Setting | Value |
| --- | --- |
| Hidden channels / layers / radial basis | 64 / 3 / 20 |
| Optimizer | `optax` Adam, cosine decay from $10^{-3}$ to 0, gradient clipping at 10 |
| Batch size / epochs | 16 / 200 (62 steps per epoch) |
| Loss (normalized units) | $0.1\cdot\mathrm{MSE}(E) + \mathrm{MSE}(F)$ |
| Model selection | best validation force MAE (checked every 10 epochs) |
| Precision | float32 |

Checkpoints (parameters, optimizer state, history) are written atomically every 5 epochs, and training resumes automatically if the config matches.

---

## Results

### Accuracy

| Metric | Test | Validation (best) |
| --- | --- | --- |
| Force MAE | **0.661 kcal/mol/Å** (about 2.5% of $\sigma_F$) | 0.655 |
| Energy MAE | **0.150 kcal/mol** | 0.139 |

Validation and test agree closely, and the force parity is tight out to ±150 kcal/mol/Å. The energy scatter widens above about +5 kcal/mol, which I would expect to reflect fewer training frames there (not checked).

![Parity plots](figs/parity.png)

### Equivariance

Each test transforms the input, runs the model, and compares with transforming the output. Random orthogonal matrices come from a QR decomposition with the determinant forced to $\pm1$.

| Test | Untrained, float64 (max abs error) | Trained, float32 (relative error) |
| --- | --- | --- |
| Force rotation | 3.3e-14 | 1.9e-6 |
| Force reflection | 1.9e-14 | 1.7e-6 |
| Force translation | 1.2e-14 | 4.7e-6 |
| Force permutation | 3.5e-15 | 2.6e-7 |
| Energy rotation | 1.3e-15 | 3.7e-7 |
| Energy reflection | 4.4e-16 | 1.5e-7 |

The float64 column is a random 9-atom configuration on the untrained network. The float32 column is the trained network on a real test frame, with error divided by the largest force or energy magnitude. Float32 errors need a relative measure because an untrained network produces forces of order 2,660. All values are rounding-level.

### Molecular dynamics (NVE)

Velocity Verlet with $\Delta t = 0.5$ fs, started from a test frame with Maxwell–Boltzmann velocities rescaled to exactly 300 K and center-of-mass drift removed. Potential energies are relative to the dataset mean, since adding the raw mean back would cost float32 precision.

| Run | Steps (time) | Total-energy range | Fitted slope | Std |
| --- | --- | --- | --- | --- |
| Check A: from rest | 100 (50 fs) | max deviation 5.7e-2 kcal/mol (0.6% of the 9.3 kcal/mol exchanged) | — | — |
| Check B: 300 K | 2,000 (1 ps) | 0.20 kcal/mol | −3.5e-2 kcal/mol/ps | 2.8e-2 |
| Long run | 20,000 (10 ps) | 0.36 kcal/mol | +1.6e-2 kcal/mol/ps | 6.1e-2 |

Over 10 ps the molecule stays intact (pair distances 0.89–4.38 Å, no NaNs) and the potential energy stays within [−10.3, 7.6] kcal/mol against a training range of [−9.6, 14.3].

![Energy conservation, 10 ps](figs/energy_long.png)

**Timestep convergence** (same start, 1 ps at each timestep):

| $\Delta t$ (fs) | 0.1 | 0.25 | 0.5 | 1.0 |
| --- | --- | --- | --- | --- |
| std($\Delta E_\text{total}$), kcal/mol | 9.9e-4 | 8.5e-3 | 2.9e-2 | 1.0e-1 |

The log–log fit has slope **2.00**, the $\Delta t^2$ scaling expected of velocity Verlet.

![Timestep sweep](figs/dt_sweep.png)

**Bond distribution.** The hydroxyl O–H distance along the trajectory and across the test frames both center near 0.975 Å and span about 0.89–1.07 Å, with the MD histogram slightly broader.

![O–H bond distribution](figs/bonds.png)

### Findings

- **A conservative potential trained on 1,000 frames runs stable dynamics.** Over 10 ps the molecule stays intact and the potential energy exceeds the training range by at most 0.7 kcal/mol.
- **The energy error scales as $\Delta t^2$** across a 10× range of timesteps, so the learned surface is smooth enough for the integrator to behave as on a real force field.
- **There is a slow, small upward wander in total energy.** The center of the band rises by about 0.1 kcal/mol over 10 ps (roughly 1% of the thermal kinetic energy), with a step near 3 ps. A shifting shadow-Hamiltonian offset is a plausible cause, but I did not re-run the 10 ps trajectory at a smaller timestep, so this is supported by the sweep and not directly tested.
- **The run is hotter than its label.** Temperature averages about 600 K (swinging roughly 200–1000 K). In NVE it is set by the total energy, and the starting frame (+4.8 kcal/mol above the dataset mean) is already high on the surface, so a 300 K velocity kick gives a hotter run. This is physics, not a bug, and it is close to the 500 K of the data. The slightly broader bond histogram is consistent with this but not proof of it.

---

## Limitations

- **One molecule, one trajectory, one seed.** The MD results come from a single 10 ps run from one starting frame. The energy wander would need several starting frames and longer runs to characterize.
- **Optimistic test error.** Train, validation, and test frames are random draws from the same trajectory, so the test MAE measures interpolation, not generalization to new molecules, temperatures, or distant geometries.
- **No reference dynamics.** There is no DFT trajectory to compare against. The checks are energy conservation, stability, timestep convergence, and one bond distribution; a vibrational spectrum from the velocity autocorrelation was not done.
- **The timestep fit is four points.** Segment-to-segment slopes range from about 1.7 to 2.4, so the result is consistent with $\Delta t^2$ but is not a precise exponent.
- **Autodiff head only.** Project 04 compared autodiff and direct force heads; this project does not, so it does not itself show the accuracy-versus-conservation tradeoff.
- **Precision.** Training and MD run in float32, and the strict float64 equivariance test was run on the untrained network only.

---

## Libraries

| Purpose | Library |
| --- | --- |
| Arrays, autodiff, jit, vmap, scan | `jax` |
| Adam, learning-rate schedule, gradient clipping | `optax` |
| Array handling | `numpy` |
| Reading MD17 only (no models or layers used) | `torch`, `torch_geometric` |
| Visualization | `matplotlib` |

---

## How to Run

```bash
pip install jax optax numpy matplotlib torch torch_geometric
python run.py
```

Hyperparameters live in `config.py`. Switches at the top of `run.py`:

| Switch | Meaning |
| --- | --- |
| `TRAIN` | `True` trains (resuming from `checkpoint.pkl` if the config matches); `False` loads `params.pkl` and `meta.pkl` |
| `DO_MD` | run the MD stages |
| `DO_DT_SWEEP` | run the timestep sweep (slow: one compile per timestep) |
| `DO_BONDS` | compare the O–H bond distribution with the data |
| `FORCE_LONG_RUN` | run the 10 ps trajectory even if the earlier checks fail |

The MD stages run a zero-velocity check, a 1 ps thermal run, then the 10 ps run, with a blow-up check (pair distances, NaNs, potential energy outside the training range) after each. If the short checks fail, the long run is skipped.

Produces, in `figs/`: `training.png`, `parity.png`, `energy_short.png`, `energy_long.png`, `bonds.png`, `dt_sweep.png`, plus `params.pkl`, `meta.pkl`, `checkpoint.pkl`, and the trajectories `traj_short.npz` and `traj.npz`.
