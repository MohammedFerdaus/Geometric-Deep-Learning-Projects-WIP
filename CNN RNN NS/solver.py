import jax
import jax.numpy as jnp
from jax import lax

# Plain Python module-level constants. Floats and ints, no arrays yet.
NX = 128            # grid cells
L = 1.0             # domain length, periodic on [0, L)
DX = L / NX         # cell width
C = 1.0             # sound speed, so pressure p = C**2 * rho
NU = 0.01           # viscosity (start LARGE so shocks stay resolved)
T_SAVE = 300        # number of saved snapshots
DT_SAVE = 0.005     # simulated time between saved snapshots
CFL = 0.4           # safety factor for the stable timestep

def physical_flux(U):
    rho = U[0]
    m = U[1]

    u = m / rho

    mass_flux = m
    momentum_flux = m * u + C**2 * rho

    return jnp.stack([mass_flux, momentum_flux], axis=0)

def rusanov_interface_flux(U):
    UL = U
    UR = jnp.roll(U, -1, axis=1)

    FL = physical_flux(UL)
    FR = physical_flux(UR)

    uL = UL[1] / UL[0]
    uR = UR[1] / UR[0]

    a = jnp.maximum(jnp.abs(uL) + C, jnp.abs(uR) + C)
    F_half = 0.5 * (FL + FR) - 0.5 * a[None, :] * (UR - UL)

    return F_half

def viscous_term(U):
    u = U[1] / U[0]
    u_xx = (jnp.roll(u, -1, axis=-1) - 2 * u + jnp.roll(u, 1, axis=-1)) / DX**2
    visc = NU * u_xx

    return jnp.stack([jnp.zeros_like(visc), visc], axis=0)

def rhs(U):
    F_half = rusanov_interface_flux(U)
    F_left = jnp.roll(F_half, 1, axis=1)
    conv = -(F_half - F_left) / DX

    return conv + viscous_term(U)

def stable_dt(U):
    rho = U[0]
    m = U[1]
    u = m / rho

    dt_adv = (CFL * DX) / (jnp.max(jnp.abs(u)) + C)
    dt_visc = 0.25 * DX**2 * jnp.min(rho) / NU

    return jnp.minimum(dt_adv, dt_visc)

def step_rk2(U, dt):
    k1 = rhs(U)
    U1 = U + dt * k1
    k2 = rhs(U1)

    return 0.5 * U + 0.5 * (U1 + dt * k2)

def advance_to_next_save(U):
    def cond_fn(state):
        U, t = state

        return t < DT_SAVE

    def body_fn(state):
        U, t = state
        dt = jnp.minimum(stable_dt(U), DT_SAVE - t)

        return (step_rk2(U, dt), t + dt)

    U_final, _ = lax.while_loop(cond_fn, body_fn, (U, jnp.array(0.0)))

    return U_final

@jax.jit
def simulate(U0):
    def scan_body(U, _):
        U_next = advance_to_next_save(U)

        return U_next, U_next

    _, traj = lax.scan(scan_body, U0, None, length=T_SAVE - 1)
    traj = jnp.concatenate([U0[None], traj], axis=0)

    return traj