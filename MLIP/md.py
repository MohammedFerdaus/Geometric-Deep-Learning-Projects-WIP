import jax
import numpy as np
import jax.numpy as jnp
import jax.random as jrand
from config import MASSES, KB, ACC_CONV
import painn

def masses_from_z(z):
    z_arr = np.asarray(z)
    
    return jnp.asarray([MASSES[int(zi)] for zi in z_arr], dtype=jnp.float32)

def kinetic_energy(vel, masses):
    m = jnp.asarray(masses, dtype=vel.dtype)[:, None]
    
    return 0.5 * jnp.sum(m * (vel ** 2)) / ACC_CONV

def temperature(ke, n_atoms):
    dof = max(3 * int(n_atoms) - 6, 1)
    
    return 2.0 * ke / (KB * dof)

def init_velocities(key, masses, T):
    masses = jnp.asarray(masses, dtype=jnp.float32)
    n_atoms = masses.shape[0]
    sigma = jnp.sqrt(KB * T / masses) * jnp.sqrt(ACC_CONV)

    vel = jrand.normal(key, shape=(n_atoms, 3), dtype=masses.dtype) * sigma[:, None]
    com_vel = jnp.sum(masses[:, None] * vel, axis=0, keepdims=True) / jnp.sum(masses)
    
    return vel - com_vel

def make_force_fn(params, z, cfg, F_std, E_mean=0.0):
    z = jnp.asarray(z)

    @jax.jit
    def force_fn(pos):
        E_hat, F_hat = painn.energy_and_forces(params, pos, z, cfg)
        
        return E_hat * F_std + E_mean, F_hat * F_std
    return force_fn


def run_nve(force_fn, pos0, vel0, masses, dt, n_steps):
    masses = jnp.asarray(masses, dtype=pos0.dtype)
    m = masses[:, None]
    n_atoms = masses.shape[0]

    E0, F0 = force_fn(pos0)
    ke0 = kinetic_energy(vel0, masses)

    def step(carry, _):
        pos, vel, F = carry
        vel_half = vel + 0.5 * dt * (F / m) * ACC_CONV
        pos_new = pos + dt * vel_half

        E_new, F_new = force_fn(pos_new)
        vel_new = vel_half + 0.5 * dt * (F_new / m) * ACC_CONV
        ke_new = kinetic_energy(vel_new, masses)

        return (pos_new, vel_new, F_new), (pos_new, E_new, ke_new)

    _, (pos_rest, pe_rest, ke_rest) = jax.lax.scan(
        step, (pos0, vel0, F0), None, length=n_steps)

    pos_t = jnp.concatenate([pos0[None, ...], pos_rest], axis=0)
    pe_t = jnp.concatenate([E0[None], pe_rest], axis=0)
    ke_t = jnp.concatenate([ke0[None], ke_rest], axis=0)
    total_t = pe_t + ke_t
    temp_t = jax.vmap(lambda k: temperature(k, n_atoms))(ke_t)
    t_fs = jnp.arange(n_steps + 1, dtype=pos0.dtype) * dt

    return {
        "t": t_fs,
        "pos": pos_t,
        "pe": pe_t,
        "ke": ke_t,
        "total": total_t,
        "temp": temp_t
        }

def drift_stats(traj):
    t_ps = np.asarray(traj["t"], dtype=np.float64) / 1000.0
    total = np.asarray(traj["total"], dtype=np.float64)

    slope_per_ps = float(np.polyfit(t_ps, total, 1)[0])
    std = float(np.std(total))
    energy_range = float(np.max(total) - np.min(total))

    return {
        "slope_per_ps": slope_per_ps,
        "std": std,
        "range": energy_range,
    }