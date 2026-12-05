import jax
import painn
import jax.numpy as jnp
import jax.random as jrand

from config import CFG

def random_orthogonal(key, proper=True):
    A = jrand.normal(key, (3, 3))
    Q, R = jnp.linalg.qr(A)
    Q = Q * jnp.sign(jnp.diag(R))
    d = jnp.linalg.det(Q)

    if (d > 0) != proper:
        Q = Q.at[:, 0].set(-Q[:, 0])

    return Q

def force_fn(params, x, z):
    return painn.energy_and_forces(params, x, z, CFG)[1]

def energy_fn(params, x, z):
    return painn.energy(params, x, z, CFG)

def force_equivariance_error(params, x, z, R):
    f_then_rotate = force_fn(params, x, z) @ R.T
    rotate_then_f = force_fn(params, x @ R.T, z)

    return jnp.max(jnp.abs(f_then_rotate - rotate_then_f))

def energy_invariance_error(params, x, z, R):
    return jnp.abs(energy_fn(params, x @ R.T, z) - energy_fn(params, x, z))

def translation_error(params, x, z, t):
    force_translated = force_fn(params, x + t, z)
    force_original = force_fn(params, x, z)

    return jnp.max(jnp.abs(force_translated - force_original))

def permutation_error(params, x, z, perm):
    f_new = force_fn(params, x[perm], z[perm])
    f_old = force_fn(params, x, z)[perm]

    return jnp.max(jnp.abs(f_new - f_old))

def run_all_tests(params, x, z, key, tol=1e-4):
    k1, k2, k3, k4 = jrand.split(key, 4)
    R_rot = random_orthogonal(k1, proper=True)
    R_refl = random_orthogonal(k2, proper=False)
    
    t = jrand.normal(k3, (3,)) * 5.0
    perm = jrand.permutation(k4, x.shape[0])

    tests = {
        "force rotation": lambda: force_equivariance_error(params, x, z, R_rot),
        "force reflection": lambda: force_equivariance_error(params, x, z, R_refl),
        "force translation": lambda: translation_error(params, x, z, t),
        "force permutation": lambda: permutation_error(params, x, z, perm),
        "energy rotation": lambda: energy_invariance_error(params, x, z, R_rot),
        "energy reflection": lambda: energy_invariance_error(params, x, z, R_refl),
    }

    f_scale = float(jnp.max(jnp.abs(force_fn(params, x, z))))
    e_scale = float(jnp.abs(energy_fn(params, x, z)))
    
    print("max |force|:", f_scale)
    for name, test in tests.items():
        err = float(test())
        scale = e_scale if name.startswith("energy") else f_scale
        rel = err / max(scale, 1.0)
        print(f"{name:18s} abs {err:.2e}  rel {rel:.2e}  {'PASS' if rel < tol else 'FAIL'}")