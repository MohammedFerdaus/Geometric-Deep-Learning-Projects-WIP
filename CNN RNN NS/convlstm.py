import jax
import jax.numpy as jnp
import jax.random as jrand
from jax import lax

ENC = 16
HID = 32
K = 5

def init_conv(key, c_in, c_out, k):
    w = jrand.normal(key, (c_out, c_in, k)) * jnp.sqrt(2.0 / (c_in * k))
    b = jnp.zeros((c_out,))

    return {"w": w, "b": b}

def conv1d_periodic(p, x):
    k = p["w"].shape[-1]
    pad = k // 2
    xp = jnp.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="wrap")

    y = lax.conv_general_dilated(
        xp, p["w"],
        window_strides=(1,),
        padding="VALID",
        dimension_numbers=("NCW", "OIW", "NCW"))

    return y + p["b"][None, :, None]

def init_params(key):
    k1, k2, k3, k4 = jrand.split(key, 4)

    return {
        "enc": init_conv(k1, 2, ENC, K),
        "cell": init_conv(k2, ENC + HID, 4 * HID, K),
        "dec1": init_conv(k3, HID, HID, K),
        "dec2": init_conv(k4, HID, 2, K),
    }

def init_state(params, batch_size, nx):
    h = jnp.zeros((batch_size, HID, nx))
    c = jnp.zeros((batch_size, HID, nx))

    return (h, c)

def convlstm_cell(p, state, x):
    h, c = state
    z = conv1d_periodic(p, jnp.concatenate([x, h], axis=1))
    i, f, o, g = jnp.split(z, 4, axis=1)

    c_new = jax.nn.sigmoid(f + 1.0) * c + jax.nn.sigmoid(i) * jnp.tanh(g)
    h_new = jax.nn.sigmoid(o) * jnp.tanh(c_new)

    return (h_new, c_new)

def step(params, state, frame):
    x = jax.nn.gelu(conv1d_periodic(params["enc"], frame))
    new_state = convlstm_cell(params["cell"], state, x)
    h, _ = new_state
    y = jax.nn.gelu(conv1d_periodic(params["dec1"], h))
    delta = conv1d_periodic(params["dec2"], y)

    return new_state, frame + delta

MODEL = {
    "init_params": init_params,
    "init_state": init_state,
    "step": step
}
