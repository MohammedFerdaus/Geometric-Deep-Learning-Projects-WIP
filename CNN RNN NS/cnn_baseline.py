import jax
import jax.numpy as jnp
from convlstm import (init_conv, conv1d_periodic)

W = 60
K = 5

def init_params(key):
    sizes = [(2, W), (W, W), (W, W), (W, 2)]
    keys = jax.random.split(key, 4)
    layers = [init_conv(k, a, b, K) for k, (a, b) in zip(keys, sizes)]

    return {"layers": layers}

def init_state(params, batch_size, nx):
    return None

def step(params, state, frame):
    x = frame
    layers = params["layers"]

    for p in layers[:-1]:
        x = jax.nn.gelu(conv1d_periodic(p, x))
    delta = conv1d_periodic(layers[-1], x)

    return state, frame + delta

MODEL = {
    "init_params": init_params,
    "init_state": init_state,
    "step": step
}
