"""Flow-policy networks shared by the runtime (untrusted side) and the trusted evaluator.

Two base architectures, one per family of settings:
  * ``ogpo``     -- the OGPO codebase's MLP velocity field (ActorVectorField: [obs, x_t, emb(t)]
                    -> v, 4x512 or 5x512 SiLU MLP, sinusoidal time embedding), the base policy
                    of the Robomimic settings (BC-trained with OGPO's own pipeline).
  * ``reinflow`` -- ReinFlow's FlowMLP (ReinFlow/ReinFlow@e722e151 model/flow/mlp_flow.py:
                    Mish time-embedding MLP on a sinusoidal embedding, [x_t, emb(t), obs] ->
                    Linear -> pre-activation residual block(s) -> Linear), the released
                    1-ReFlow checkpoints of the Gym locomotion setting, converted to JAX.

All velocity fields use the convention x_t = (1 - t) x_0 + t x_1, x_0 ~ N(0, I), t in [0, 1),
and the deployed sampler is K explicit Euler steps from x_0 (``euler_sample``), or one of the
menu's other integrators (``menu_sample``: midpoint, Heun, Euler-Maruyama).
"""
import math

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


def mish(x):
    return x * jnp.tanh(jax.nn.softplus(x))


ACTS = {"relu": jax.nn.relu, "mish": mish, "tanh": jnp.tanh, "silu": jax.nn.silu, "gelu": jax.nn.gelu}


class SinusoidalPosEmb(nn.Module):
    dim: int

    def __call__(self, t):                      # t: (B, 1)
        half = self.dim // 2
        f = jnp.exp(jnp.arange(half) * -(math.log(10000) / (half - 1)))
        e = t * f[None, :]
        return jnp.concatenate([jnp.sin(e), jnp.cos(e)], axis=-1)


class ReinFlowMLP(nn.Module):
    """JAX port of ReinFlow's FlowMLP with residual_style=True (Gym 1-ReFlow checkpoints)."""
    act_dim_total: int
    time_dim: int = 16
    mlp_dims: tuple = (512, 512, 512)
    activation: str = "relu"

    @nn.compact
    def __call__(self, obs, x, t):
        act = ACTS[self.activation]
        temb = SinusoidalPosEmb(self.time_dim)(t.reshape(-1, 1))
        temb = nn.Dense(self.time_dim * 2, name="time_l0")(temb)
        temb = nn.Dense(self.time_dim, name="time_l2")(mish(temb))
        h = jnp.concatenate([x, temb, obs], axis=-1)
        hid = self.mlp_dims[0]
        n_hidden = len(self.mlp_dims) + 2 - 3
        assert n_hidden % 2 == 0
        h = nn.Dense(hid, name="in")(h)
        for b in range(n_hidden // 2):
            r = h
            h = nn.Dense(hid, name=f"res{b}_l1")(act(h))
            h = nn.Dense(hid, name=f"res{b}_l2")(act(h))
            h = h + r
        return nn.Dense(self.act_dim_total, name="out")(h)


def convert_reinflow_state_dict(sd, n_blocks=1):
    """torch FlowMLP state dict (keys without 'network.') -> flax params of ReinFlowMLP."""
    def lin(prefix):
        return {"kernel": np.asarray(sd[prefix + ".weight"]).T.astype(np.float32),
                "bias": np.asarray(sd[prefix + ".bias"]).astype(np.float32)}
    p = {"time_l0": lin("time_embedding.1"), "time_l2": lin("time_embedding.3"),
         "in": lin("mlp_mean.layers.0")}
    for b in range(n_blocks):
        p[f"res{b}_l1"] = lin(f"mlp_mean.layers.{1 + b}.l1")
        p[f"res{b}_l2"] = lin(f"mlp_mean.layers.{1 + b}.l2")
    p["out"] = lin(f"mlp_mean.layers.{1 + n_blocks}")
    return {"params": p}


def euler_sample(vel_fn, obs, x0, K, clip_intermediate=False):
    """K explicit Euler steps of the velocity field from x0; the output is clipped to [-1, 1]."""
    x = x0
    for i in range(K):
        t = jnp.full((x.shape[0], 1), i / K)
        x = x + vel_fn(obs, x, t) / K
        if clip_intermediate:
            x = jnp.clip(x, -1.0, 1.0)
    return jnp.clip(x, -1.0, 1.0)


def menu_sample(vel_fn, obs, x0, K, clip_intermediate=False, sampler="euler", sde_sigma=None, sde_key=None):
    """The deployable integrators of the policy menu, K steps from x0; the output is clipped to [-1, 1].

    euler    : x <- x + v(x, t) dt                                    (1 NFE per step; = euler_sample)
    midpoint : x <- x + v(x + v(x, t) dt / 2, t + dt / 2) dt          (2 NFE per step)
    heun     : x <- x + (v(x, t) + v(x + v(x, t) dt, t + dt)) dt / 2  (2 NFE per step)
    sde_sigma (euler only): Euler-Maruyama, x <- x + v(x, t) dt + sigma * sqrt(dt) * xi with xi ~ N(0, I)
    drawn from ``sde_key`` (a scalar or per-dimension sigma). clip_intermediate clips every state.
    With sampler="euler" and no sde_sigma this is exactly euler_sample."""
    if sampler == "euler" and sde_sigma is None:
        return euler_sample(vel_fn, obs, x0, K, clip_intermediate)
    x = x0
    dt = 1.0 / K
    for i in range(K):
        t0 = jnp.full((x.shape[0], 1), i * dt)
        v = vel_fn(obs, x, t0)
        if sampler == "euler":
            x = x + v * dt
        elif sampler == "midpoint":
            x = x + vel_fn(obs, x + v * (dt / 2), t0 + dt / 2) * dt
        elif sampler == "heun":
            x = x + (v + vel_fn(obs, x + v * dt, t0 + dt)) * (dt / 2)
        else:
            raise ValueError(f"unknown sampler {sampler!r}")
        if sde_sigma is not None:
            x = x + jnp.asarray(sde_sigma, x.dtype) * math.sqrt(dt) * jax.random.normal(jax.random.fold_in(sde_key, i), x.shape)
        if clip_intermediate:
            x = jnp.clip(x, -1.0, 1.0)
    return jnp.clip(x, -1.0, 1.0)


def _torch_linear(fan_in):
    """torch.nn.Linear's default init: kernel and bias ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    lim = 1.0 / math.sqrt(fan_in)
    return (lambda k, sh, dt=jnp.float32: jax.random.uniform(k, sh, dt, -lim, lim))


class GaussianMLPMean(nn.Module):
    """The mean network of DPPO's Gaussian_MLP with residual_style=True (irom-princeton/dppo
    model/common/mlp_gaussian.py + model/common/mlp.ResidualMLP / TwoLayerPreActivationResNetLinear):
    Linear(in, h) -> (len(dims) - 1) / 2 pre-activation residual blocks [x + l2(act(l1(act(x))))] ->
    Linear(h, out) -> tanh (tanh_output=True). Inputs are normalised observations, outputs normalised
    action chunks (both to [-1, 1] with the dataset min / max, as DPPO's robomimic pipeline)."""
    dims: tuple
    out_dim: int
    act: str = "mish"

    @nn.compact
    def __call__(self, x):
        assert (len(self.dims) - 1) % 2 == 0 and len(set(self.dims)) == 1, "ResidualMLP: equal widths, odd count"
        h, f = self.dims[0], ACTS[self.act]
        x = nn.Dense(h, kernel_init=_torch_linear(x.shape[-1]), bias_init=_torch_linear(x.shape[-1]), name="l_in")(x)
        for i in range((len(self.dims) - 1) // 2):
            r = x
            x = nn.Dense(h, kernel_init=_torch_linear(h), bias_init=_torch_linear(h), name=f"b{i}_l1")(f(x))
            x = nn.Dense(h, kernel_init=_torch_linear(h), bias_init=_torch_linear(h), name=f"b{i}_l2")(f(x))
            x = x + r
        return jnp.tanh(nn.Dense(self.out_dim, kernel_init=_torch_linear(h), bias_init=_torch_linear(h), name="l_out")(x))


def gaussian_mean_action(params, dims, act, obs, obs_min, obs_max, act_min, act_max, out_dim):
    """Deterministic action chunk of a DPPO-style Gaussian policy: normalise obs, mean network, unnormalise."""
    o = 2.0 * (obs - obs_min) / (obs_max - obs_min + 1e-6) - 1.0
    m = GaussianMLPMean(tuple(dims), out_dim, act).apply({"params": params}, o)
    H = out_dim // act_min.shape[-1]
    lo, hi = jnp.tile(act_min, H), jnp.tile(act_max, H)
    return (m + 1.0) / 2.0 * (hi - lo) + lo          # env/gym_utils/wrapper/robomimic_lowdim.unnormalize_action


# --------------------------------------------------------------------------- flat <-> tree
def flatten_params(tree, prefix=""):
    out = {}
    for k, v in tree.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict) or hasattr(v, "items"):
            out.update(flatten_params(dict(v), key))
        else:
            out[key] = np.asarray(v, np.float32)
    return out


def unflatten_params(flat):
    tree = {}
    for key, v in flat.items():
        node = tree
        parts = key.split("/")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = jnp.asarray(v)
    return tree
