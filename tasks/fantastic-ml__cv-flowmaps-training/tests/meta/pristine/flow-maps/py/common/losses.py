"""
Nicholas M. Boffi
10/5/25

Loss functions for learning.
"""

import functools
from typing import Callable, Dict, Tuple

import jax
import jax.numpy as jnp
from ml_collections import config_dict

from . import flow_map as flow_map
from . import interpolant as interpolant
from . import loss_args

Parameters = Dict[str, Dict]


def mean_reduce(func):
    """
    A decorator that computes the mean of the output of the decorated function.
    Designed to be used on functions that are already batch-processed (e.g., with jax.vmap).
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        batched_outputs = func(*args, **kwargs)
        return jnp.mean(batched_outputs)

    return wrapper


# ---------------------------------------------------------------------------
# Few-step generator training objective (editable).
#
# Conventions: t = 0 is the Gaussian base, t = 1 is data. x0 is a batch of base
# samples (x0 = NOISE_STD * N(0, I)), x1 a batch of training images in [-1, 1].
# The fixed network is a two-time flow map X_{s,t}(x) = x + (t - s) phi_{s,t}(x):
#   net.apply(params, s, t, x, label, train=..., rngs=...)              -> X_{s,t}(x)
#   net.apply(..., return_X_and_phi=True)                               -> (X, phi)
#   net.apply(params, s, t, x, label, ..., method="calc_phi")           -> phi_{s,t}(x)
#   net.apply(params, t, x, label, ..., method="calc_b")                -> phi_{t,t}(x)
#   net.apply(params, s, t, x, label, ..., method="partial_t")          -> (X, dX/dt)
#   net.apply(params, s, t, x, label, ..., method="partial_s")          -> (X, dX/ds)
#   net.apply(params, s, t, method="calc_weight")                       -> learned log-variance
# All of these act on ONE sample (no batch axis); vmap over the batch.
# Dropout is active with train=True and rngs={"dropout": key}.
#
# Menu constants read by the fixed harness (validated; see the task description):
#   NOISE_STD         std of the base Gaussian, in [0.25, 2.0]
#   PARAMETERIZATION  "euler" (phi = sigma_d F(x / sigma_d)), "sedm" / "efm" (IMM simple-EDM / Euler-FM)
#   SAMPLER           multistep rule used at evaluation (the step count is fixed
#                     by the evaluator):
#                     {"rule": "compose", "t_eps": e}                 uniform grid on [e, 1-e]
#                     {"rule": "pushforward", "t_eps": e, "mid_eta": m} IMM pushforward
#                     {"rule": "renoise", "t_eps": e}                 SoFlow re-noising
#   OPTIMIZER         None (the backbone's own recipe) or {"type": "radam"|"adam"|"adamw",
#                     "lr", "b1", "b2", "eps", "weight_decay", "warmup_steps", "clip",
#                     "schedule": "constant"|"sqrt"|"cosine"|"linear"|"wsd"|"piecewise"
#                     (+ "sqrt_start" | "final_ratio" | "decay_frac" | "knots")}
#   EMA_DECAY         None (0.9999) or the decay of the evaluated per-step EMA
#   BATCH_SIZE        None (the harness batch) or an int; the budget is a fixed number of
#                     training samples, so the step count becomes floor(samples / BATCH_SIZE)
#   DROPOUT           None (the backbone's preset rate) or the rate of its dropout layers
#   AUX_HEAD          None or {"dit_depth": k}: adds an auxiliary output head (DiT: own
#                     last k blocks + final layer; U-Nets: own decoder), returned by
#                     net.apply(..., method="calc_phi_aux") -> (phi, aux); unused at sampling
#   AUGMENT           None or EDM AugmentPipe settings ({"p": 0.12, "xflip": 1e8, ...}); the
#                     trainer augments x1 and passes the augmentation labels as `label`
#   sampling_plan(n)  optional function returning a program over trusted ops for an
#                     n-step sampler (overrides SAMPLER): {"ops": [...], "out": r}, with
#                     ["map", dst, src, s, t] (one NFE) and ["lin", dst, [[c, r], ...], c_noise];
#                     may also take the backbone name: sampling_plan(n, backbone)
# Every menu constant may instead be a dict keyed by backbone, {"edm2": ..., "songunet": ...,
# "dit": ...}; the objective can read the backbone from cfg.network.backbone.
# ---------------------------------------------------------------------------

NOISE_STD = 0.5
PARAMETERIZATION = "euler"
SAMPLER = {"rule": "compose", "t_eps": 0.0}
OPTIMIZER = None
AUX_HEAD = None
AUGMENT = None


def setup_loss(
    cfg: config_dict.ConfigDict, net: flow_map.FlowMap, interp: interpolant.Interpolant
) -> Callable:
    """Return loss(params, teacher_params, x0, x1, label, key, step) -> scalar.

    teacher_params is a copy of the current parameters (use it under
    jax.lax.stop_gradient for self-distillation targets); step is the
    optimizer step (0-based); cfg.optimization.total_steps is the budget.
    """
    diag_fraction = 0.75

    def diagonal(params, x0, x1, label, t, rng):
        It = interp.calc_It(t, x0, x1)
        It_dot = interp.calc_It_dot(t, x0, x1)
        bt = net.apply(params, t, It, label, train=True, method="calc_b", rngs=rng)
        return jnp.sum((bt - It_dot) ** 2)

    def offdiagonal(params, teacher_params, x0, x1, label, s, t, rng):
        Is = interp.calc_It(s, x0, x1)
        Xst, dt_Xst = net.apply(
            params, s, t, Is, label, train=False, method="partial_t", rngs=rng
        )
        b_eval = jax.lax.stop_gradient(
            net.apply(
                teacher_params,
                t,
                jax.lax.stop_gradient(Xst),
                label,
                train=False,
                method="calc_b",
                rngs=rng,
            )
        )
        return jnp.sum((b_eval - dt_Xst) ** 2)

    def loss(params, teacher_params, x0, x1, label, key, step):
        del step
        bs = x0.shape[0]
        diag_bs = max(1, int(bs * diag_fraction))
        k_t, k_s1, k_s2, k_drop = jax.random.split(key, 4)
        t_diag = jax.random.uniform(k_t, (diag_bs,))
        a = jax.random.uniform(k_s1, (bs - diag_bs,))
        b = jax.random.uniform(k_s2, (bs - diag_bs,))
        s_off, t_off = jnp.minimum(a, b), jnp.maximum(a, b)
        drop = {"dropout": jax.random.split(k_drop, bs)}
        lab_d = None if label is None else label[:diag_bs]
        lab_o = None if label is None else label[diag_bs:]
        l_diag = jax.vmap(diagonal, in_axes=(None, 0, 0, None if label is None else 0, 0, 0))(
            params, x0[:diag_bs], x1[:diag_bs], lab_d, t_diag,
            {"dropout": drop["dropout"][:diag_bs]},
        )
        l_off = jax.vmap(
            offdiagonal, in_axes=(None, None, 0, 0, None if label is None else 0, 0, 0, 0)
        )(
            params, teacher_params, x0[diag_bs:], x1[diag_bs:], lab_o, s_off, t_off,
            {"dropout": drop["dropout"][diag_bs:]},
        )
        return (jnp.sum(l_diag) + jnp.sum(l_off)) / bs

    return loss
