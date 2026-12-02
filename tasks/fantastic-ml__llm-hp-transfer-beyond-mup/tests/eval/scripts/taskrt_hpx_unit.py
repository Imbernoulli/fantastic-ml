"""Unit-scaled operations for the opt-in unit-scaled op mode of llm-hp-transfer-beyond-mup's fixed harness
(verifier-side, NOT agent-editable).

A rule whose spec carries ``"unit_scaled": True`` asks the harness to evaluate the SAME fixed architecture
with every op replaced by its unit-scaled counterpart from Graphcore's ``unit_scaling`` library, the
reference implementation of Unit Scaling (Blake et al., ICML 2023) and of u-muP (Blake et al., ICLR 2025,
arXiv:2407.17465).  Unit-scaled ops apply separate constant scales in the forward and the backward pass
(``scale_fwd`` / ``scale_bwd``); the forward scales change the function, the backward scales change the
gradient each tensor receives.  Nothing here is chosen by the rule: the scales follow from tensor shapes,
exactly as in the library.  With the flag unset (every rule's default) none of this code runs.

Each function is a line-for-line port of graphcore-research/unit-scaling@a7b5b3cff2a4415d8308eabf5c1793439eee8c1b
(file and lines given per function) and is checked numerically against the library itself: same inputs,
same parameters -> identical outputs and identical gradients.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

_LINEAR, _EMB, _LN, _DROP, _CE, _BMM, _SOFTMAX = (F.linear, F.embedding, F.layer_norm, F.dropout, F.cross_entropy,
                                                  torch.bmm, torch.softmax)


class _ScaledGrad(torch.autograd.Function):
    """unit_scaling/scale.py:13-36 -- a forward scale and an independent backward scale."""

    @staticmethod
    def forward(ctx, X: Tensor, fwd_scale: float, bwd_scale: float) -> Tensor:
        ctx.save_for_backward(torch.tensor(bwd_scale, dtype=X.dtype))
        return fwd_scale * X

    @staticmethod
    def backward(ctx, grad_Y: Tensor):
        (bwd_scale,) = ctx.saved_tensors
        return bwd_scale * grad_Y, None, None


def scale_fwd(x: Tensor, scale: float) -> Tensor:          # unit_scaling/scale.py:46-58
    return _ScaledGrad.apply(x, scale, 1.0)


def scale_bwd(x: Tensor, scale: float) -> Tensor:          # unit_scaling/scale.py:61-73
    return _ScaledGrad.apply(x, 1.0, scale)


def linear(x: Tensor, W: Tensor, bias: Tensor = None) -> Tensor:
    """unit_scaling/functional.py:223-249 ``linear(constraint="to_output_scale", scale_power=(0.5, 0.5, 0.5))``,
    no bias: output and grad(input) scaled by fan_in^-1/2, grad(weight) by batch^-1/2."""
    fan_out, fan_in = W.shape
    batch_size = x.numel() // fan_in
    output_scale = 1 / fan_in ** 0.5
    grad_input_scale = output_scale                       # constraint to_output_scale (constraints.py:115-140)
    grad_weight_scale = 1 / batch_size ** 0.5
    x = scale_bwd(x, grad_input_scale)
    W = scale_bwd(W, grad_weight_scale)
    bias = scale_bwd(bias, grad_weight_scale) if bias is not None else None
    return scale_fwd(_LINEAR(x, W, bias), output_scale)


def linear_readout(x: Tensor, W: Tensor) -> Tensor:
    """unit_scaling/functional.py:254-262 ``linear_readout(constraint=None)`` = linear with
    scale_power (1.0, 0.5, 0.5) and no constraint: output scaled by 1/fan_in, grad(input) by fan_out^-1/2,
    grad(weight) by batch^-1/2."""
    fan_out, fan_in = W.shape
    batch_size = x.numel() // fan_in
    x = scale_bwd(x, 1 / fan_out ** 0.5)
    W = scale_bwd(W, 1 / batch_size ** 0.5)
    return scale_fwd(_LINEAR(x, W), 1 / fan_in)


def embedding(idx: Tensor, W: Tensor) -> Tensor:
    """unit_scaling/functional.py:473-503: grad(weight) scaled by (num_embeddings / batch)^1/2."""
    batch_size = math.prod(idx.shape)
    W = scale_bwd(W, (W.shape[0] / batch_size) ** 0.5)
    return _EMB(idx, W)


def layer_norm(x: Tensor, d: int, weight: Tensor, bias: Tensor, eps: float) -> Tensor:
    """unit_scaling/functional.py:315-329: grad(weight), grad(bias) scaled by (d / numel)^1/2."""
    s = (d / x.numel()) ** 0.5
    return _LN(x, (d,), scale_bwd(weight, s) if weight is not None else None,
               scale_bwd(bias, s) if bias is not None else None, eps)


def add(a: Tensor, b: Tensor) -> Tensor:
    """unit_scaling/functional.py:368-393 ``add(constraint="to_output_scale")`` of two non-scalar tensors:
    output and both grads scaled by 2^-1/2."""
    s = 2 ** -0.5
    return scale_fwd(scale_bwd(a, s) + scale_bwd(b, s), s)


def gelu(x: Tensor) -> Tensor:
    """unit_scaling/functional.py:49-69 ``gelu(mult=1, constraint="to_output_scale")``: output and grad(input)
    scaled by logarithmic_interpolation(1/(1 + 0.25), 2, sqrt(2 / (1 - 1/pi)))."""
    s = _logarithmic_interpolation(alpha=1 / (1 + 0.25), lower=2.0, upper=(2 / (1 - 1 / math.pi)) ** 0.5)
    return scale_fwd(F.gelu(scale_bwd(x, s)), s)


def residual_split(x: Tensor, tau: float):
    """unit_scaling/functional.py:396-422: (residual, skip) with backward scales tau/sqrt(1+tau^2), 1/sqrt(1+tau^2)."""
    denom = (1 + tau ** 2) ** 0.5
    return scale_bwd(x, tau / denom), scale_bwd(x, 1 / denom)


def residual_add(residual: Tensor, skip: Tensor, tau: float) -> Tensor:
    """unit_scaling/functional.py:425-443: forward scales tau/sqrt(1+tau^2) and 1/sqrt(1+tau^2)."""
    denom = (1 + tau ** 2) ** 0.5
    return scale_fwd(residual, tau / denom) + scale_fwd(skip, 1 / denom)


def transformer_tau(index: int, layers: int, residual_mult: float = 1.0, residual_attn_ratio: float = 1.0) -> float:
    """unit_scaling/core/functional.py:83-123 transformer_residual_scaling_rule (u-muP App. G)."""
    alpha_mlp = residual_mult * (2 / (1 + residual_attn_ratio ** 2)) ** 0.5
    alpha_attn = residual_attn_ratio * alpha_mlp
    n_attn, n_mlp = (index + 1) // 2, index // 2
    return (alpha_attn if index % 2 == 0 else alpha_mlp) / (layers / 2 + n_attn * alpha_attn ** 2 + n_mlp * alpha_mlp ** 2) ** 0.5


def causal_sdpa(q: Tensor, k: Tensor, v: Tensor, logit_scale: float) -> Tensor:
    """unit_scaling/functional.py:506-541 ``scaled_dot_product_attention(is_causal=True, mult, dropout_p=0)`` on
    (B, H, T, d_head) tensors; ``logit_scale`` = mult / d_head."""
    T, d_head = v.shape[-2], v.shape[-1]
    mult = logit_scale * d_head
    scale = 1.0 / _logarithmic_interpolation(alpha=1 / (1 + 4 * d_head / mult ** 2),
                                             lower=(math.log(T) / T) ** 0.5, upper=1.0)
    q, k, v = (scale_bwd(t, scale) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=logit_scale)
    return scale_fwd(out, scale)


def dropout(x: Tensor, p: float, training: bool) -> Tensor:
    """unit_scaling/functional.py:176-185 (scale_elementwise, core/functional.py:17-44, constraint None):
    output and grad(input) scaled by (1 - p)^1/2 -- in eval mode too, as in the library."""
    s = (1 - p) ** 0.5
    return scale_fwd(_DROP(scale_bwd(x, s), p, training), s)


def _logarithmic_interpolation(alpha: float, lower: float, upper: float) -> float:   # core/functional.py:47-64
    return math.exp(alpha * math.log(upper) + (1 - alpha) * math.log(lower))


def causal_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, logit_scale: float, p: float,
                     training: bool) -> Tensor:
    """unit_scaling/functional.py:506-541 ``scaled_dot_product_attention(is_causal=True, mult)``.

    The library computes ``scale = (1-p)^1/2 / logarithmic_interpolation(1/(1 + 4 d_head/mult^2),
    (log(L)/L)^1/2, 1)``, scales the grads of q, k, v by it, runs SDPA with logit scale ``mult / d_head`` and
    post-softmax dropout ``p``, and scales the output by it.  Here ``logit_scale`` is the layer's attention
    multiplier (``mult = logit_scale * d_head``) and the SDPA is the fixed graph's own (causal additive mask,
    softmax, dropout on the probabilities, product with v), which is what F.scaled_dot_product_attention
    computes.  Eval mode runs without the dropout and keeps the same output scale, as ``dropout`` above
    does; the library's MHSA module passes ``dropout_p`` to SDPA in eval mode too, which would drop
    attention probabilities at evaluation time.
    """
    L, d_head = v.shape[-2], v.shape[-1]
    mult = logit_scale * d_head
    scale = (1 - p) ** 0.5 / _logarithmic_interpolation(
        alpha=1 / (1 + 4 * d_head / mult ** 2), lower=(math.log(L) / L) ** 0.5, upper=1.0)
    q, k, v = (scale_bwd(t, scale) for t in (q, k, v))
    a = _DROP(_SOFTMAX(_BMM(q * logit_scale, k.transpose(1, 2)) + mask, dim=-1), p, training)
    return scale_fwd(_BMM(a, v), scale)


def cross_entropy(logits: Tensor, target: Tensor) -> Tensor:
    """unit_scaling/functional.py:544-584 ``cross_entropy(reduction="mean", mult=1)``: grad(logits) scaled
    by V / (V-1)^1/2, sum reduction, the VALUE scaled to the mean in the forward pass only."""
    batch_size, vocab_size = logits.shape
    logits = scale_bwd(logits, vocab_size / (vocab_size - 1) ** 0.5)
    loss = _CE(logits, target, reduction="sum")
    return scale_fwd(loss, 1 / batch_size)
