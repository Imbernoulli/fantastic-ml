"""Fixed sequence-model backbone of the DNA-tokenization task (read-only).

A Caduceus-PH style bidirectional Mamba stack (Schiff et al., ICML 2024), ported from
kuleshov-group/caduceus@0060a6d8 ``caduceus/modeling_caduceus.py``:

* ``BiMambaWrapper`` (lines 84-139): a forward Mamba and a reverse Mamba whose in/out
  projections are weight-tied, outputs added ("add" strategy);
* ``create_block`` (lines 31-81): mamba_ssm ``Block`` with an RMSNorm and fused add+norm,
  no MLP (mlp_cls=Identity);
* ``CaduceusMixerModel`` (lines 205-277): n_layer blocks then a final RMSNorm;
* ``_init_weights`` (lines 304-341): zero Linear biases, out_proj re-initialised with
  kaiming-uniform / sqrt(n_layer).

Two differences from upstream, neither of which changes the network on unpadded input:

1. It takes token EMBEDDINGS (the tokenizer owns the embedding table), not token ids --
   upstream's ``inputs_embeds`` path.
2. It is length-aware: given ``lengths`` (B,), the reverse Mamba reads each row reversed
   WITHIN its valid length, so right-padding never reaches a real position in either
   direction. With every row at full length this is exactly upstream's ``flip(dims=(1,))``.
   Upstream pads BPE batches and lets the reverse scan start on pads; this removes that
   artefact so variable-length token sequences are treated exactly.

The backbone is the same object in every arm. Its width and depth are fixed by the task.
"""
from __future__ import annotations

import inspect
import math
from functools import partial
from typing import Optional

import torch
from torch import nn
from mamba_ssm.modules.mamba_simple import Mamba
from mamba_ssm.modules.block import Block
from mamba_ssm.ops.triton.layer_norm import RMSNorm, rms_norm_fn

D_MODEL = 256
N_LAYER = 8
SSM_CFG = dict(d_state=16, d_conv=4, expand=2, dt_rank="auto", dt_min=0.001, dt_max=0.1,
               dt_init="random", dt_scale=1.0, dt_init_floor=1e-4, conv_bias=True, bias=False,
               use_fast_path=True)
NORM_EPS = 1e-5


def reverse_index(lengths: torch.Tensor, T: int) -> torch.Tensor:
    """(B, T) gather index that reverses each row within its first ``lengths[b]`` positions
    and leaves the padded tail in place."""
    t = torch.arange(T, device=lengths.device)[None, :]
    L = lengths[:, None]
    return torch.where(t < L, L - 1 - t, t)


class BiMambaWrapper(nn.Module):
    """Caduceus BiMambaWrapper (bidirectional_strategy='add', weight-tied), length-aware."""

    def __init__(self, d_model: int, layer_idx: Optional[int] = None, **mamba_kwargs):
        super().__init__()
        self.mamba_fwd = Mamba(d_model=d_model, layer_idx=layer_idx, **mamba_kwargs)
        self.mamba_rev = Mamba(d_model=d_model, layer_idx=layer_idx, **mamba_kwargs)
        # Tie in and out projections (where most of the parameter count lies), as upstream.
        self.mamba_rev.in_proj.weight = self.mamba_fwd.in_proj.weight
        self.mamba_rev.in_proj.bias = self.mamba_fwd.in_proj.bias
        self.mamba_rev.out_proj.weight = self.mamba_fwd.out_proj.weight
        self.mamba_rev.out_proj.bias = self.mamba_fwd.out_proj.bias
        self._rev_idx: Optional[torch.Tensor] = None  # set per forward by the Backbone

    def forward(self, hidden_states, inference_params=None):
        out = self.mamba_fwd(hidden_states, inference_params=inference_params)
        idx = self._rev_idx
        if idx is None:
            out_rev = self.mamba_rev(hidden_states.flip(dims=(1,))).flip(dims=(1,))
        else:
            g = idx[:, :, None].expand_as(hidden_states)
            out_rev = self.mamba_rev(torch.gather(hidden_states, 1, g))
            out_rev = torch.gather(out_rev, 1, g)  # the index is an involution
        return out + out_rev


def _create_block(d_model, layer_idx):
    mixer_cls = partial(BiMambaWrapper, layer_idx=layer_idx, **SSM_CFG)
    norm_cls = partial(RMSNorm, eps=NORM_EPS)
    kw = dict(norm_cls=norm_cls, fused_add_norm=True, residual_in_fp32=False)
    if "mlp_cls" in inspect.signature(Block.__init__).parameters:
        kw["mlp_cls"] = nn.Identity
    block = Block(d_model, mixer_cls, **kw)
    block.layer_idx = layer_idx
    return block


class Backbone(nn.Module):
    """Fixed bidirectional Mamba backbone: (B, T, D_MODEL) embeddings -> (B, T, D_MODEL)."""

    d_model = D_MODEL
    n_layer = N_LAYER

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_create_block(D_MODEL, i) for i in range(N_LAYER)])
        self.norm_f = RMSNorm(D_MODEL, eps=NORM_EPS)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module, n_layer=N_LAYER):
        if isinstance(module, nn.Linear) and module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
        if isinstance(module, Mamba):
            # rescale_prenorm_residual (n_residuals_per_layer=1)
            nn.init.kaiming_uniform_(module.out_proj.weight, a=math.sqrt(5))
            with torch.no_grad():
                module.out_proj.weight /= math.sqrt(n_layer)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, T, D_MODEL) token embeddings; lengths: (B,) valid tokens per row (right-padded)
        or None when every row is full. Returns (B, T, D_MODEL); padded positions are garbage
        and must be ignored by the caller."""
        if x.dim() != 3 or x.shape[-1] != D_MODEL:
            raise ValueError(f"backbone expects (B, T, {D_MODEL}) embeddings, got {tuple(x.shape)}")
        B, T, _ = x.shape
        idx = None
        if lengths is not None:
            lengths = lengths.to(device=x.device, dtype=torch.long).clamp(min=0, max=T)
            if bool((lengths < T).any()):
                idx = reverse_index(lengths, T)
        for layer in self.layers:
            layer.mixer._rev_idx = idx
        hidden, residual = x, None
        for layer in self.layers:
            hidden, residual = layer(hidden, residual)
        for layer in self.layers:
            layer.mixer._rev_idx = None
        return rms_norm_fn(hidden, self.norm_f.weight, self.norm_f.bias, eps=self.norm_f.eps,
                           residual=residual, prenorm=False, residual_in_fp32=False)


def backbone_flops_per_token() -> float:
    """Analytic forward FLOPs per token (multiply-add = 2 FLOPs) of the fixed backbone.

    Per Mamba direction: in_proj d->2E, depthwise conv (k=4) on E, x_proj E->(R+2N),
    dt_proj R->E, selective scan ~9*E*N, gating/skip ~5*E, out_proj E->d; in/out projections
    are shared between directions but are APPLIED twice. Used only to report compute.
    """
    d, N, k = D_MODEL, SSM_CFG["d_state"], SSM_CFG["d_conv"]
    E = SSM_CFG["expand"] * d
    R = math.ceil(d / 16)
    per_dir = 2 * d * 2 * E + 2 * k * E + 2 * E * (R + 2 * N) + 2 * R * E + 9 * E * N + 5 * E + 2 * E * d
    return float(N_LAYER * 2 * per_dir)
