"""Fixed Transformer backbone of the DNA-tokenization task (read-only).

The second fixed backbone. A bidirectional pre-LayerNorm Transformer encoder in the
Nucleotide Transformer v2 layout (Dalla-Torre et al., Nature Methods 2025), ported from the
released NTv2 model code (HF
InstaDeepAI/nucleotide-transformer-v2-50m-multi-species@81b29e57 ``modeling_esm.py`` +
``config.json``):

* ``EsmLayer`` / ``EsmAttention``: pre-LayerNorm self-attention (q, k, v, o with biases), the
  query scaled by head_dim^-0.5, rotary position embeddings on q and k (``RotaryEmbedding``,
  base 10000, rotate-half), residual;
* ``EsmIntermediate`` / ``EsmOutput``: pre-LayerNorm gated FFN, SiLU(x1) * x2 with one
  bias-free d -> 2 * intermediate projection and a bias-free intermediate -> d projection
  (``add_bias_fnn = false``), residual;
* ``EsmEncoder.emb_layer_norm_after``: a final LayerNorm; no embedding LayerNorm
  (``emb_layer_norm_before = false``), no dropout, ``layer_norm_eps = 1e-12``;
* ``_init_weights``: Linear weights N(0, 0.02), zero biases, LayerNorm weight 1 / bias 0.

Scaled to the task's width and depth, keeping NTv2's head size (32) and FFN ratio (4):
d_model 256, 8 layers, 8 heads, intermediate 1024 (NTv2-50M: 512, 12 layers, 16 heads,
2048). Attention is torch ``scaled_dot_product_attention``; with ``lengths`` given, padded
keys are excluded, so right-padding never reaches a real position. Interface identical to
the Mamba backbone: (B, T, 256) embeddings -> (B, T, 256).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

D_MODEL = 256
N_LAYER = 8
N_HEAD = 8
HEAD_DIM = D_MODEL // N_HEAD
INTERMEDIATE = 4 * D_MODEL
NORM_EPS = 1e-12
ROPE_BASE = 10000.0


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class _Rotary(nn.Module):
    """NTv2/ESM ``RotaryEmbedding``: cos/sin of position x inv_freq, duplicated halves."""

    def __init__(self, dim: int):
        super().__init__()
        inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache = (None, None, None)

    def cos_sin(self, T: int, device, dtype):
        n, cos, sin = self._cache
        if n != T or cos is None or cos.device != device:
            t = torch.arange(T, device=device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos()[None, None], emb.sin()[None, None]
            self._cache = (T, cos, sin)
        return cos.to(dtype), sin.to(dtype)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(D_MODEL, eps=NORM_EPS)
        self.query = nn.Linear(D_MODEL, D_MODEL)
        self.key = nn.Linear(D_MODEL, D_MODEL)
        self.value = nn.Linear(D_MODEL, D_MODEL)
        self.out = nn.Linear(D_MODEL, D_MODEL)
        self.ffn_norm = nn.LayerNorm(D_MODEL, eps=NORM_EPS)
        self.ffn_in = nn.Linear(D_MODEL, 2 * INTERMEDIATE, bias=False)
        self.ffn_out = nn.Linear(INTERMEDIATE, D_MODEL, bias=False)

    def forward(self, x, cos, sin, mask):
        B, T, _ = x.shape
        h = self.attn_norm(x)

        def heads(t):
            return t.view(B, T, N_HEAD, HEAD_DIM).transpose(1, 2)

        q, k, v = heads(self.query(h)), heads(self.key(h)), heads(self.value(h))
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # scale = head_dim^-0.5
        x = x + self.out(a.transpose(1, 2).reshape(B, T, D_MODEL))
        h = self.ffn_in(self.ffn_norm(x))
        x1, x2 = h.chunk(2, dim=-1)
        return x + self.ffn_out(F.silu(x1) * x2)


class Backbone(nn.Module):
    """Fixed bidirectional Transformer backbone: (B, T, D_MODEL) embeddings -> (B, T, D_MODEL)."""

    d_model = D_MODEL
    n_layer = N_LAYER
    kind = "transformer"

    def __init__(self):
        super().__init__()
        self.rotary = _Rotary(HEAD_DIM)
        self.layers = nn.ModuleList([_Layer() for _ in range(N_LAYER)])
        self.norm_f = nn.LayerNorm(D_MODEL, eps=NORM_EPS)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, T, D_MODEL) token embeddings; lengths: (B,) valid tokens per row (right-padded)
        or None when every row is full. Returns (B, T, D_MODEL); padded positions are garbage
        and must be ignored by the caller."""
        if x.dim() != 3 or x.shape[-1] != D_MODEL:
            raise ValueError(f"backbone expects (B, T, {D_MODEL}) embeddings, got {tuple(x.shape)}")
        B, T, _ = x.shape
        mask = None
        if lengths is not None:
            lengths = lengths.to(device=x.device, dtype=torch.long).clamp(min=1, max=T)
            if bool((lengths < T).any()):
                mask = (torch.arange(T, device=x.device)[None, :] < lengths[:, None])[:, None, None, :]
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
        else:
            dtype = x.dtype
        cos, sin = self.rotary.cos_sin(T, x.device, dtype)
        h = x
        for layer in self.layers:
            h = layer(h, cos, sin, mask)
        return self.norm_f(h)


def backbone_flops_per_token(T: int = 2048) -> float:
    """Analytic forward FLOPs per token (multiply-add = 2 FLOPs) at sequence length T: q/k/v/o
    projections, attention scores + weighted sum, gated FFN. Used only to report compute."""
    d, I = D_MODEL, INTERMEDIATE
    per_layer = 2 * 4 * d * d + 2 * 2 * T * d + 2 * d * 2 * I + 2 * I * d
    return float(N_LAYER * per_layer)
