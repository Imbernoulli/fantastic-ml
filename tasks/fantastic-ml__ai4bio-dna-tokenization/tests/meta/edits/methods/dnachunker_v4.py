import math
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from mamba_ssm.modules.mamba_simple import Mamba
from mamba_ssm.modules.block import Block
from mamba_ssm.ops.triton.layer_norm import RMSNorm, rms_norm_fn

# ---------------------------------------------------------------------------------------------
# DNAChunker, camera-ready design (Kim et al., ICML 2026; arXiv 2601.03019v4), RECONSTRUCTED FROM
# THE PAPER. No code of this design is public: the only public code (ychuest/DNAChunker@7efdb89,
# the ``dnachunker`` arm) is the arXiv-v1 design (cross-attention dechunking, one ungated
# residual, mask protection before the first downsampling only). This arm keeps every component
# the two designs share exactly as that code has it and rebuilds the decoder from the paper.
#
# Specified by the paper (section / table of v4) and implemented as stated:
#   * encoder: 2 BiMamba blocks, router, downsampling, twice (Sec. 3.1.1, Table 7); routing
#     p = (1 - cos(W_q x_t, W_k x_{t-1})) / 2, b = 1[p >= 0.5] (Eq. 1-2);
#   * mask protection at EVERY stage (Sec. 3.1.1): a boundary immediately before and after
#     each special token, so it is a singleton chunk at stage 1, and again a singleton
#     segment at stage 2 (the special stage-1 chunk and the chunk after it are forced);
#   * decoder, per dechunking step (Sec. 3.1.3): paste each segment representation to the
#     positions it governs by cumulative boundary count (Eq. 3); bidirectional
#     probability-gated smoothing (Eq. 4); add the encoder features of that stage, ZERO for
#     every position whose segment holds a [MASK] ("masked residual gating"); 2 BiMamba
#     blocks (Table 7: Decoder Stage 1 / Stage 2); then the next step or the LM head;
#   * no residual projection and an LM head tied to the embedding (Table 7 lists neither);
#   * loss: repeat-down-weighted masked-LM cross-entropy (0.1 on repeats, Eq. 5) + 0.05 x the
#     ratio loss of both stages, target ratio 0.33 each (Eq. 6, Table 8).
#
# Where the paper is silent, the reading taken (each anchored in code the paper builds on):
#   (a) Eq. 4's "forward and backward linear recurrences gated by boundary probabilities" are
#       H-Net's EMA (goombalab/hnet@3673fe1 hnet/modules/dc.py:256,333: p clamped to
#       [1e-4, 1 - 1e-4], out_t = p_t x_t + (1 - p_t) out_{t-1}), run on the pasted sequence
#       as Eq. 3-4 state. The backward recurrence is its mirror: the gate of a step is the
#       boundary probability of the PAIR it crosses, so s_t = p_{t+1} x_t + (1 - p_{t+1}) s_{t+1}.
#       Each scan starts at its first element (gate 1), which the forward scan already has
#       through the router's p_1 = 1. Both scans are computed in closed form in float32.
#   (b) forcing a boundary changes b only; p is left as the router computed it, in the ratio
#       loss and in the smoothing gate, as the public code does where it forces boundaries
#       (hnet_twostage/modeling_hnet.py:678-679, 742-750);
#   (c) Table 7 gives each dechunker 640 = d_model learnable parameters without naming them.
#       They are read as one RMSNorm weight on the dechunker's input, the norm that closes the
#       pre-norm stack feeding it (the main network; decoder stage 1), as ``norm_f`` closes the
#       last stack -- the only d_model-sized parameter block in this codebase, and Table 7's
#       "Final normalization RMSNorm" row has the same count;
#   (d) the residual gate tests for [MASK] (the paper's "mask token"); mask protection keeps
#       the public code's set, every special token id (<= 6, [MASK] included).
# Not carried over: the stage-wise learning-rate rule sqrt(B_s/B_ref) sqrt(D_ref/D_s) and the
# paper's optimiser (lr 1.25e-4, warm-up/stable/decay). The paper does not define B_s, B_ref
# or D_ref, and the optimiser and schedule are the task's fixed pipeline for every arm.
# As in the ``dnachunker`` arm: the main network is the task's fixed backbone, width follows
# it, padded chunk rows are handled length-aware, repeat weights are the window's own.
# ---------------------------------------------------------------------------------------------

SSM_CFG = dict(d_state=16, d_conv=4, expand=2, dt_rank="auto", dt_min=0.001, dt_max=0.1,
               dt_init="random", dt_scale=1.0, dt_init_floor=1e-4, conv_bias=True, bias=False,
               use_fast_path=True)


def _rev_index(lengths, T):
    t = torch.arange(T, device=lengths.device)[None, :]
    L = lengths[:, None]
    return torch.where(t < L, L - 1 - t, t)


class BiMamba(nn.Module):
    def __init__(self, d_model, layer_idx=None, **kw):
        super().__init__()
        self.mamba_fwd = Mamba(d_model=d_model, layer_idx=layer_idx, **kw)
        self.mamba_rev = Mamba(d_model=d_model, layer_idx=layer_idx, **kw)
        self.mamba_rev.in_proj.weight = self.mamba_fwd.in_proj.weight
        self.mamba_rev.in_proj.bias = self.mamba_fwd.in_proj.bias
        self.mamba_rev.out_proj.weight = self.mamba_fwd.out_proj.weight
        self.mamba_rev.out_proj.bias = self.mamba_fwd.out_proj.bias
        self.rev_idx = None

    def forward(self, x, inference_params=None):
        out = self.mamba_fwd(x)
        if self.rev_idx is None:
            return out + self.mamba_rev(x.flip(1)).flip(1)
        g = self.rev_idx[:, :, None].expand_as(x)
        return out + torch.gather(self.mamba_rev(torch.gather(x, 1, g)), 1, g)


def make_block(d_model, idx):
    # mamba_ssm >= 2 Block (Caduceus create_block's mambav2 branch: mlp_cls=Identity)
    b = Block(d_model, partial(BiMamba, layer_idx=idx, **SSM_CFG), mlp_cls=nn.Identity,
              norm_cls=partial(RMSNorm, eps=1e-5), fused_add_norm=True, residual_in_fp32=False)
    b.layer_idx = idx
    return b


def run_blocks(blocks, x, lengths=None):
    idx = None
    if lengths is not None and bool((lengths < x.shape[1]).any()):
        idx = _rev_index(lengths, x.shape[1])
    hidden, residual = x, None
    for b in blocks:
        b.mixer.rev_idx = idx
        hidden, residual = b(hidden, residual)
        b.mixer.rev_idx = None
    return hidden, residual


class STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, g):
        return g


class RoutingModule(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)

    def forward(self, x):
        q = self.w_q(x[:, 1:])
        k = self.w_k(x[:, :-1])
        dot = (q * k).sum(-1)
        qn, kn = torch.linalg.vector_norm(q, dim=-1), torch.linalg.vector_norm(k, dim=-1)
        sim = dot / (qn * kn).clamp(min=torch.finfo(qn.dtype).eps)
        first = torch.ones(x.shape[0], 1, device=x.device, dtype=sim.dtype)  # first position: boundary
        p = torch.cat([first, 0.5 * (1 - sim)], dim=1)
        return p, STE.apply(p)


def downsample(x, boundaries):
    mask = boundaries.bool()
    B, L, D = x.shape
    lengths = mask.sum(1)
    M = int(lengths.max())
    out = torch.zeros(B, M, D, device=x.device, dtype=x.dtype)
    pad = torch.arange(M, device=x.device)[None, :] < lengths[:, None]
    out[pad] = x[mask]
    return out, lengths


def paste(z, boundaries):
    """Eq. 3: position t takes the representation of segment sum_{k<=t} b_k. Returns the pasted
    sequence and each position's segment index."""
    seg = (boundaries.long().cumsum(1) - 1).clamp(min=0)
    return torch.gather(z, 1, seg[:, :, None].expand(-1, -1, z.shape[-1])), seg


def bidirectional_gated_smoothing(x, p, lengths=None):
    """Eq. 4: the mean of a forward and a backward linear recurrence over the pasted sequence
    ``x`` (B, L, D), gated by the boundary probabilities ``p`` (B, L):

        forward   f_t = p_t x_t + (1 - p_t) f_{t-1},          f_1 = x_1   (p_1 = 1)
        backward  r_t = p_{t+1} x_t + (1 - p_{t+1}) r_{t+1},  r_n = x_n   (n = the row's length)

    in closed form: with c_t = sum_{1<j<=t} log(1 - p_j), the weight of x_k in f_t (k <= t) is
    exp(c_t - c_k) p_k and in r_t (k >= t) exp(c_k - c_t) p_{k+1}. ``lengths`` (B,) marks
    right-padded rows; padding never reaches a real position. c is accumulated in float64 and
    split into a coarse part (exact in float32) and a remainder, so c_t - c_k keeps float32
    accuracy at any sequence length."""
    L = x.shape[1]
    idx = torch.arange(L, device=x.device)
    pc = p.float().clamp(1e-4, 1.0 - 1e-4)
    one = torch.ones_like(pc[:, :1])
    c = torch.cat([torch.zeros_like(one), torch.log1p(-pc[:, 1:])], dim=1).double().cumsum(1)
    coarse = (c.detach() / 16.0).round() * 16.0
    fine, coarse = (c - coarse).float(), coarse.float()
    gap = (coarse[:, :, None] - coarse[:, None, :]) + (fine[:, :, None] - fine[:, None, :])
    decay = torch.exp(-gap.abs())                                       # (B, L, L)
    gate_f = torch.cat([one, pc[:, 1:]], dim=1)
    gate_r = torch.cat([pc[:, 1:], one], dim=1)
    if lengths is not None:
        gate_r = gate_r.scatter(1, (lengths - 1).clamp(min=0)[:, None], 1.0)
        keep = (idx[None, :] < lengths[:, None]).to(pc.dtype)
        gate_f, gate_r = gate_f * keep, gate_r * keep
    before = (idx[None, :] <= idx[:, None])[None]                       # k <= t
    w = torch.where(before, gate_f[:, None, :], gate_r[:, None, :]) * decay
    xf = x.float()
    with torch.autocast(device_type=x.device.type, enabled=False):      # keep the product in float32
        out = torch.bmm(w, xf) + gate_r[:, :, None] * xf                # + the backward term at k = t
    return (0.5 * out).to(x.dtype)


def in_marked_segment(flag, seg, n):
    """(B, L) bool: does the segment a position belongs to hold a flagged position?"""
    hit = torch.zeros(flag.shape[0], n, device=flag.device, dtype=torch.float32)
    hit = hit.scatter_add(1, seg, flag.float())
    return hit.gather(1, seg) > 0


class Tokenizer(nn.Module):
    VOCAB, MASK, PAD, OFFSET = 12, 3, 4, 7
    N_ENC1, N_ENC2, N_DEC1, N_DEC2 = 2, 2, 2, 2
    TARGET1, TARGET2 = 0.33, 0.33
    RATIO_WEIGHT = 0.05

    def __init__(self, d_model: int):
        super().__init__()
        d = d_model
        self.embed = nn.Embedding(16, d)
        self.enc1 = nn.ModuleList([make_block(d, i) for i in range(self.N_ENC1)])
        self.enc2 = nn.ModuleList([make_block(d, self.N_ENC1 + i) for i in range(self.N_ENC2)])
        self.dec1 = nn.ModuleList([make_block(d, 100 + i) for i in range(self.N_DEC1)])
        self.dec2 = nn.ModuleList([make_block(d, 100 + self.N_DEC1 + i) for i in range(self.N_DEC2)])
        self.route1, self.route2 = RoutingModule(d), RoutingModule(d)
        self.dechunk1_norm = RMSNorm(d, eps=1e-5)
        self.dechunk2_norm = RMSNorm(d, eps=1e-5)
        self.norm_f = RMSNorm(d, eps=1e-5)
        self.mlm_probability = 0.15
        self.repeat_penalty = 0.1
        # as the public code: rescale by the WHOLE model's depth (enc + main + dec layers)
        self._init(n_layer=self.N_ENC1 + self.N_ENC2 + self.N_DEC1 + self.N_DEC2 + 8)

    def _init(self, n_layer):
        # HNetPreTrainedModel._init_weights: zero Linear biases, normal(0.02) embeddings,
        # out_proj / fc2 kaiming-uniform / sqrt(n_layer).
        for m in self.modules():
            if isinstance(m, nn.Linear) and m.bias is not None and not getattr(m.bias, "_no_reinit", False):
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight"):
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_layer)

    def fit(self, corpus) -> None:
        return None

    def cpu_encode(self, nuc, lengths):
        return {}

    def _forward(self, ids, backbone):
        special = ids <= 6
        masked = ids == self.MASK

        # ---- encoder stage 1 (nucleotides -> stage-1 chunks), mask-protected
        x = self.embed(ids)
        h1, _ = run_blocks(self.enc1, x)
        p1, b1 = self.route1(h1)
        forced = torch.zeros_like(special)
        forced[:, 1:] |= special[:, :-1]   # boundary right after a special token
        forced |= special                   # boundary at the special token itself
        b1 = torch.where(forced, torch.ones_like(b1), b1)
        x1, len1 = downsample(h1, b1)
        valid1 = torch.arange(x1.shape[1], device=ids.device)[None, :] < len1[:, None]
        flags1, _ = downsample(torch.stack([special, masked], dim=-1).to(h1.dtype), b1)
        special1 = (flags1[..., 0] > 0.5) & valid1   # stage-1 chunks that are a special token
        masked1 = (flags1[..., 1] > 0.5) & valid1    # ... that are a [MASK]

        # ---- encoder stage 2 (stage-1 chunks -> stage-2 chunks), mask-protected
        h2, _ = run_blocks(self.enc2, x1, len1)
        p2, b2 = self.route2(h2)
        forced2 = special1.clone()
        forced2[:, 1:] |= special1[:, :-1]
        b2 = torch.where(forced2, torch.ones_like(b2), b2) * valid1
        x2, len2 = downsample(h2, b2)

        # ---- main network
        z = backbone(x2, len2)

        # ---- dechunking step 1: stage-2 chunks -> stage-1 chunks
        z = self.dechunk1_norm(z)
        z, seg2 = paste(z, b2)
        z = bidirectional_gated_smoothing(z, p2, len1)
        open2 = ~in_marked_segment(masked1, seg2, x2.shape[1])
        hidden, residual = run_blocks(self.dec1, z + h2 * open2[:, :, None].to(h2.dtype), len1)
        z = rms_norm_fn(hidden, self.dechunk2_norm.weight, self.dechunk2_norm.bias,
                        eps=self.dechunk2_norm.eps, residual=residual, prenorm=False,
                        residual_in_fp32=False)

        # ---- dechunking step 2: stage-1 chunks -> nucleotides
        z, seg1 = paste(z, b1)
        z = bidirectional_gated_smoothing(z, p1)
        open1 = ~in_marked_segment(masked, seg1, x1.shape[1])
        hidden, residual = run_blocks(self.dec2, z + h1 * open1[:, :, None].to(h1.dtype))
        out = rms_norm_fn(hidden, self.norm_f.weight, self.norm_f.bias, eps=self.norm_f.eps,
                          residual=residual, prenorm=False, residual_in_fp32=False)

        def ratio(b, p, target, valid=None):
            if valid is None:
                f, G = b.sum(1) / b.shape[1], p.mean(1)
            else:
                n = valid.sum(1).clamp(min=1)
                f, G = (b * valid).sum(1) / n, (p * valid).sum(1) / n
            N = 1.0 / target
            return ((N / (N - 1)) * ((N - 1) * f * G + (1 - f) * (1 - G))).mean()

        rl = ratio(b1, p1, self.TARGET1) + ratio(b2, p2, self.TARGET2, valid1.float())
        L = ids.shape[1]
        stats = {"ratio_loss": rl.detach(), "s1_frac": len1.float().mean() / L,
                 "s2_frac": len2.float().mean() / L}
        return out, rl, stats

    def pretrain_loss(self, nuc, extra, backbone):
        ids = nuc + self.OFFSET
        target = ids.clone()
        masked = torch.rand(ids.shape, device=ids.device) < self.mlm_probability
        target[~masked] = self.PAD
        inp = ids.clone()
        replaced = (torch.rand(ids.shape, device=ids.device) < 0.8) & masked
        inp[replaced] = self.MASK
        rand = (torch.rand(ids.shape, device=ids.device) < 0.5) & masked & ~replaced
        inp[rand] = torch.randint(self.VOCAB, ids.shape, device=ids.device)[rand]
        h, rl, stats = self._forward(inp, backbone)
        logits = F.linear(h, self.embed.weight).float()
        rep = extra.get("repeat") if isinstance(extra, dict) else None
        if rep is None:  # no repeat track (never the case in pretraining): plain masked-LM CE
            mlm = F.cross_entropy(logits.view(-1, logits.shape[-1]), target.view(-1), ignore_index=self.PAD)
        else:
            y = target.view(-1)
            ce = F.cross_entropy(logits.view(-1, logits.shape[-1]), y, ignore_index=self.PAD, reduction="none")
            w = torch.where(rep.reshape(-1) > 0, self.repeat_penalty, 1.0).float()
            w = torch.where(y == self.PAD, torch.zeros_like(w), w)
            mlm = (ce * (w / w.sum().clamp_min(1e-12))).sum()
            stats["repeat_frac"] = (rep.float().mean()).detach()
        stats["mlm"] = mlm.detach()
        return mlm + self.RATIO_WEIGHT * rl, stats

    def nucleotide_states(self, nuc, extra, backbone):
        h, _, _ = self._forward(nuc + self.OFFSET, backbone)
        return h
