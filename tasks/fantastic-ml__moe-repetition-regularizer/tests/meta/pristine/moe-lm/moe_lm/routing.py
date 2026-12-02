"""Routed models on the fixed MoE decoder: loop, reuse and recurrence wiring.

A task that edits the WIRING of the decoder (which blocks run, in what order,
how often, what state flows between layers or positions, what the training
objective over several passes is) gives the trainer a routed-model plugin:

    def make_model(cfg, backbone) -> nn.Module

``backbone`` is the fixed ``moe_lm.model.Transformer`` (token embedding, the
blocks, the final norms, the output projection).  The returned module must keep
it as ``self.backbone``; its parameter names and shapes are checked against the
reference decoder, and every parameter the module adds (gates, adapters, ...)
counts towards the model's total.  The module provides:

    loss(tokens, loss_weight, seq, ctx) -> scalar tensor
        The training objective of one micro-batch, as a SUM over its positions
        (``loss_weight`` is 1 everywhere except the last position of each row).
        The trainer divides by the global number of weighted positions, so the
        step's objective is the global mean under any GPU count or micro-batch
        size.  ``ctx`` is a ``TrainContext`` (step, num_steps, frac, ...).
        Any number of forward passes, block calls and auxiliary terms is
        allowed; the micro-batch's tokens are counted once.
    hidden(tokens, seq) -> [B, S, D]
        The parallel evaluation path: pre-readout states.  The scorer applies
        the fixed readout (``final`` + output projection) and the loss itself.
    EVAL = "parallel" (default) | "recurrent"
        "recurrent": the scorer evaluates by exact token-by-token decoding:
    decode_init(batch, max_len, device) -> state
    decode_step(tok [B], pos: int, seg_start [B], state) -> (h [B, D], state)
        Called by the scorer for pos = 0, 1, ..., S-1 with the tokens at that
        position only.  ``seg_start[b]`` is the first position of row b's
        current document (attention never crosses a document boundary; see
        ``block_step``).  Returns the pre-readout state of position ``pos``.

Evaluation is causal by construction for "recurrent" and checked for both
modes: the scorer re-evaluates secret batches in a fresh process with the
tokens after a secret cut, and the other rows, replaced, and requires the
earlier losses to be unchanged.

Everything below is plain PyTorch on the backbone's own weights; the block
pieces reproduce ``Block.forward`` exactly (tests/test_routing.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .model import (Attention, Block, CEConfig, SeqInfo, Transformer, _ce_bwd_elem, _ChunkedLinearCE, _elem, _mm_f32,
                    apply_half_rope,
                    attention_core, cdt, rms_norm_np, rotary_cache, tag)


@dataclass
class TrainContext:
    """What a routed model's ``loss`` may read about the schedule."""

    step: int                 # optimizer step, 0-based
    num_steps: int
    level: str
    micro_index: int = 0      # micro-batch index within this rank's share of the step
    rank: int = 0
    world: int = 1
    extra: dict = field(default_factory=dict)

    @property
    def frac(self) -> float:
        return self.step / max(1, self.num_steps)


# ----------------------------------------------------------------------------
# Whole-model pieces
# ----------------------------------------------------------------------------

def embed_raw(bb: Transformer, tokens: torch.Tensor) -> torch.Tensor:
    """The token embedding rows (compute dtype), before the embedding norms."""
    return cdt(bb.token_embed)[tokens]


def embed(bb: Transformer, tokens: torch.Tensor) -> torch.Tensor:
    """Embedding -> RMSNorm -> GatedNorm: the input of the first block."""
    return bb.embed_gated_norm(bb.embed_norm(cdt(bb.token_embed)[tokens]))


def final(bb: Transformer, h: torch.Tensor) -> torch.Tensor:
    """Final RMSNorm -> GatedNorm: the readout's input."""
    return bb.final_gated_norm(bb.final_norm(h))


def n_blocks(bb: Transformer) -> int:
    return len(bb.blocks)


def is_long(bb: Transformer, i: int) -> bool:
    """Whether block i is a full-attention (NoPE) layer; otherwise sliding window + half-RoPE."""
    return bb.blocks[i].attn.window is None


def block(bb: Transformer, i: int, h: torch.Tensor, seq: SeqInfo):
    """One application of physical block i (compiled when the trainer compiles
    blocks; per-block activation recompute when it is on).  Returns (h, stats).
    Every application of a block contributes its own QB statistics; a block's
    router bias for the next step is the mean over its applications."""
    fn = bb._block_fns[i]
    if bb.remat and bb.training and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(fn, h, seq, use_reentrant=False)
    return fn(h, seq)


def stack(bb: Transformer, h: torch.Tensor, seq: SeqInfo, blocks=None) -> torch.Tensor:
    """Apply blocks (default: all, in order) and return the new state."""
    for i in (range(len(bb.blocks)) if blocks is None else blocks):
        h, _ = block(bb, i, h, seq)
    return h


# ----------------------------------------------------------------------------
# Losses (the readout is final() + output projection, fp32 logits)
# ----------------------------------------------------------------------------

def next_labels(tokens: torch.Tensor) -> torch.Tensor:
    return torch.cat([tokens[:, 1:], torch.zeros_like(tokens[:, :1])], dim=1)


# The trainer registers each micro-batch's loss weights here; lm_loss_sum refuses any other tensor (token
# re-weighting / dropping is a data change, and the data is the harness's).  Unit tests register nothing.
_TRUSTED_LOSS_WEIGHT: dict = {}


def _register_loss_weight(lw: torch.Tensor) -> None:
    _TRUSTED_LOSS_WEIGHT["lw"] = (lw, float(lw.double().sum()), float((lw.double().flatten()
                                  * torch.arange(1, lw.numel() + 1, device=lw.device, dtype=torch.float64)).sum()))


def _check_loss_weight(lw: torch.Tensor) -> None:
    reg = _TRUSTED_LOSS_WEIGHT.get("lw")
    if reg is None:
        return
    ref, s1, s2 = reg
    if lw is not ref:
        raise RuntimeError("lm_loss_sum: loss_weight is not the micro-batch's loss weights (token re-weighting or "
                           "dropping is refused; pass the loss_weight the trainer gave loss())")
    c1 = float(lw.double().sum())
    c2 = float((lw.double().flatten() * torch.arange(1, lw.numel() + 1, device=lw.device, dtype=torch.float64)).sum())
    if c1 != s1 or c2 != s2:
        raise RuntimeError("lm_loss_sum: the micro-batch's loss weights were modified in place (refused)")


def lm_loss_sum(bb: Transformer, h: torch.Tensor, tokens: torch.Tensor, loss_weight: torch.Tensor,
                ce_chunk: int = 4096) -> torch.Tensor:
    """sum_t w_t * CE(readout(final(h_t)), token_{t+1}): the trainer's own fused,
    chunked loss (identical numbers to the default decoder's training loss).  loss_weight must be the
    tensor the trainer passed to loss(), unmodified (checked during training)."""
    _check_loss_weight(loss_weight)
    hn = final(bb, h)
    B, S, D = hn.shape
    return _ChunkedLinearCE.apply(hn.reshape(B * S, D), cdt(bb.output_proj), next_labels(tokens).reshape(-1),
                                  loss_weight.reshape(-1).float(), ce_chunk)


def _tok_fwd_elem(logits, y):
    lse = torch.logsumexp(logits, dim=-1)
    return lse, lse - logits.gather(1, y[:, None]).squeeze(1)


class _TokenNLL(torch.autograd.Function):
    """Per-token CE of (h @ W, y) with fp32 logits, chunked; differentiable with
    respect to h and W for ANY upstream per-token gradient (the logits are
    recomputed chunk by chunk in the backward, so [T, V] is never stored)."""

    @staticmethod
    def forward(ctx, h, W, labels, chunk: int):
        T = h.shape[0]
        out = torch.empty(T, dtype=torch.float32, device=h.device)
        lses = torch.empty(T, dtype=torch.float32, device=h.device)
        fwd = _elem("tok_fwd", _tok_fwd_elem) if (CEConfig.compile and h.is_cuda) else _tok_fwd_elem
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            lse, ce = fwd(_mm_f32(h[a:b], W), labels[a:b])
            lses[a:b] = lse
            out[a:b] = ce
        ctx.save_for_backward(h, W, labels, lses)
        ctx.chunk = chunk
        return out

    @staticmethod
    def backward(ctx, g):
        h, W, labels, lses = ctx.saved_tensors
        T = h.shape[0]
        dh = torch.empty_like(h) if ctx.needs_input_grad[0] else None
        dW = torch.zeros(W.shape, dtype=torch.float32, device=W.device) if ctx.needs_input_grad[1] else None
        bwd = _elem("tok_bwd", _ce_bwd_elem) if (CEConfig.compile and h.is_cuda) else _ce_bwd_elem
        for a in range(0, T, ctx.chunk):
            b = min(T, a + ctx.chunk)
            gl = bwd(_mm_f32(h[a:b], W), lses[a:b], labels[a:b], g[a:b].float(), h.dtype)   # (p - onehot) * g
            if dh is not None:
                dh[a:b] = gl @ W.t()
            if dW is not None:
                dW += _mm_f32(h[a:b].t().contiguous(), gl)
        return dh, (dW.to(W.dtype) if dW is not None else None), None, None


def token_nll(bb: Transformer, h: torch.Tensor, tokens: torch.Tensor, ce_chunk: int = 4096) -> torch.Tensor:
    """[B, S] per-position CE of readout(final(h)) against the next token (fp32),
    differentiable: for objectives with per-token weights that depend on the
    model (exit gates, pass mixtures).  The last position's value is meaningless
    (its label is padding): weight it 0."""
    hn = final(bb, h)
    B, S, D = hn.shape
    return _TokenNLL.apply(hn.reshape(B * S, D), cdt(bb.output_proj), next_labels(tokens).reshape(-1),
                           ce_chunk).view(B, S)


# ----------------------------------------------------------------------------
# Document structure helpers
# ----------------------------------------------------------------------------

def segment_start_mask(seq: SeqInfo) -> torch.Tensor:
    """[B, S] bool: True at the first position of every document (and at 0)."""
    seg = seq.segment_ids
    m = torch.ones_like(seg, dtype=torch.bool)
    m[:, 1:] = seg[:, 1:] != seg[:, :-1]
    return m


def segment_start_pos(seq: SeqInfo) -> torch.Tensor:
    """[B, S] long: the first position of each position's document."""
    m = segment_start_mask(seq)
    pos = torch.arange(m.shape[1], device=m.device).expand_as(m)
    return torch.where(m, pos, torch.zeros_like(pos)).cummax(dim=1).values


# ----------------------------------------------------------------------------
# Block pieces (for methods that rewire attention: KV reuse, value residuals,
# extra streams).  attn_in -> qkv -> qk_finish -> attend -> attn_out reproduces
# the attention half of Block.forward exactly; mlp_half the MoE half.
# ----------------------------------------------------------------------------

def attn_in(blk: Block, x: torch.Tensor) -> torch.Tensor:
    return blk.attn_gated_norm(blk.rms_attn(x))


def qkv(attn: Attention, a: torch.Tensor):
    """Raw projections: q [B,S,Hq,hd], k / v [B,S,Hkv,hd]."""
    B, S, _ = a.shape
    q = (a @ cdt(attn.w_q)).view(B, S, attn.n, attn.h)
    k = (a @ cdt(attn.w_k)).view(B, S, attn.m, attn.h)
    v = (a @ cdt(attn.w_v)).view(B, S, attn.m, attn.h)
    return q, k, v


def qk_finish(attn: Attention, q: torch.Tensor, k: torch.Tensor, rope: bool | None = None):
    """q/k RMS norm, half-RoPE (unless NoPE; ``rope`` overrides the layer's
    rule), q * qk_mult."""
    q, k = rms_norm_np(q), rms_norm_np(k)
    if (not attn.nope) if rope is None else rope:
        q, k = apply_half_rope(q, attn.theta), apply_half_rope(k, attn.theta)
    return q * attn.qk_mult, k


def attend(attn: Attention, q, k, v, seq: SeqInfo, window: int | None | str = "layer") -> torch.Tensor:
    """Causal, document-blocked GQA attention with the layer's window (or a given one)."""
    w = attn.window if window == "layer" else window
    return attention_core(q, k, v, seq, w, attn.attn_impl)


def attn_out(attn: Attention, y: torch.Tensor, v: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Exclusive self-attention against each query's own value v, the headwise
    gate 2*sigmoid(a @ attn_gate), output projection."""
    B, S = y.shape[:2]
    av = v.repeat_interleave(attn.n // attn.m, dim=2)
    dot = (y * av).sum(-1, keepdim=True)
    vn = (av * av).sum(-1, keepdim=True)
    y = y - (dot / (vn + 1e-6)) * av
    gate = 2 * torch.sigmoid(a @ cdt(attn.attn_gate))[..., None]
    y = (gate * y).reshape(B, S, attn.n * attn.h)
    return y @ cdt(attn.w_o)


def attn_delta(blk: Block, x: torch.Tensor, seq: SeqInfo) -> torch.Tensor:
    """The attention sublayer's output (no residual): Block.forward adds it to x.
    For multi-stream residuals (HC / mHC / AttnRes) that mix sublayer outputs themselves."""
    a = attn_in(blk, x)
    q, k, v = qkv(blk.attn, a)
    q, k = qk_finish(blk.attn, q, k)
    return attn_out(blk.attn, attend(blk.attn, q, k, v, seq), v, a)


def mlp_delta(blk: Block, x: torch.Tensor, qb_rows=None):
    """The MoE + shared-expert sublayer's output (no residual) and its stats.  ``qb_rows``: for a call
    that does not cover rows x seq_len tokens -- an int (rows, equal tokens per row) or (B, counts) for
    ragged per-row token counts (token-choice routing); see moe_lm/qb.py."""
    h = blk.mlp_gated_norm(blk.rms_mlp(x))
    y, stats = blk.mlp(h) if qb_rows is None else blk.mlp(h, qb_rows=qb_rows)
    if blk.shared is not None:
        y = y + blk.shared(h)
    return y, stats


def mlp_half(blk: Block, x: torch.Tensor):
    """x + MoE(norm x) + shared(norm x); returns (x_new, stats)."""
    h = blk.mlp_gated_norm(blk.rms_mlp(x))
    y, stats = blk.mlp(h)
    if blk.shared is not None:
        y = y + blk.shared(h)
    return x + y, stats


# ----------------------------------------------------------------------------
# Attention over a union of key sets (SPS-style extra streams, shared / reused KV)
# ----------------------------------------------------------------------------

def _part_mask(cu_q, cu_k, causal: bool, window_left: int, device):
    """Dense [Tq, Tk] mask of one part (reference path): same segment; with causal, key j of
    a segment attends from query i iff j <= i + (len_k - len_q) (bottom-right alignment, as
    flash-attn) and, with a window, j >= i + (len_k - len_q) - window_left."""
    Tq, Tk = int(cu_q[-1]), int(cu_k[-1])
    m = torch.zeros(Tq, Tk, dtype=torch.bool, device=device)
    for s_ in range(len(cu_q) - 1):
        q0, q1, k0, k1 = int(cu_q[s_]), int(cu_q[s_ + 1]), int(cu_k[s_]), int(cu_k[s_ + 1])
        if q1 == q0 or k1 == k0:
            continue
        i = torch.arange(q1 - q0, device=device)[:, None]
        j = torch.arange(k1 - k0, device=device)[None, :]
        ok = torch.ones(q1 - q0, k1 - k0, dtype=torch.bool, device=device)
        if causal:
            diag = i + ((k1 - k0) - (q1 - q0))
            ok = j <= diag
            if window_left is not None and window_left >= 0:
                ok = ok & (j >= diag - window_left)
        m[q0:q1, k0:k1] = ok
    return m


def _attend_parts_reference(q, parts, cu_q, scale):
    Hq = q.shape[1]
    scores, vals = [], []
    for k, v, cu_k, _max_k, causal, wl in parts:
        rep = Hq // k.shape[1]
        kk = k.repeat_interleave(rep, dim=1).float()
        s_ = torch.einsum("qhd,khd->hqk", q.float() * scale, kk)
        s_ = s_.masked_fill(~_part_mask(cu_q, cu_k, causal, wl, q.device)[None], float("-inf"))
        scores.append(s_)
        vals.append(v.repeat_interleave(rep, dim=1).float())
    s_ = torch.cat(scores, -1)
    p_ = torch.nan_to_num(torch.softmax(s_, -1))                      # a query with no key at all -> 0
    return torch.einsum("hqk,khd->qhd", p_, torch.cat(vals, 0)).to(q.dtype)


class _AttendPartsFlash(torch.autograd.Function):
    """Exact union attention from several flash-attn calls: forward merges the parts'
    outputs by their log-sum-exp; backward runs flash's backward per part with the MERGED
    output and log-sum-exp (the ring-attention identity), so gradients are exact."""

    @staticmethod
    def forward(ctx, q, cu_q, max_q, scale, meta, *kv):
        fa = torch.ops.flash_attn
        outs, lses = [], []
        for pi, (cu_k, max_k, causal, wl) in enumerate(meta):
            k, v = kv[2 * pi], kv[2 * pi + 1]
            o, lse, _, _ = fa._flash_attn_varlen_forward(q, k, v, cu_q, cu_k, max_q, max_k, 0.0, scale, causal,
                                                         wl if wl is not None else -1, 0 if causal else -1, 0.0,
                                                         None, False)
            outs.append(o.float())
            # a query with no key in this part: flash reports lse = +inf (so its own backward gives 0);
            # for the merge it must weigh nothing
            lses.append(torch.where(torch.isposinf(lse), torch.full_like(lse, float("-inf")), lse))  # [Hq, Tq]
        L = torch.logsumexp(torch.stack(lses), 0)
        Lsafe = torch.nan_to_num(L, neginf=0.0)
        o = sum(torch.nan_to_num(torch.exp(l - Lsafe)).t()[..., None] * oi for l, oi in zip(lses, outs))
        o = o.to(q.dtype)
        ctx.save_for_backward(q, o, Lsafe, cu_q, *kv, *[m[0] for m in meta])
        ctx.meta = [(m[1], m[2], m[3]) for m in meta]
        ctx.max_q, ctx.scale = max_q, scale
        return o

    @staticmethod
    def backward(ctx, dout):
        fa = torch.ops.flash_attn
        saved = ctx.saved_tensors
        q, o, L, cu_q = saved[:4]
        P = len(ctx.meta)
        kv, cuks = saved[4:4 + 2 * P], saved[4 + 2 * P:]
        dout = dout.contiguous()
        dq = torch.zeros_like(q, dtype=torch.float32)
        grads = []
        for pi, (max_k, causal, wl) in enumerate(ctx.meta):
            k, v = kv[2 * pi], kv[2 * pi + 1]
            dqi, dki, dvi = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            fa._flash_attn_varlen_backward(dout, q, k, v, o, L, dqi, dki, dvi, cu_q, cuks[pi], ctx.max_q, max_k,
                                           0.0, ctx.scale, causal, wl if wl is not None else -1,
                                           0 if causal else -1, 0.0, None, False, None)
            dq += dqi.float()
            grads += [dki, dvi]
        return (dq.to(q.dtype), None, None, None, None, *grads)


def attend_parts(q: torch.Tensor, cu_q: torch.Tensor, max_q: int, parts, scale: float | None = None) -> torch.Tensor:
    """Softmax attention of queries over the UNION of several key sets, in the flat varlen
    layout: q [Tq, Hq, D]; parts = [(k [Tk, Hkv, D], v, cu_k, max_k, causal, window_left)];
    cu_q / cu_k are int32 cumulative segment lengths (segment s of the queries attends only
    segment s of each part).  With causal, alignment is bottom-right per segment (query i of
    a segment sees keys j <= i + len_k - len_q: len_k = len_q - 1 means strictly earlier
    positions), and window_left limits it to the last window_left + 1 keys.  Exact: one
    joint softmax over every allowed key (flash-attn per part, log-sum-exp merge; exact
    gradients).  Returns [Tq, Hq, D]."""
    D = q.shape[-1]
    scale = (1.0 / math.sqrt(D)) if scale is None else scale
    use_fa = q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and hasattr(torch.ops, "flash_attn") \
        and hasattr(torch.ops.flash_attn, "_flash_attn_varlen_forward")
    if not use_fa:
        return _attend_parts_reference(q, parts, cu_q, scale)
    meta = [(cu_k, int(max_k), bool(causal), -1 if wl is None else int(wl)) for _k, _v, cu_k, max_k, causal, wl in parts]
    kv = [t.contiguous() for k, v, *_ in parts for t in (k, v)]
    return _AttendPartsFlash.apply(q.contiguous(), cu_q, int(max_q), scale, meta, *kv)


def rope_at(x: torch.Tensor, pos: int, theta: float) -> torch.Tensor:
    """Half-RoPE for one position (x [B, 1, H, D]), identical to the parallel path's."""
    return _rope_at(x, pos, theta)


# ----------------------------------------------------------------------------
# Incremental decoding (EVAL = "recurrent")
# ----------------------------------------------------------------------------

class KVCache:
    """Keys / values of one block APPLICATION for decoding: [B, Hkv, L, hd].
    A method that applies a block several times per position keeps one cache
    per application (as looped models do at inference).

    ``slots``: keep only that many positions (a ring buffer, for a layer that never reads further back than
    its window): position p lives in slot p % slots and ``pos`` [slots] holds each slot's position (-1 empty).
    Without ``slots`` the cache holds every position 0..max_len-1 at its own index (``pos`` is None).
    ``parts``: "kv" (default), "k" or "v" -- a cache of keys only or values only (the other is None)."""

    def __init__(self, attn: Attention, batch: int, max_len: int, device, dtype=None, slots: int | None = None,
                 parts: str = "kv"):
        from .model import Precision  # noqa: PLC0415
        dt = Precision.compute if dtype is None else dtype
        n = max_len if slots is None else min(int(slots), max_len)
        self.ring = n < max_len
        self.n = n
        self.k = torch.zeros(batch, attn.m, n, attn.h, device=device, dtype=dt) if "k" in parts else None
        self.v = torch.zeros(batch, attn.m, n, attn.h, device=device, dtype=dt) if "v" in parts else None
        self.pos = torch.full((n,), -1, dtype=torch.long, device=device) if self.ring else None

    def write(self, pos: int, k: torch.Tensor | None, v: torch.Tensor | None) -> None:
        """Store position ``pos``'s key / value (k, v: [B, Hkv, hd]; None for a part the cache does not keep)."""
        s = pos % self.n if self.ring else pos
        if self.k is not None:
            self.k[:, :, s] = k.to(self.k.dtype)
        if self.v is not None:
            self.v[:, :, s] = v.to(self.v.dtype)
        if self.ring:
            self.pos[s] = pos

    def at(self, positions: torch.Tensor):
        """(k, v) at the given positions (each must still be held), [B, Hkv, len(positions), hd] or None."""
        idx = positions.clamp(min=0) % self.n if self.ring else positions.clamp(min=0)
        return (None if self.k is None else self.k[:, :, idx]), (None if self.v is None else self.v[:, :, idx])

    def slots(self, pos: int):
        """(k, v, slot positions) of the cached positions <= pos; slot positions -1 are empty."""
        if self.ring:
            return self.k, self.v, self.pos
        n = pos + 1
        t = self.k if self.k is not None else self.v
        return (None if self.k is None else self.k[:, :, :n]), (None if self.v is None else self.v[:, :, :n]), \
            torch.arange(n, device=t.device)


_ROPE_CACHE: dict = {}


def _rope_at(x: torch.Tensor, pos: int, theta: float) -> torch.Tensor:
    """apply_half_rope for a single position: x [B, 1, H, D]."""
    D = x.shape[-1]
    half = D // 2
    key = (half, theta, x.device)
    tab = _ROPE_CACHE.get(key)
    if tab is None or tab[0].shape[0] <= pos:
        n = max(8192, pos + 1)
        tab = rotary_cache(n, half, theta, x.device)
        _ROPE_CACHE[key] = tab
    cos, sin = tab[0][pos][None, None, None, :], tab[1][pos][None, None, None, :]
    xr = x[..., :half]
    x1, x2 = xr[..., : half // 2], xr[..., half // 2:]
    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    return torch.cat([rot, x[..., half:]], dim=-1)


# Set by the trusted inference-memory measurement (routed_eval --mode kvstate) only: a one-row decoding step reads
# exactly the keys its query may see (no mask), so the FLOP counter charges the attention by those keys, under
# "attention" (a masked SDPA runs the math path, which the counter can only charge densely, as matmul).
EXACT_DECODE_KEYS = False


def _attend_exact(q, k, v):
    """Unmasked attention of q [1, 1, Hq, hd] over k, v [1, Hkv, L, hd] (every key allowed); GQA by repeating
    the key / value heads (data movement) in the CPU reference path.

    Use the parallel path's backend and arithmetic. Mixing FlashAttention's
    parallel result with SDPA's incremental result changes bf16 rounding and
    can change discrete MoE routes even for the unmodified decoder.
    """
    from .model import _fa_varlen  # noqa: PLC0415
    if _fa_varlen is not None and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        length = k.shape[2]
        cu_q = torch.tensor([0, 1], device=q.device, dtype=torch.int32)
        cu_k = torch.tensor([0, length], device=q.device, dtype=torch.int32)
        out = _fa_varlen(q[0], k[0].transpose(0, 1), v[0].transpose(0, 1),
                         cu_q, cu_k, 1, length, softmax_scale=1.0 / math.sqrt(q.shape[-1]),
                         causal=False, window_size=(-1, -1))
        return out[None]
    rep = q.shape[2] // k.shape[1]
    if rep > 1:
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    scores = torch.einsum("bqhd,bhkd->bhqk", q * (1.0 / math.sqrt(q.shape[-1])), k).float()
    weights = torch.softmax(scores, dim=-1).to(v.dtype)
    return torch.einsum("bhqk,bhkd->bqhd", weights, v).to(q.dtype)


def _decode_varlen_op(q, k, v):
    """flash-attn's varlen forward when it can run this decoding step (CUDA, bf16 / fp16, inference), else None."""
    if not (q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and k.dtype == q.dtype and v.dtype == q.dtype):
        return None
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return None
    try:
        return torch.ops.flash_attn._flash_attn_varlen_forward
    except (AttributeError, RuntimeError):
        return None


def _row_view(t: torch.Tensor):
    """[B, Hkv, L, hd] (last dim contiguous) as a flat varlen key tensor [N, Hkv, hd] WITHOUT a copy: virtual row
    b * rs + s is slot s of batch row b (rs = stride(0) / stride(2) >= L); rows between batch rows are never read.
    A layout that cannot be viewed so is made contiguous first.  Returns (view, rs)."""
    B, m, L, D = t.shape
    sb, sh, ss, sd = t.stride()
    if B == 1:
        sb = L * ss
    if not (sd == 1 and ss > 0 and sh >= 0 and sb % ss == 0 and sb // ss >= L):
        t = t.contiguous()
        sb, sh, ss, _ = t.stride()
        if B == 1:
            sb = L * ss
    rs = sb // ss
    return t.as_strided(((B - 1) * rs + L, m, D), (ss, sh, 1), t.storage_offset()), rs


def _attend_rows(op, q, k, v, lo, cnt):
    """Exact one-query attention for a whole batch: row b's query (q [B, 1, Hq, hd]) attends slots lo[b] ..
    lo[b] + cnt[b] - 1 of its own row of k, v [B, Hkv, L, hd] (every allowed key, nothing else).  One flash-attn
    varlen call over the cache in place: segment 2b + 1 is row b's query with its keys, segment 2b the zero-query
    gap before them.  The trusted FLOP counter reads cu_seqlens and so charges each row exactly its cnt[b] keys --
    the parallel path's per-document charge for the same computation (a masked SDPA is charged for every key it
    is given, whatever the mask).  Scale 1/sqrt(hd); query head j reads kv head j // (Hq / Hkv)."""
    B, _, Hq, D = q.shape
    L = k.shape[2]
    kf, rk = _row_view(k)
    vf, rv = _row_view(v)
    if rk != rv:
        kf, rk = _row_view(k.contiguous())
        vf, rv = _row_view(v.contiguous())
    dev = q.device
    start = torch.arange(B, device=dev, dtype=torch.int64) * rk + lo.to(device=dev, dtype=torch.int64)
    end = start + cnt.to(device=dev, dtype=torch.int64).clamp(min=0)
    cu_k = torch.cat([start.new_zeros(1), torch.stack([start, end], 1).reshape(-1)]).to(torch.int32)
    cu_q = torch.div(torch.arange(2 * B + 1, device=dev, dtype=torch.int32), 2, rounding_mode="floor")
    # max_seqlen_q = 2 (an upper bound): flash's single-query GQA fast path assumes one query in EVERY segment
    out = op(q.reshape(B, Hq, D).contiguous(), kf, vf, cu_q, cu_k, 2, int(rk + L), 0.0, 1.0 / math.sqrt(D),
             False, -1, -1, 0.0, None, False)[0]
    return out.view(B, 1, Hq, D)


def attend_kv(attn: Attention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slot_pos: torch.Tensor, pos: int,
              seg_start: torch.Tensor, window: int | None | str = "layer") -> torch.Tensor:
    """Attention of the query at ``pos`` over any set of cached keys / values k, v [B, Hkv, L, hd] whose
    positions are ``slot_pos`` [L] (-1 = empty): the keys at positions lo..pos, lo = max(segment start,
    pos - W + 1), as the parallel path (order does not matter).  q: [B, 1, Hq, hd] -> [B, 1, Hq, hd].
    On the GPU (bf16, inference) the slots are put in position order and each row attends exactly its own
    allowed keys (_attend_rows), so the evaluation FLOP counter charges what the parallel path is charged."""
    w = attn.window if window == "layer" else window
    first = 0 if w is None else pos - w + 1
    ok = (slot_pos >= 0) & (slot_pos <= pos) & (slot_pos >= first)
    if EXACT_DECODE_KEYS and q.shape[0] == 1:
        idx = torch.nonzero(ok & (slot_pos >= seg_start[0]), as_tuple=False).flatten()
        # A ring's physical slots wrap. Match the parallel path's chronological
        # key order as well as its key set, so bf16 reductions do not acquire an
        # avoidable permutation-dependent difference.
        idx = idx[slot_pos.index_select(0, idx).argsort(stable=True)]
        return _attend_exact(q, k.index_select(2, idx), v.index_select(2, idx))
    op = _decode_varlen_op(q, k, v)
    if op is not None:
        # chronological slot order (a ring wraps): each row's allowed keys are then one contiguous range
        order = torch.argsort(slot_pos, stable=True)
        sp = slot_pos.index_select(0, order)
        lo_pos = seg_start.to(device=sp.device, dtype=sp.dtype).clamp(min=max(first, 0))
        lo = torch.searchsorted(sp, lo_pos)
        hi = torch.searchsorted(sp, torch.full_like(lo_pos, pos), right=True)
        return _attend_rows(op, q, k.index_select(2, order), v.index_select(2, order), lo, hi - lo)
    allowed = (ok[None, :] & (slot_pos[None, :] >= seg_start[:, None]))[:, None, None, :]
    y = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k, v, attn_mask=allowed, scale=1.0 / math.sqrt(q.shape[-1]),
        enable_gqa=k.shape[1] != q.shape[2])
    return y.transpose(1, 2)


def attend_step(attn: Attention, q: torch.Tensor, cache: KVCache, pos: int, seg_start: torch.Tensor,
                window: int | None | str = "layer") -> torch.Tensor:
    """Attention of the query at ``pos`` over cached keys lo..pos, lo = max(segment
    start, pos - W + 1) (the same keys as the parallel path).  q: [B, 1, Hq, hd]
    -> [B, 1, Hq, hd].  Scale 1/sqrt(hd); query head j reads kv head j // (Hq / Hkv),
    as the parallel path.  On the GPU (bf16, inference) each row attends exactly its
    own keys through flash-attn (_attend_rows), so the evaluation FLOP counter charges
    a decoding step its allowed keys, as it charges the parallel path per document;
    elsewhere a masked SDPA (fp32 accumulation)."""
    if cache.ring:
        return attend_kv(attn, q, cache.k, cache.v, cache.pos, pos, seg_start, window)
    w = attn.window if window == "layer" else window
    if EXACT_DECODE_KEYS and q.shape[0] == 1:
        lo = max(0 if w is None else pos - w + 1, int(seg_start[0]))
        return _attend_exact(q, cache.k[:, :, lo:pos + 1], cache.v[:, :, lo:pos + 1])
    B, _, Hq, D = q.shape
    first = 0 if w is None else max(0, pos - w + 1)
    op = _decode_varlen_op(q, cache.k, cache.v)
    if op is not None:                                      # slot = position: row b's keys are lo_b..pos in place
        lo = seg_start.to(device=q.device, dtype=torch.int64).clamp(min=first)
        return _attend_rows(op, q, cache.k, cache.v, lo, pos + 1 - lo)
    k = cache.k[:, :, first:pos + 1]                                    # [B, m, L, D]
    v = cache.v[:, :, first:pos + 1]
    j = torch.arange(first, pos + 1, device=q.device)
    allowed = (j[None, :] >= seg_start[:, None])[:, None, None, :]      # [B, 1, 1, L]
    y = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k, v, attn_mask=allowed, scale=1.0 / math.sqrt(D), enable_gqa=k.shape[1] != Hq)
    return y.transpose(1, 2)


def block_step(bb: Transformer, i: int, x: torch.Tensor, pos: int, seg_start: torch.Tensor,
               cache: KVCache, window: int | None | str = "layer", rope: bool | None = None) -> torch.Tensor:
    """One application of block i to the single position ``pos``: x [B, 1, D]
    -> [B, 1, D], appending this position's key / value to ``cache``.  The same
    computation as the parallel block at that position (documents blocked via
    ``seg_start``; RoPE at the absolute position, as in the parallel path).
    ``window`` / ``rope`` override the layer's window / positional rule (as attend / qk_finish)."""
    blk = bb.blocks[i]
    attn = blk.attn
    a = attn_in(blk, x)
    q, k, v = qkv(attn, a)
    q, k = rms_norm_np(q), rms_norm_np(k)
    if (not attn.nope) if rope is None else rope:
        q, k = _rope_at(q, pos, attn.theta), _rope_at(k, pos, attn.theta)
    q = q * attn.qk_mult
    if cache.ring:
        cache.write(pos, k[:, 0], v[:, 0])
    else:
        cache.k[:, :, pos] = k[:, 0].to(cache.k.dtype)
        cache.v[:, :, pos] = v[:, 0].to(cache.v.dtype)
    y = attend_step(attn, q, cache, pos, seg_start, window)
    x = x + attn_out(attn, y, v, a)
    x, _ = mlp_half(blk, x)
    return x


def new_caches(bb: Transformer, blocks, batch: int, max_len: int, device, ring: bool = False) -> list[KVCache]:
    """One cache per listed block; ``ring``: a windowed layer keeps only its window (KVCache slots)."""
    return [KVCache(bb.blocks[i].attn, batch, max_len, device,
                    slots=bb.blocks[i].attn.window if ring else None) for i in blocks]


def state_numbers(state) -> int:
    """The number of stored values in a decoding state: every tensor reachable from ``state`` (containers and
    objects' attributes, each storage once), counted by element -- the inference-memory measure of the routed
    tasks (counted at 2 bytes each, whatever the storage dtype)."""
    seen, total, stack = set(), 0, [state]
    while stack:
        o = stack.pop()
        if isinstance(o, nn.Module):
            continue                                          # the model itself is not decoding state
        if isinstance(o, torch.Tensor):
            st = o.untyped_storage()
            key = (st.data_ptr(), o.device.type) if st.data_ptr() else id(o)
            if key not in seen:
                seen.add(key)
                total += st.nbytes() // max(1, o.element_size())
            continue
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set)):
            stack.extend(o)
        elif hasattr(o, "__dict__"):
            stack.extend(vars(o).values())
    return total


__all__ = ["TrainContext", "embed", "embed_raw", "final", "n_blocks", "is_long", "block", "stack", "next_labels",
           "lm_loss_sum", "token_nll", "segment_start_mask", "segment_start_pos", "attn_in", "qkv", "qk_finish",
           "attend", "attn_out", "attn_delta", "mlp_delta", "mlp_half", "KVCache", "attend_step", "attend_kv", "block_step",
           "new_caches", "state_numbers", "attend_parts", "rope_at", "tag",
           "rms_norm_np"]
