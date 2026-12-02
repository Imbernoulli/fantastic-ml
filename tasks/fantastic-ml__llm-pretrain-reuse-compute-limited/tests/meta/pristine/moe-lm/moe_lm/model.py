"""The fixed MoE decoder (PyTorch).

Conventions
  * Weights are stored as ``x @ w`` with w of shape [in, out]; routed experts
    are stacked [E, in, out].
  * Mixed precision: fp32 master weights, every parameter cast to bf16 where it
    is used (``cdt``), fp32 statistics for q/k and RMS norms, RoPE angles, the
    router logits / top-k / QB statistics and the cross-entropy logits.
  * ``router_bias`` is a buffer, not a parameter: the trainer sets it from the
    previous step's QB statistics before every step, and it enters the routing
    decision behind stop-gradient.

Hook points (plugins, see train.py):
  * ``mixer_factory(layer_idx, cfg) -> nn.Module`` builds a layer's token mixer;
    forward(x [B,S,D], seq: SeqInfo) -> [B,S,D].  Default: Attention with the
    3:1 sliding-window : full rule.
  * ``moe_factory(layer_idx, cfg) -> nn.Module`` builds the routed-expert MLP;
    forward(x [B,S,D]) -> (y [B,S,D], stats dict).  Default: RoutedMoE.
  * ``block_schedule``: the physical block applied at each depth position.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MoEConfig

try:  # flash-attn 2 (window + GQA + varlen); the reference path is used without it
    from flash_attn import flash_attn_varlen_func as _fa_varlen
except Exception:  # noqa: BLE001
    _fa_varlen = None


# ----------------------------------------------------------------------------
# Precision helpers
# ----------------------------------------------------------------------------

class Precision:
    """Process-wide compute dtype: bf16 for training, fp32 for parity tests."""

    compute = torch.bfloat16


def cdt(p: torch.Tensor) -> torch.Tensor:
    """mp.cast_to_compute for one parameter."""
    return p.to(Precision.compute)


def trunc_normal_(w: torch.Tensor, std: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """std * truncated normal on [-3, 3]."""
    with torch.no_grad():
        nn.init.trunc_normal_(w, mean=0.0, std=1.0, a=-3.0, b=3.0, generator=generator)
        w.mul_(std)
    return w


def tag(p: nn.Parameter, kind: str) -> nn.Parameter:
    """Attach the parameter kind used to form the optimizer groups
    (see optim.param_groups)."""
    p._param_kind = kind
    return p


# ----------------------------------------------------------------------------
# Sequence / document structure
# ----------------------------------------------------------------------------

@dataclass
class SeqInfo:
    """Document structure of a [B, S] token batch.

    Attention is blocked across documents: segment_ids = cumsum(roll(tokens,
    1) == eos), so a new segment starts right after each EOS token.  RoPE
    positions stay the absolute positions 0..S-1 of the packed sequence."""

    batch: int
    seq_len: int
    segment_ids: torch.Tensor          # [B, S] int32
    cu_seqlens: torch.Tensor           # [n_segments + 1] int32, over the flattened B*S tokens
    max_seqlen: int

    @staticmethod
    def from_tokens(tokens: torch.Tensor, eos_id: int | None) -> "SeqInfo":
        B, S = tokens.shape
        if eos_id is None:
            seg = torch.zeros(B, S, dtype=torch.int32, device=tokens.device)
        else:
            prev_eos = torch.zeros_like(tokens, dtype=torch.bool)
            prev_eos[:, 1:] = tokens[:, :-1] == eos_id
            seg = torch.cumsum(prev_eos.to(torch.int32), dim=1).to(torch.int32)
        starts = torch.ones(B, S, dtype=torch.bool, device=tokens.device)
        starts[:, 1:] = seg[:, 1:] != seg[:, :-1]
        flat_starts = torch.nonzero(starts.reshape(-1), as_tuple=False).flatten().to(torch.int32)
        cu = torch.cat([flat_starts, torch.tensor([B * S], dtype=torch.int32, device=tokens.device)])
        # max_seqlen only sizes flash-attn's grid; the row length S is a valid
        # bound and, being constant, does not make torch.compile re-specialise
        # every batch (the true maximum differs per batch).
        try:  # the number of documents varies per batch: never specialise compiled code on it
            torch._dynamo.mark_dynamic(cu, 0)
        except Exception:  # noqa: BLE001
            pass
        return SeqInfo(batch=B, seq_len=S, segment_ids=seg, cu_seqlens=cu, max_seqlen=S)


# ----------------------------------------------------------------------------
# Attention primitives
# ----------------------------------------------------------------------------

def rms_norm_np(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Non-parametric RMS norm, fp32 statistics, cast back."""
    var = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype)


def rotary_cache(seq_len: int, rot_dim: int, theta: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin tables for rotary embedding over rot_dim dimensions."""
    half = rot_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    ang = torch.arange(seq_len, dtype=torch.float32, device=device)[:, None] * inv_freq[None, :]
    return ang.cos(), ang.sin()


def apply_half_rope(x: torch.Tensor, theta: float) -> torch.Tensor:
    """Half-RoPE: rotate only head_dim[:half] with
    apply_rotary_embedding(head_dim=half) in split-halves form; head_dim[half:]
    passes through.  x: [B, S, H, D]."""
    B, S, H, D = x.shape
    half = D // 2
    cos, sin = rotary_cache(S, half, theta, x.device)
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    xr = x[..., :half]
    x1, x2 = xr[..., : half // 2], xr[..., half // 2:]
    # computed in fp32, cast back after the concat
    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    return torch.cat([rot, x[..., half:]], dim=-1)


def attention_core(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seq: SeqInfo,
                   window: int | None, impl: str = "auto") -> torch.Tensor:
    """Causal GQA attention, softmax scale 1/sqrt(head_dim), segment-blocked,
    optional sliding window W (keys q-W+1..q).
    q: [B,S,Hq,D], k/v: [B,S,Hkv,D] -> [B,S,Hq,D]."""
    B, S, Hq, D = q.shape
    use_fa = (impl in ("auto", "flash") and _fa_varlen is not None and q.is_cuda
              and q.dtype in (torch.bfloat16, torch.float16))
    if impl == "flash" and not use_fa:
        raise RuntimeError("flash attention requested but unavailable")
    if use_fa:
        win = (-1, -1) if window is None else (window - 1, 0)
        o = _fa_varlen(q.reshape(B * S, Hq, D), k.reshape(B * S, k.shape[2], D), v.reshape(B * S, v.shape[2], D),
                       seq.cu_seqlens, seq.cu_seqlens, seq.max_seqlen, seq.max_seqlen,
                       softmax_scale=1.0 / math.sqrt(D), causal=True, window_size=win)
        return o.view(B, S, Hq, D)
    return reference_attention(q, k, v, seq, window)


def reference_attention(q, k, v, seq: SeqInfo, window: int | None) -> torch.Tensor:
    """Reference attention: explicit mask, fp32 logits / softmax."""
    B, S, Hq, D = q.shape
    rep = Hq // k.shape[2]
    # align_kv_heads: query head j uses kv head j // rep
    k = k.repeat_interleave(rep, dim=2)
    v = v.repeat_interleave(rep, dim=2)
    i = torch.arange(S, device=q.device)[:, None]
    j = torch.arange(S, device=q.device)[None, :]
    allowed = j <= i
    if window is not None:
        allowed = allowed & (j >= i - (window - 1))
    seg = seq.segment_ids
    allowed = allowed[None] & (seg[:, :, None] == seg[:, None, :])          # [B,S,S]
    scores = torch.einsum("bqhd,bkhd->bhqk", q * (1.0 / math.sqrt(D)), k).float()
    scores = scores.masked_fill(~allowed[:, None], -1e9)
    w = torch.softmax(scores, dim=-1).to(v.dtype)
    return torch.einsum("bhqk,bkhd->bqhd", w, v).to(v.dtype)


# ----------------------------------------------------------------------------
# Modules
# ----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """RMSNorm (weight ones, eps=layer_norm_eps)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = tag(nn.Parameter(torch.ones(dim)), "norm_gain")
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * cdt(self.weight)).to(dtype)


class GatedNorm(nn.Module):
    """GatedNorm: x * sigmoid(silu(x @ w_down) @ w_up), rank 128."""

    def __init__(self, dim: int, rank: int, std: float):
        super().__init__()
        self.w_down = tag(nn.Parameter(trunc_normal_(torch.empty(dim, rank), std)), "gated_norm")
        self.w_up = tag(nn.Parameter(trunc_normal_(torch.empty(rank, dim), std)), "gated_norm")

    def forward(self, x):
        g = F.silu(x @ cdt(self.w_down))
        g = torch.sigmoid(g @ cdt(self.w_up))
        return x * g.to(x.dtype)


class Attention(nn.Module):
    """Causal self-attention block.

    q/k/v projections, non-parametric RMS norm on q and k, half-RoPE unless
    ``nope`` (full-attention layers), q * qk_mult, causal
    attention (full or sliding window), Exclusive Self-Attention (subtract the
    component of each head's output along its value vector), a headwise gate
    2*sigmoid(x @ attn_gate), output projection."""

    def __init__(self, cfg: MoEConfig, window: int | None, nope: bool, attn_impl: str = "auto"):
        super().__init__()
        d, n, m, h = cfg.hidden_dim, cfg.num_heads, cfg.num_kv_heads, cfg.inferred_head_dim
        std = cfg.initializer_std
        self.n, self.m, self.h = n, m, h
        self.window, self.nope, self.qk_mult, self.theta = window, nope, cfg.qk_mult, cfg.rope_theta
        self.attn_impl = attn_impl
        self.w_q = tag(nn.Parameter(trunc_normal_(torch.empty(d, n * h), std)), "attn_matrix")
        self.w_k = tag(nn.Parameter(trunc_normal_(torch.empty(d, m * h), std)), "attn_matrix")
        self.w_v = tag(nn.Parameter(trunc_normal_(torch.empty(d, m * h), std)), "attn_matrix")
        self.w_o = tag(nn.Parameter(trunc_normal_(torch.empty(n * h, d), std)), "attn_matrix")
        self.attn_gate = tag(nn.Parameter(torch.zeros(d, n)), "attn_gate")

    def forward(self, x: torch.Tensor, seq: SeqInfo) -> torch.Tensor:
        B, S, _ = x.shape
        h = self.h
        q = (x @ cdt(self.w_q)).view(B, S, self.n, h)
        k = (x @ cdt(self.w_k)).view(B, S, self.m, h)
        v = (x @ cdt(self.w_v)).view(B, S, self.m, h)
        q, k = rms_norm_np(q), rms_norm_np(k)
        if not self.nope:
            q, k = apply_half_rope(q, self.theta), apply_half_rope(k, self.theta)
        q = q * self.qk_mult
        y = attention_core(q, k, v, seq, self.window, self.attn_impl)
        av = v.repeat_interleave(self.n // self.m, dim=2)                 # align_kv_heads
        dot = (y * av).sum(-1, keepdim=True)
        vn = (av * av).sum(-1, keepdim=True)
        y = y - (dot / (vn + 1e-6)) * av
        gate = 2 * torch.sigmoid(x @ cdt(self.attn_gate))[..., None]
        y = (gate * y).reshape(B, S, self.n * h)
        return y @ cdt(self.w_o)


class DenseMLP(nn.Module):
    """Shared expert: SwiGLU, silu(x Wg) * (x Wu) Wd."""

    def __init__(self, d: int, inter: int, std: float):
        super().__init__()
        self.w_gate = tag(nn.Parameter(trunc_normal_(torch.empty(d, inter), std)), "shared_matrix")
        self.w_up = tag(nn.Parameter(trunc_normal_(torch.empty(d, inter), std)), "shared_matrix")
        self.w_down = tag(nn.Parameter(trunc_normal_(torch.empty(inter, d), std)), "shared_matrix")

    def forward(self, x):
        return (F.silu(x @ cdt(self.w_gate)) * (x @ cdt(self.w_up))) @ cdt(self.w_down)


def _grouped_mm_available() -> bool:
    return hasattr(torch, "_grouped_mm")


class _TakeExperts(torch.autograd.Function):
    """w[nz] (nz: distinct expert indices) whose backward copies the selected experts' gradient rows into a zero
    gradient -- the values index_select's backward (an index_add into zeros) gives, written as the pure data
    movement it is, so the trusted FLOP counter charges the empty-expert workaround below nothing whatever the
    routing (an index_add is charged per source element: one more empty expert in a micro-batch used to add the
    whole remaining expert gradient to the count)."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, nz: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(nz)
        ctx.w_shape = w.shape
        return w.index_select(0, nz)

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        (nz,) = ctx.saved_tensors
        dw = g.new_zeros(ctx.w_shape)
        dw[nz] = g
        return dw, None


@torch.compiler.disable          # keep cuBLAS grouped GEMMs (no Inductor autotuning of a template)
def expert_ffn(x_sorted: torch.Tensor, counts: torch.Tensor, w_gate, w_up, w_down, impl: str) -> torch.Tensor:
    """SwiGLU over tokens sorted by expert.  w_*: [E, in, out] in compute dtype.
    grouped GEMM gate/up -> silu(gate)*up -> grouped GEMM down."""
    E = w_gate.shape[0]
    if impl == "grouped" or (impl == "auto" and _grouped_mm_available() and x_sorted.is_cuda
                             and x_sorted.dtype == torch.bfloat16):
        # torch 2.8 `_grouped_mm` backward hangs (kernel spins) when a group is
        # empty at a late index; run the grouped GEMMs over the non-empty experts
        # only.  Tokens are sorted by expert, so dropping empty groups keeps the
        # row order; the backward scatters the weight gradients back (exact,
        # empty experts get zero gradient as before; _TakeExperts).
        nz = torch.nonzero(counts > 0, as_tuple=False).flatten()
        if nz.numel() < E:
            w_gate, w_up, w_down = (_TakeExperts.apply(w_gate, nz), _TakeExperts.apply(w_up, nz),
                                    _TakeExperts.apply(w_down, nz))
            counts = counts.index_select(0, nz)
        offs = torch.cumsum(counts, 0).to(torch.int32)
        gate = torch._grouped_mm(x_sorted, w_gate, offs=offs)
        up = torch._grouped_mm(x_sorted, w_up, offs=offs)
        return torch._grouped_mm(F.silu(gate) * up, w_down, offs=offs)
    out = x_sorted.new_empty(x_sorted.shape[0], w_down.shape[-1])
    bounds = [0] + torch.cumsum(counts, 0).tolist()
    for e in range(E):
        a, b = bounds[e], bounds[e + 1]
        if b > a:
            xe = x_sorted[a:b]
            out[a:b] = (F.silu(xe @ w_gate[e]) * (xe @ w_up[e])) @ w_down[e]
    return out


class RoutedMoE(nn.Module):
    """QB-routed top-k experts with sigmoid combine weights.

    Router in fp32 after the (compute-dtype) projection; top-(K+1) on
    router_logits + stop_gradient(router_bias): the first K are selected and the
    (K+1)-th logit is the QB threshold alpha.  Combine weights are
    sigmoid(unbiased logits of the K selected), renormalised to sum to 2.5.
    QB beta per expert = the qb_count-th largest (logit - alpha) over each
    shard's tokens (qb_count = local_tokens*K // E), averaged over shards; the
    trainer sets router_bias := -(beta - mean(beta)) before the next step.
    Experts are dropless."""

    def __init__(self, cfg: MoEConfig, expert_impl: str = "auto"):
        super().__init__()
        d, E, I, std = cfg.hidden_dim, cfg.num_experts, cfg.intermediate_dim, cfg.initializer_std
        self.cfg = cfg
        self.E, self.K = E, cfg.num_experts_per_token
        self.expert_impl = expert_impl
        self.router = tag(nn.Parameter(trunc_normal_(torch.empty(d, E), std)), "router")
        self.register_buffer("router_bias", torch.zeros(E), persistent=True)
        self.w_gate = tag(nn.Parameter(trunc_normal_(torch.empty(E, d, I), std)), "expert_matrix")
        self.w_up = tag(nn.Parameter(trunc_normal_(torch.empty(E, d, I), std)), "expert_matrix")
        self.w_down = tag(nn.Parameter(trunc_normal_(torch.empty(E, I, d), std)), "expert_matrix")
        self.qb_local_shards = 1      # unit-test path only (no collector)
        self.qb_collector = None      # set by the trainer

    def route(self, x_flat: torch.Tensor):
        logits = (x_flat @ cdt(self.router)).float()                        # [T, E]
        biased = logits + cdt(self.router_bias).float()
        topv, topi = torch.topk(biased, self.K + 1, dim=-1)
        alpha = topv[:, -1:]
        sel = topi[:, :-1]
        cw = torch.sigmoid(torch.gather(logits, 1, sel))
        cw = cw * (self.cfg.routing_renorm_sum / (cw.sum(-1, keepdim=True) + 1e-9))
        return logits, sel, cw, alpha

    # ---- QB statistics -------------------------------------------------------
    # beta_e = the qb_count-th largest (router_logit - alpha) over each of
    # qb_shards (=4) contiguous shards of the GLOBAL batch (qb_count =
    # shard_tokens * K // E), averaged over the shards -- the same whatever the
    # GPU count / micro-batching: every micro-batch adds
    # per-shard top-k candidates, and the trainer finalises the betas once per
    # optimizer step (QBCollector).  Without a collector (unit tests) the betas
    # of `qb_local_shards` equal shards of the current batch are returned.

    @torch.no_grad()
    def qb_beta(self, logits: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        s = (logits - alpha).float()
        T = s.shape[0]
        n_loc = self.qb_local_shards
        assert T % n_loc == 0
        local = T // n_loc
        k = max(1, local * self.K // self.E)
        sh = s.view(n_loc, local, self.E).transpose(1, 2)
        return torch.topk(sh, k, dim=2).values[..., -1].mean(0)

    def forward(self, x: torch.Tensor, qb_rows=None):
        """qb_rows: what the QB statistics take as this call's rows (default: B); a ragged call
        (token-choice routing) passes (B, counts) -- see moe_lm/qb.py."""
        B, S, D = x.shape
        xf = x.reshape(B * S, D)
        logits, sel, cw, alpha = self.route(xf)
        T = xf.shape[0]
        flat_e = sel.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        tok = order // self.K
        counts = torch.bincount(flat_e, minlength=self.E)
        xs = xf[tok]
        ys = expert_ffn(xs, counts, cdt(self.w_gate), cdt(self.w_up), cdt(self.w_down), self.expert_impl)
        # combine: sum_k w_tk * y_tk in compute dtype;
        # every token has exactly K assignments, so un-permute and reduce over K
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)
        yk = ys[inv].view(T, self.K, D)
        out = (yk * cw.to(x.dtype)[..., None]).sum(1)
        collector = getattr(self, "qb_collector", None)
        if collector is not None:
            if collector.active:
                collector.add(self, (logits - alpha).detach(), rows=B if qb_rows is None else qb_rows)
            stats = {"counts": counts.detach()}
        else:
            stats = {"qb_beta": self.qb_beta(logits, alpha), "counts": counts.detach()}
        return out.view(B, S, D), stats


class Block(nn.Module):
    """Pre-norm block: RMSNorm -> GatedNorm before attention and before MoE + shared expert."""

    def __init__(self, cfg: MoEConfig, mixer: nn.Module, moe: nn.Module):
        super().__init__()
        d, eps, r, std = cfg.hidden_dim, cfg.layer_norm_eps, cfg.gated_norm_rank, cfg.initializer_std
        self.rms_attn = RMSNorm(d, eps)
        self.attn_gated_norm = GatedNorm(d, r, std)
        self.attn = mixer
        self.rms_mlp = RMSNorm(d, eps)
        self.mlp_gated_norm = GatedNorm(d, r, std)
        self.mlp = moe
        self.shared = DenseMLP(d, cfg.shared_expert_intermediate_dim, std) \
            if cfg.shared_expert_intermediate_dim > 0 else None

    def forward(self, x, seq: SeqInfo):
        x = x + self.attn(self.attn_gated_norm(self.rms_attn(x)), seq)
        h = self.mlp_gated_norm(self.rms_mlp(x))
        y, stats = self.mlp(h)
        if self.shared is not None:
            y = y + self.shared(h)
        return x + y, stats


def default_mixer_factory(layer_idx: int, cfg: MoEConfig, attn_impl: str = "auto") -> nn.Module:
    long = cfg.is_long_layer(layer_idx)
    return Attention(cfg, window=None if long else cfg.sliding_window, nope=long, attn_impl=attn_impl)


def default_moe_factory(layer_idx: int, cfg: MoEConfig, expert_impl: str = "auto") -> nn.Module:
    return RoutedMoE(cfg, expert_impl=expert_impl)


class Transformer(nn.Module):
    """embed -> RMSNorm -> GatedNorm -> blocks -> RMSNorm -> GatedNorm ->
    (untied) lm head.  Optional per-block activation recompute (remat)."""

    def __init__(self, cfg: MoEConfig, *, mixer_factory: Callable | None = None,
                 moe_factory: Callable | None = None, block_schedule: list[int] | None = None,
                 n_physical_blocks: int | None = None, remat: bool = True,
                 attn_impl: str = "auto", expert_impl: str = "auto", compile_blocks: bool = False):
        super().__init__()
        self.cfg = cfg
        d, std = cfg.hidden_dim, cfg.initializer_std
        mf = mixer_factory or (lambda i, c: default_mixer_factory(i, c, attn_impl))
        ef = moe_factory or (lambda i, c: default_moe_factory(i, c, expert_impl))
        n_blocks = n_physical_blocks if n_physical_blocks is not None else cfg.num_layers
        self.token_embed = tag(nn.Parameter(trunc_normal_(torch.empty(cfg.vocab_size, d), std)), "embedding")
        self.output_proj = tag(nn.Parameter(trunc_normal_(torch.empty(d, cfg.vocab_size), std)), "lm_head")
        self.embed_norm = RMSNorm(d, cfg.layer_norm_eps)
        self.embed_gated_norm = GatedNorm(d, cfg.gated_norm_rank, std)
        self.blocks = nn.ModuleList([Block(cfg, mf(i, cfg), ef(i, cfg)) for i in range(n_blocks)])
        self.final_norm = RMSNorm(d, cfg.layer_norm_eps)
        self.final_gated_norm = GatedNorm(d, cfg.gated_norm_rank, std)
        self.block_schedule = list(block_schedule) if block_schedule is not None else list(range(n_blocks))
        self.remat = remat
        # torch.compile each block's forward (fuses the norm / gate / rope / XSA /
        # SwiGLU elementwise work).  Kept in a plain list so the
        # parameter names and state_dict are unchanged.
        self._block_fns = [torch.compile(b, dynamic=False) for b in self.blocks] if compile_blocks \
            else list(self.blocks)

    def hidden(self, tokens: torch.Tensor, seq: SeqInfo):
        h = cdt(self.token_embed)[tokens]
        h = self.embed_gated_norm(self.embed_norm(h))
        stats = []
        for bi in self.block_schedule:
            blk = self._block_fns[bi]
            if self.remat and self.training and torch.is_grad_enabled():
                h, st = torch.utils.checkpoint.checkpoint(blk, h, seq, use_reentrant=False)
            else:
                h, st = blk(h, seq)
            stats.append(st)
        h = self.final_gated_norm(self.final_norm(h))
        return h, stats

    def moe_modules(self) -> list[RoutedMoE]:
        return [b.mlp for b in self.blocks if isinstance(b.mlp, RoutedMoE)]


# ----------------------------------------------------------------------------
# Loss: fused linear softmax cross-entropy, chunked
# ----------------------------------------------------------------------------

def _mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b with an fp32 result: bf16 operands -> fp32 accumulate and output
    (fp32 logits); exact fp32 for fp32 operands."""
    if a.dtype == torch.float32:
        return a @ b
    if not a.is_cuda:                     # CPU: fp32 product of bf16 values, fp32 accumulate
        return a.float() @ b.float()
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except (TypeError, RuntimeError):     # torch < 2.8: TF32 on fp32 copies is exact for bf16 values
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            return a.float() @ b.float()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev


def _ce_fwd_elem(logits, y, w):
    lse = torch.logsumexp(logits, dim=-1)
    tgt = logits.gather(1, y[:, None]).squeeze(1)
    return lse, ((lse - tgt) * w).sum()


def _ce_bwd_elem(logits, lse, y, scale, out_dtype: torch.dtype):
    p = torch.exp(logits - lse[:, None])
    onehot = torch.arange(logits.shape[1], device=logits.device)[None, :] == y[:, None]
    p = p - onehot.to(p.dtype)
    return (p * scale[:, None]).to(out_dtype)


_compiled = {}


def _elem(name, fn):
    """torch.compile the elementwise CE pieces when available (one fused pass
    over the [chunk, V] logits instead of ~6); identical math."""
    if name not in _compiled:
        try:
            _compiled[name] = torch.compile(fn, dynamic=False)
        except Exception:  # noqa: BLE001
            _compiled[name] = fn
    return _compiled[name]


class CEConfig:
    compile = True


class _ChunkedLinearCE(torch.autograd.Function):
    """sum_t w_t * CE(h_t @ W, y_t) with fp32 logits (an fp32
    accumulator), chunked so [T, V] is never materialised.  When a gradient is
    needed, d(loss)/dh and d(loss)/dW are formed chunk by chunk in the forward
    (the logits are not recomputed) and scaled by the incoming scalar in the
    backward -- the same numbers as recomputing them."""

    @staticmethod
    def forward(ctx, h, W, labels, weight, chunk: int):
        T = h.shape[0]
        use_c = CEConfig.compile and h.is_cuda
        fwd = _elem("fwd", _ce_fwd_elem) if use_c else _ce_fwd_elem
        bwd = _elem("bwd", _ce_bwd_elem) if use_c else _ce_bwd_elem
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        loss_sum = torch.zeros((), dtype=torch.float32, device=h.device)
        if need_grad:
            dh = torch.empty_like(h)
            dW = torch.zeros(W.shape, dtype=torch.float32, device=W.device)
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            logits = _mm_f32(h[a:b], W)
            lse, ls = fwd(logits, labels[a:b], weight[a:b])
            loss_sum += ls
            if need_grad:
                gl = bwd(logits, lse, labels[a:b], weight[a:b], h.dtype)
                del logits
                dh[a:b] = gl @ W.t()
                dW += _mm_f32(h[a:b].t().contiguous(), gl)
        if need_grad:
            ctx.save_for_backward(dh, dW.to(W.dtype))
        return loss_sum

    @staticmethod
    def backward(ctx, g):
        dh, dW = ctx.saved_tensors
        return dh * g.to(dh.dtype), dW * g.to(dW.dtype), None, None, None


def next_token_loss(model: Transformer, tokens: torch.Tensor, loss_weight: torch.Tensor, seq: SeqInfo,
                    reduction: str = "mean", ce_chunk: int = 4096):
    """Next-token loss: labels = tokens shifted left (the
    last position's label is 0 and its loss_weight is 0, causal_loss_mask).
    reduction "mean" = sum(w*ce)/sum(w); "none" returns per-position CE
    (computed under no_grad, for evaluation)."""
    hidden, stats = model.hidden(tokens, seq)
    B, S, D = hidden.shape
    labels = torch.cat([tokens[:, 1:], torch.zeros_like(tokens[:, :1])], dim=1)
    W = cdt(model.output_proj)
    h = hidden.reshape(B * S, D)
    y = labels.reshape(-1)
    w = loss_weight.reshape(-1).float()
    if reduction == "none":
        out = torch.empty(B * S, dtype=torch.float32, device=h.device)
        for a in range(0, B * S, ce_chunk):
            b = min(B * S, a + ce_chunk)
            logits = _mm_f32(h[a:b], W)
            out[a:b] = torch.logsumexp(logits, -1) - logits.gather(1, y[a:b, None]).squeeze(1)
        return out.view(B, S), stats
    total = _ChunkedLinearCE.apply(h, W, y, w, ce_chunk)
    if reduction == "sum":
        return total, stats
    return total / w.sum().clamp_min(1.0), stats


__all__ = ["Precision", "SeqInfo", "Transformer", "Attention", "RoutedMoE", "DenseMLP", "GatedNorm",
           "RMSNorm", "Block", "next_token_loss", "attention_core", "apply_half_rope", "rms_norm_np",
           "default_mixer_factory", "default_moe_factory", "trunc_normal_", "tag", "cdt"]
