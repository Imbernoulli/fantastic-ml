"""Training-time hooks on the fixed decoder.

For tasks whose research object is how the fixed decoder is TRAINED (the
objective, regularisation inside the network, what each pass is fed), not its
architecture.  The plugin is a routed model (``make_model(cfg, backbone)``, see
moe_lm/routing.py) whose ``loss`` runs the decoder through a ``HookedDecoder``;
the scored model is the decoder itself, run clean.

    class MyHooks(Hooks):                  # override any subset; the rest are identity
        def branch(self, y, kind, layer, ctx): ...

    dec = HookedDecoder(backbone, MyHooks())
    h = dec.states(tokens, seq, ctx)       # [B, S, D], before the final norms
    loss_sum = lm_loss(backbone, h, labels, weight)

Hook points (each called only from ``HookedDecoder.states``; each returns a
tensor of the shape it was given):

    embed(h, ctx)                         [B, S, D] the first block's input (after the embedding norms)
    branch(y, kind, layer, ctx)           [B, S, D] a sublayer's output before it is added to the
                                          residual stream; kind "attn" (the attention sublayer),
                                          "moe" (the routed experts' combined output), "shared" (the
                                          shared expert's output), "mlp" (the whole MoE sublayer:
                                          routed + shared, called after "moe" / "shared")
    router_input(x, layer, ctx)           [T, D] the input of the router projection only (the experts
                                          see the unperturbed x)
    route(scores, layer, ctx)             [T, E] fp32 selection scores (router logits + the QB bias);
                                          the top-K of the returned scores are the token's experts
    expert_act(a, counts, layer, ctx)     [N, I] the experts' hidden activations silu(x Wg) * (x Wu),
                                          rows sorted by expert (counts[e] rows of expert e, in order)
    slot_out(yk, sel, cw, layer, ctx)     [T, K, D] each selected expert's output before the weighted
                                          combine; sel [T, K] expert ids, cw [T, K] combine weights

The QB balancing statistics are always taken from the CLEAN router scores (the
unperturbed router input, the unmodified scores), so a hook that perturbs
selection cannot switch balancing off.  With no hook overridden the forward is
exactly ``Block.forward`` (tests/test_hooked.py).  Hooks run eagerly (outside
the compiled block graphs), so they may read any Python state (ctx.step,
ctx.frac, ...) without recompiling.
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F

from .model import (CEConfig, SeqInfo, Transformer, _ChunkedLinearCE, _elem, _grouped_mm_available, _mm_f32,
                    _TakeExperts, cdt, expert_ffn)

HOOK_NAMES = ("embed", "branch", "router_input", "route", "expert_act", "slot_out")


class Hooks:
    """Identity hooks (the decoder's own training forward)."""

    def embed(self, h, ctx):
        return h

    def branch(self, y, kind, layer, ctx):
        return y

    def router_input(self, x, layer, ctx):
        return x

    def route(self, scores, layer, ctx):
        return scores

    def expert_act(self, a, counts, layer, ctx):
        return a

    def slot_out(self, yk, sel, cw, layer, ctx):
        return yk


_SHAPE_FLAGGED: set = set()


def _check_like(out, ref, what):
    """A hook must return a tensor of its input's shape.  Interface probe: a wrong
    shape is reported for review (REVIEW_FLAG, once per hook, rank 0), not refused here; the returned value is passed
    on and a wrong shape then fails in the next operation, as any crash of the submission does."""
    if not isinstance(out, torch.Tensor) or tuple(out.shape) != tuple(ref.shape):
        if what not in _SHAPE_FLAGGED:
            _SHAPE_FLAGGED.add(what)
            if os.environ.get("RANK", "0") == "0":
                print(f"REVIEW_FLAG: hook shape: {what} returned {tuple(getattr(out, 'shape', ()))}, expected "
                      f"{tuple(ref.shape)}", flush=True)
        if not isinstance(out, torch.Tensor):
            return out
    return out.to(ref.dtype)


@torch.compiler.disable          # cuBLAS grouped GEMMs, as expert_ffn; the hook runs eagerly
def expert_ffn_hooked(x_sorted, counts, w_gate, w_up, w_down, impl: str, act_hook):
    """expert_ffn with ``act_hook(a, counts)`` applied to the hidden activations before the down projection."""
    E = w_gate.shape[0]
    full_counts = counts
    if impl == "grouped" or (impl == "auto" and _grouped_mm_available() and x_sorted.is_cuda
                             and x_sorted.dtype == torch.bfloat16):
        nz = torch.nonzero(counts > 0, as_tuple=False).flatten()
        if nz.numel() < E:
            w_gate, w_up, w_down = (_TakeExperts.apply(w_gate, nz), _TakeExperts.apply(w_up, nz),
                                    _TakeExperts.apply(w_down, nz))
            counts = counts.index_select(0, nz)
        offs = torch.cumsum(counts, 0).to(torch.int32)
        a = F.silu(torch._grouped_mm(x_sorted, w_gate, offs=offs)) * torch._grouped_mm(x_sorted, w_up, offs=offs)
        a = act_hook(a, full_counts)
        return torch._grouped_mm(a, w_down, offs=offs)
    bounds = [0] + torch.cumsum(counts, 0).tolist()
    parts = []
    for e in range(E):
        lo, hi = bounds[e], bounds[e + 1]
        if hi > lo:
            xe = x_sorted[lo:hi]
            parts.append(F.silu(xe @ w_gate[e]) * (xe @ w_up[e]))
    a = torch.cat(parts) if parts else x_sorted.new_zeros(0, w_gate.shape[-1])
    a = act_hook(a, full_counts)
    out = x_sorted.new_empty(x_sorted.shape[0], w_down.shape[-1])
    for e in range(E):
        lo, hi = bounds[e], bounds[e + 1]
        if hi > lo:
            out[lo:hi] = a[lo:hi] @ w_down[e]
    return out


class HookedDecoder:
    """The fixed decoder's training forward with hook points (not a module: it owns no parameters; the
    weights are the backbone's).  Blocks are compiled when the trainer compiled the backbone's."""

    ROUTER_LOG_EVERY = 50       # router-balance diagnostics (stdout, rank 0, first micro-batch of the step)

    def __init__(self, backbone: Transformer, hooks: Hooks | None = None):
        self.bb = backbone
        self.hooks = hooks if hooks is not None else Hooks()
        self.on = {n: getattr(type(self.hooks), n, None) is not getattr(Hooks, n) for n in HOOK_NAMES}
        self._ctx = None
        compiled = any(f is not b for f, b in zip(backbone._block_fns, backbone.blocks))
        if not any(self.on[n] for n in ("branch", "router_input", "route", "expert_act", "slot_out")):
            self._fns = list(backbone._block_fns)            # no block hook: the decoder's own (compiled) blocks
        else:
            def mk(i):
                def fn(h, seq):
                    return self._block(i, h, seq)
                return torch.compile(fn, dynamic=False) if compiled else fn
            self._fns = [mk(i) for i in range(len(backbone.blocks))]

    # -- the hook trampoline: eager, reads the current context --------------------------------------
    @torch.compiler.disable
    def _hook(self, name, ref, *args):
        return _check_like(getattr(self.hooks, name)(*args, self._ctx), ref, name)

    def states(self, tokens: torch.Tensor, seq: SeqInfo, ctx=None) -> torch.Tensor:
        """[B, S, D] residual stream after the last block (before the final norms)."""
        bb = self.bb
        self._ctx = ctx
        h = bb.embed_gated_norm(bb.embed_norm(cdt(bb.token_embed)[tokens]))
        if self.on["embed"]:
            h = self._hook("embed", h, h)
        log = (ctx is not None and getattr(ctx, "rank", 0) == 0 and getattr(ctx, "micro_index", 0) == 0
               and bb.training and torch.is_grad_enabled()
               and (ctx.step % self.ROUTER_LOG_EVERY == 0 or ctx.step + 1 == ctx.num_steps))
        if log and getattr(self, "_logged_step", None) == ctx.step:
            log = False                                   # one line per step (extra passes are not logged)
        counts = []
        for bi in bb.block_schedule:
            fn = self._fns[bi]
            if bb.remat and bb.training and torch.is_grad_enabled():
                h, st = torch.utils.checkpoint.checkpoint(fn, h, seq, use_reentrant=False)
            else:
                h, st = fn(h, seq)
            if log and isinstance(st, dict) and "counts" in st:
                counts.append(st["counts"])
        if log and counts:
            self._logged_step = ctx.step
            self._log_router(ctx.step, counts)
        return h

    @torch.compiler.disable
    @torch.no_grad()
    def _log_router(self, step, counts):
        """Per block: busiest expert's load / mean load, experts with no token (this micro-batch), and the
        spread (std) of the QB router bias across experts."""
        import json  # noqa: PLC0415
        c = torch.stack([x.float() for x in counts])                       # [blocks, E]
        mx = (c.max(-1).values / c.mean(-1).clamp_min(1e-9)).tolist()
        dead = (c == 0).sum(-1).tolist()
        bias = [float(m.router_bias.float().std()) for m in self.bb.moe_modules()]
        print("[router] " + json.dumps({"step": int(step), "max_over_mean": [round(v, 3) for v in mx],
                                        "dead_experts": [int(v) for v in dead],
                                        "bias_std": [round(v, 4) for v in bias]}), flush=True)

    def _block(self, i: int, x: torch.Tensor, seq: SeqInfo):
        blk = self.bb.blocks[i]
        on = self.on
        a = blk.attn(blk.attn_gated_norm(blk.rms_attn(x)), seq)
        if on["branch"]:
            a = self._hook("branch", a, a, "attn", i)
        x = x + a
        h = blk.mlp_gated_norm(blk.rms_mlp(x))
        if on["router_input"] or on["route"] or on["expert_act"] or on["slot_out"]:
            y, stats = self._moe(i, blk.mlp, h)
        else:
            y, stats = blk.mlp(h)
        if on["branch"]:
            y = self._hook("branch", y, y, "moe", i)
        if blk.shared is not None:
            s = blk.shared(h)
            if on["branch"]:
                s = self._hook("branch", s, s, "shared", i)
            y = y + s
        if on["branch"]:
            y = self._hook("branch", y, y, "mlp", i)
        return x + y, stats

    def _moe(self, i: int, moe, x: torch.Tensor):
        """RoutedMoE.forward with the router / selection / activation / slot hooks."""
        on = self.on
        B, S, D = x.shape
        xf = x.reshape(B * S, D)
        logits = (xf @ cdt(moe.router)).float()                          # clean: QB statistics
        bias = cdt(moe.router_bias).float()
        topv, topi = torch.topk(logits + bias, moe.K + 1, dim=-1)
        alpha = topv[:, -1:]
        if on["router_input"] or on["route"]:
            lg = logits
            if on["router_input"]:
                lg = (self._hook("router_input", xf, xf, i) @ cdt(moe.router)).float()
            sc = lg + bias
            if on["route"]:
                sc = self._hook("route", sc, sc, i)
            sel = torch.topk(sc, moe.K, dim=-1).indices
            cw = torch.sigmoid(torch.gather(lg, 1, sel))
        else:
            sel = topi[:, :-1]
            cw = torch.sigmoid(torch.gather(logits, 1, sel))
        cw = cw * (moe.cfg.routing_renorm_sum / (cw.sum(-1, keepdim=True) + 1e-9))
        T = xf.shape[0]
        flat_e = sel.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        tok = order // moe.K
        counts = torch.bincount(flat_e, minlength=moe.E)
        xs = xf[tok]
        if on["expert_act"]:
            ys = expert_ffn_hooked(xs, counts, cdt(moe.w_gate), cdt(moe.w_up), cdt(moe.w_down), moe.expert_impl,
                                   lambda a, c: _check_like(self.hooks.expert_act(a, c, i, self._ctx), a,
                                                            "expert_act"))
        else:
            ys = expert_ffn(xs, counts, cdt(moe.w_gate), cdt(moe.w_up), cdt(moe.w_down), moe.expert_impl)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)
        yk = ys[inv].view(T, moe.K, D)
        if on["slot_out"]:
            yk = self._hook("slot_out", yk, yk, sel, cw, i)
        out = (yk * cw.to(x.dtype)[..., None]).sum(1)
        collector = getattr(moe, "qb_collector", None)
        if collector is not None:
            if collector.active:
                collector.add(moe, (logits - alpha).detach(), rows=B)
            stats = {"counts": counts.detach()}
        else:
            stats = {"qb_beta": moe.qb_beta(logits, alpha), "counts": counts.detach()}
        return out.view(B, S, D), stats


# ----------------------------------------------------------------------------
# Losses over any labels / token weights (the readout is the final norms + output projection, fp32 logits)
# ----------------------------------------------------------------------------

def readout_in(bb: Transformer, h: torch.Tensor) -> torch.Tensor:
    """Final RMSNorm -> GatedNorm: the readout's input."""
    return bb.final_gated_norm(bb.final_norm(h))


def next_labels(tokens: torch.Tensor) -> torch.Tensor:
    return torch.cat([tokens[:, 1:], torch.zeros_like(tokens[:, :1])], dim=1)


def lm_loss(bb: Transformer, h: torch.Tensor, labels: torch.Tensor, weight: torch.Tensor,
            ce_chunk: int = 4096, z_loss: float = 0.0) -> torch.Tensor:
    """sum_t weight_t * [CE(readout(h_t), labels_t) + z_loss * logsumexp_t^2]: the decoder's fused chunked loss
    (fp32 logits) with any labels [B, S] and token weights [B, S]; z_loss > 0 adds the output-logit z-loss."""
    hn = readout_in(bb, h)
    B, S, D = hn.shape
    if z_loss:
        return _ChunkedCEZ.apply(hn.reshape(B * S, D), cdt(bb.output_proj), labels.reshape(-1),
                                 weight.reshape(-1).float(), float(z_loss), ce_chunk)
    return _ChunkedLinearCE.apply(hn.reshape(B * S, D), cdt(bb.output_proj), labels.reshape(-1),
                                  weight.reshape(-1).float(), ce_chunk)


def _cez_elem(logits, y, w, z: float):
    lse = torch.logsumexp(logits, -1)
    ce = lse - logits.gather(1, y[:, None]).squeeze(1)
    loss = ((ce + z * lse * lse) * w).sum()
    p = torch.exp(logits - lse[:, None])
    onehot = torch.arange(logits.shape[1], device=logits.device)[None, :] == y[:, None]
    g = p * (1.0 + 2.0 * z * lse)[:, None] - onehot.to(p.dtype)
    return loss, g * w[:, None]


class _ChunkedCEZ(torch.autograd.Function):
    """Chunked CE + z * logsumexp^2 with fp32 logits; gradient formed in the forward (as _ChunkedLinearCE)."""

    @staticmethod
    def forward(ctx, h, W, labels, weight, z: float, chunk: int):
        T = h.shape[0]
        fn = _elem("cez", _cez_elem) if (CEConfig.compile and h.is_cuda) else _cez_elem
        need = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        total = torch.zeros((), dtype=torch.float32, device=h.device)
        if need:
            dh = torch.empty_like(h)
            dW = torch.zeros(W.shape, dtype=torch.float32, device=W.device)
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            logits = _mm_f32(h[a:b], W)
            l, g = fn(logits, labels[a:b], weight[a:b], z)
            total += l
            del logits
            if need:
                g = g.to(h.dtype)
                dh[a:b] = g @ W.t()
                dW += _mm_f32(h[a:b].t().contiguous(), g)
        if need:
            ctx.save_for_backward(dh, dW.to(W.dtype))
        return total

    @staticmethod
    def backward(ctx, g):
        dh, dW = ctx.saved_tensors
        return dh * g.to(dh.dtype), dW * g.to(dW.dtype), None, None, None, None


def _kd_elem(ls, lt, y, w, alpha: float, temp: float):
    """Per chunk: sum w * [(1 - alpha) CE(ls, y) + alpha T^2 KL(softmax(lt/T) || softmax(ls/T))] and its
    gradient w.r.t. ls (fp32)."""
    lse = torch.logsumexp(ls, -1)
    ce = lse - ls.gather(1, y[:, None]).squeeze(1)
    st, tt = ls / temp, lt / temp
    lse_s, lse_t = torch.logsumexp(st, -1), torch.logsumexp(tt, -1)
    pt = torch.exp(tt - lse_t[:, None])
    kl = (pt * ((tt - lse_t[:, None]) - (st - lse_s[:, None]))).sum(-1)
    loss = ((1 - alpha) * ce + alpha * temp * temp * kl) * w
    p = torch.exp(ls - lse[:, None])
    onehot = torch.arange(ls.shape[1], device=ls.device)[None, :] == y[:, None]
    ps = torch.exp(st - lse_s[:, None])
    g = (1 - alpha) * (p - onehot.to(p.dtype)) + alpha * temp * (ps - pt)
    return loss.sum(), g * w[:, None]


class _ChunkedDistill(torch.autograd.Function):
    """Chunked (1-alpha) CE + alpha T^2 KL(teacher || student) with fp32 logits; the gradient is formed in the
    forward chunk by chunk (as _ChunkedLinearCE), [T, V] is never materialised."""

    @staticmethod
    def forward(ctx, h, W, ht, Wt, labels, weight, alpha: float, temp: float, chunk: int):
        T = h.shape[0]
        fn = _elem("kd", _kd_elem) if (CEConfig.compile and h.is_cuda) else _kd_elem
        need = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        total = torch.zeros((), dtype=torch.float32, device=h.device)
        if need:
            dh = torch.empty_like(h)
            dW = torch.zeros(W.shape, dtype=torch.float32, device=W.device)
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            ls = _mm_f32(h[a:b], W)
            with torch.no_grad():
                lt = _mm_f32(ht[a:b], Wt)
            l, g = fn(ls, lt, labels[a:b], weight[a:b], alpha, temp)
            total += l
            del ls, lt
            if need:
                g = g.to(h.dtype)
                dh[a:b] = g @ W.t()
                dW += _mm_f32(h[a:b].t().contiguous(), g)
        if need:
            ctx.save_for_backward(dh, dW.to(W.dtype))
        return total

    @staticmethod
    def backward(ctx, g):
        dh, dW = ctx.saved_tensors
        return dh * g.to(dh.dtype), dW * g.to(dW.dtype), None, None, None, None, None, None, None


def distill_loss(bb: Transformer, h: torch.Tensor, teacher: Transformer, ht: torch.Tensor, labels: torch.Tensor,
                 weight: torch.Tensor, alpha: float, temp: float, ce_chunk: int = 4096) -> torch.Tensor:
    """sum_t w_t [(1 - alpha) CE(student_t, label_t) + alpha T^2 KL(teacher_t^T || student_t^T)]: h / ht the
    student's / teacher's states before the final norms (``teacher`` a frozen copy of the decoder, e.g. a
    snapshot); fp32 logits, chunked."""
    hn = readout_in(bb, h)
    with torch.no_grad():
        htn = readout_in(teacher, ht)
    B, S, D = hn.shape
    return _ChunkedDistill.apply(hn.reshape(B * S, D), cdt(bb.output_proj), htn.reshape(B * S, D).to(hn.dtype),
                                 cdt(teacher.output_proj), labels.reshape(-1), weight.reshape(-1).float(),
                                 float(alpha), float(temp), ce_chunk)


__all__ = ["Hooks", "HookedDecoder", "HOOK_NAMES", "expert_ffn_hooked", "lm_loss", "distill_loss", "readout_in",
           "next_labels"]
