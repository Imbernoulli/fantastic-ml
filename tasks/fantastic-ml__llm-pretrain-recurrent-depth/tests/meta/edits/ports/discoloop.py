"""Discoloop.
Fu et al., "DiscoLoop: Looping Discrete Embeddings and Continuous Hidden States for Multi-hop Reasoning", arXiv:2607.00341, 2026.









































"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_lm import routing as R
from moe_lm.model import _mm_f32


def _gather_dot(E, idx, g):
    """[t, k] = <g_t, E[idx_t,k]>: bf16 operands, fp32 accumulate and output (torch >= 2.8), without an
    fp32 [t, k, D] copy; exact fp32 einsum otherwise (CPU tests, older torch)."""
    if g.dtype == torch.bfloat16 and E.dtype == torch.bfloat16 and g.is_cuda:
        try:
            return torch.bmm(E[idx], g[:, :, None], out_dtype=torch.float32).squeeze(-1)
        except (TypeError, RuntimeError):
            pass
    return torch.einsum("td,tkd->tk", g.float(), E[idx].float())


class _TopKDecodeEncode(torch.autograd.Function):
    """phi[t] = sum_{v in topk(h_t W)} softmax_topk(h_t W / tau)_v * E[v], chunked; exact
    gradients with respect to h, W and E (the selection is held fixed)."""

    @staticmethod
    def forward(ctx, h, W, E, k: int, tau: float, chunk: int):
        T, D = h.shape
        out = torch.empty(T, D, dtype=h.dtype, device=h.device)
        P = torch.empty(T, k, dtype=torch.float32, device=h.device)
        I = torch.empty(T, k, dtype=torch.long, device=h.device)
        Ef = E.float()                                    # fp32 table: the weighted sum is the fp32 one
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            logits = _mm_f32(h[a:b], W)
            if tau != 1.0:
                logits = logits / tau
            vals, idx = torch.topk(logits, k, dim=-1, sorted=False)   # the support is a set; softmax is order-free
            del logits
            p = torch.softmax(vals, dim=-1)
            out[a:b] = F.embedding_bag(idx, Ef, per_sample_weights=p, mode="sum").to(h.dtype)
            P[a:b] = p
            I[a:b] = idx
        ctx.save_for_backward(h, W, E, P, I)
        ctx.tau, ctx.chunk = tau, chunk
        return out

    @staticmethod
    def backward(ctx, g):
        h, W, E, P, I = ctx.saved_tensors
        T, D = h.shape
        need_h, need_W, need_E = ctx.needs_input_grad[:3]
        dh = torch.empty_like(h) if need_h else None
        dWt = torch.zeros(W.shape[1], W.shape[0], dtype=torch.float32, device=W.device) if need_W else None
        dE = torch.zeros(E.shape, dtype=torch.float32, device=E.device) if need_E else None
        Wt = W.t().contiguous()                           # [V, D]: gathered rows are contiguous (coalesced)
        Wtf = Wt.float() if need_h else None
        for a in range(0, T, ctx.chunk):
            b = min(T, a + ctx.chunk)
            p, idx, gg = P[a:b], I[a:b], g[a:b].float()
            dp = _gather_dot(E, idx, g[a:b])                 # <g_t, E[v]> for the k selected v, fp32
            dv = p * (dp - (p * dp).sum(-1, keepdim=True))
            if ctx.tau != 1.0:
                dv = dv / ctx.tau
            flat = idx.reshape(-1)
            if dh is not None:
                dh[a:b] = F.embedding_bag(idx, Wtf, per_sample_weights=dv, mode="sum").to(h.dtype)
            if dWt is not None:
                dWt.index_add_(0, flat, (dv[..., None] * h[a:b, None, :].float()).reshape(-1, D))
            if dE is not None:
                dE.index_add_(0, flat, (p[..., None] * gg[:, None, :]).reshape(-1, D))
        return (dh, dWt.t().to(W.dtype) if dWt is not None else None,
                dE.to(E.dtype) if dE is not None else None, None, None, None)


def decode_encode(bb, n, k, tau=1.0, chunk=4096):
    """Phi of Eq. 5 over the top-k support, for normed states n [B, S, D] (the readout's input)."""
    B, S, D = n.shape
    return _TopKDecodeEncode.apply(n.reshape(B * S, D), R.cdt(bb.output_proj), R.cdt(bb.token_embed),
                                   int(k), float(tau), int(chunk)).view(B, S, D)


class DiscoLoop(nn.Module):
    K = 4
    TOPK = 128
    TAU = 1.0

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        D = cfg.hidden_dim
        self.topk = min(self.TOPK, cfg.vocab_size)
        self.w_alpha = R.tag(nn.Parameter(torch.zeros(D)), "mechanism_vector")
        self.b_alpha = R.tag(nn.Parameter(torch.zeros(1)), "mechanism_vector")

    def _forward(self, tokens, seq):
        bb = self.backbone
        x = R.embed(bb, tokens)
        for k in range(self.K):
            h = R.stack(bb, x, seq)
            if k == self.K - 1:
                return h                                  # return the final iterate
            n = R.final(bb, h)                            # the normed state feeds the next input
            phi = decode_encode(bb, n, self.topk, self.TAU)
            alpha = torch.sigmoid((phi @ R.cdt(self.w_alpha))[..., None] + R.cdt(self.b_alpha))
            x = n + alpha * R.rms_norm_np(phi)
        return x

    def hidden(self, tokens, seq):
        return self._forward(tokens, seq)

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self._forward(tokens, seq), tokens, loss_weight)


def make_model(cfg, backbone):
    return DiscoLoop(cfg, backbone)
