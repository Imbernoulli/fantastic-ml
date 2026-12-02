"""YOCO — Sun et al., "You Only Cache Once: Decoder-Decoder Architectures for Language Models", arXiv:2405.05254 (NeurIPS 2024).
































































"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_lm import routing as R

CHUNK = 256                 # Retention chunk size
GATE_NORMALIZER = 16.0      # Log-decay normalizer
SUBLN_EPS = 1e-5            # Per-head RMS normalization epsilon


def _xavier(shape, gain):
    fan_in, fan_out = shape
    bound = gain * math.sqrt(6.0 / (fan_in + fan_out))
    return torch.empty(shape).uniform_(-bound, bound)


def gated_retention(q, k, v, g, seg, chunk=CHUNK):
    """Chunkwise gated retention with document resets (exact; parallel over chunks).
    q, k: [B, S, H, dk] (k already scaled), v: [B, S, H, dv], g: [B, S, H] fp32 log-decays (<= 0),
    seg: [B, S] segment ids (non-decreasing).  Returns o [B, S, H, dv] with
    o_i = sum_{j <= i, seg_j = seg_i} exp(sum_{t=j+1..i} g_t) (q_i . k_j) v_j."""
    B, S, H, dk = q.shape
    dv = v.shape[-1]
    C = min(chunk, S)
    N = -(-S // C)
    P = N * C - S
    if P:                                           # pad at the end: later positions never reach earlier ones
        q = F.pad(q, (0, 0, 0, 0, 0, P))
        k = F.pad(k, (0, 0, 0, 0, 0, P))
        v = F.pad(v, (0, 0, 0, 0, 0, P))
        g = F.pad(g, (0, 0, 0, P))
        seg = torch.cat([seg, seg[:, -1:].expand(B, P)], 1)
    qc = q.view(B, N, C, H, dk).permute(0, 3, 1, 2, 4)                 # [B, H, N, C, dk]
    kc = k.view(B, N, C, H, dk).permute(0, 3, 1, 2, 4)
    vc = v.view(B, N, C, H, dv).permute(0, 3, 1, 2, 4)
    gc = g.view(B, N, C, H).permute(0, 3, 1, 2).cumsum(-1)              # in-chunk inclusive cumsum, fp32
    sc = seg.view(B, N, C)
    # intra-chunk: (q_i . k_j) exp(G_i - G_j), j <= i, same document
    causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    same = (sc[:, :, :, None] == sc[:, :, None, :]) & causal               # [B, N, C, C]
    dec = (gc[..., :, None] - gc[..., None, :]).masked_fill(~same[:, None], float("-inf")).exp()
    att = (qc @ kc.transpose(-1, -2)) * dec.to(qc.dtype)
    o = att @ vc                                                          # [B, H, N, C, dv]
    # cross-chunk: the state entering chunk n holds the keys of the document open at its first position
    seg_first, seg_last = sc[:, :, 0], sc[:, :, -1]                       # [B, N]
    last = gc[..., -1:]
    wk = (last - gc).exp() * (sc == seg_last[..., None])[:, None]         # decay of key j to its chunk end
    U = (kc.float() * wk[..., None]).transpose(-1, -2) @ vc.float()       # [B, H, N, dk, dv]
    A = gc[..., -1].double()                                              # total log-decay of each chunk
    cA = A.cumsum(-1)
    dc = (cA - A)[..., :, None] - cA[..., None, :]                        # sum of A over chunks m < t < n
    n_i = torch.arange(N, device=q.device)
    reach = (n_i[None, :] < n_i[:, None])[None] & (seg_last[:, None, :] == seg_first[:, :, None])   # [B, n, m]
    Dc = dc.masked_fill(~reach[:, None], float("-inf")).exp().float()
    St = torch.einsum("bhnm,bhmkv->bhnkv", Dc, U)                         # state at the start of chunk n
    qd = qc.float() * (gc.exp() * (sc == seg_first[..., None])[:, None])[..., None]
    o = o + (qd @ St).to(o.dtype)
    return o.permute(0, 2, 3, 1, 4).reshape(B, N * C, H, dv)[:, :S]


class GatedRetention(nn.Module):
    """Gate-retention projections for a fixed block.
    """

    def __init__(self, cfg):
        super().__init__()
        D, H, hd = cfg.hidden_dim, cfg.num_heads, cfg.inferred_head_dim
        gain = 2 ** -2.5                                                   # Projection initialization gain
        self.k_proj = R.tag(nn.Parameter(_xavier((D, H * hd), gain)), "mechanism_matrix")
        self.v_proj = R.tag(nn.Parameter(_xavier((D, H * hd), gain)), "mechanism_matrix")
        self.g_proj = R.tag(nn.Parameter(_xavier((D, D), gain)), "mechanism_matrix")
        self.gt_proj = R.tag(nn.Parameter(_xavier((D, H), gain)), "mechanism_vector")

    def delta(self, blk, x, seq):
        """The block's token-mixer output (no residual)."""
        attn = blk.attn
        a = R.attn_in(blk, x)
        B0, S0, _ = a.shape
        q = (a @ R.cdt(attn.w_q)).view(B0, S0, attn.n, attn.h)
        k = (a @ R.cdt(self.k_proj)).view(B0, S0, attn.n, attn.h)          # one key / value per head
        v = (a @ R.cdt(self.v_proj)).view(B0, S0, attn.n, attn.h)
        q, k = R.qk_finish(attn, q, k, rope=True)
        k = k * (attn.h ** -0.5)
        g = F.logsigmoid((a @ R.cdt(self.gt_proj)).float()) / GATE_NORMALIZER
        o = gated_retention(q, k, v, g, seq.segment_ids)
        o = R.rms_norm_np(o, SUBLN_EPS)                                    # subln: per-head, no affine
        B, S = x.shape[:2]
        o = F.silu(a @ R.cdt(self.g_proj)) * o.reshape(B, S, attn.n * attn.h)
        return o @ R.cdt(attn.w_o)

    def step(self, blk, x, pos, seg_start, S):
        """One position of the retention (decoding): S [B, H, hd, hd] fp32 is the recurrent state
        S_t = exp(g_t) S_{t-1} + k_t^T v_t (reset at each document start), o_t = q_t S_t."""
        attn = blk.attn
        a = R.attn_in(blk, x)
        B = a.shape[0]
        q = (a @ R.cdt(attn.w_q)).view(B, 1, attn.n, attn.h)
        k = (a @ R.cdt(self.k_proj)).view(B, 1, attn.n, attn.h)
        v = (a @ R.cdt(self.v_proj)).view(B, 1, attn.n, attn.h)
        q, k = R.rms_norm_np(q), R.rms_norm_np(k)
        q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)
        q = q * attn.qk_mult
        k = k * (attn.h ** -0.5)
        g = F.logsigmoid((a @ R.cdt(self.gt_proj)).float()) / GATE_NORMALIZER          # [B, 1, H]
        keep = (seg_start != pos).float()[:, None, None, None]                        # a document starts: reset
        S.mul_(keep * g[:, 0, :, None, None].exp()).add_(k[:, 0, :, :, None].float() * v[:, 0, :, None, :].float())
        o = (q[:, 0, :, None, :].float() @ S)[:, :, 0].to(q.dtype)                     # [B, H, hd]
        o = R.rms_norm_np(o[:, None], SUBLN_EPS)
        o = F.silu(a @ R.cdt(self.g_proj)) * o.reshape(B, 1, attn.n * attn.h)
        return o @ R.cdt(attn.w_o)


def _q_only(attn, a):
    B, S, _ = a.shape
    return (a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)


class YOCO(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.L = cfg.num_layers
        self.half = self.L // 2
        self.gret = nn.ModuleList([GatedRetention(cfg) for _ in range(self.half)])

    def self_decoder(self, x, seq):
        bb = self.backbone
        for i in range(self.half):
            blk = bb.blocks[i]
            x = x + self.gret[i].delta(blk, x, seq)
            x, _ = R.mlp_half(blk, x)
        return x

    def cross_decoder(self, x, seq):
        bb = self.backbone
        blk = bb.blocks[self.half]
        attn = blk.attn
        a = R.attn_in(blk, x)                                    # normalized self-decoder output
        q, kg, vg = R.qkv(attn, a)
        q, kg = R.qk_finish(attn, q, kg, rope=False)             # global attention: NoPE
        x = x + R.attn_out(attn, R.attend(attn, q, kg, vg, seq, window=None), vg, a)
        x, _ = R.mlp_half(blk, x)
        for i in range(self.half + 1, self.L):
            blk = bb.blocks[i]
            attn = blk.attn
            a = R.attn_in(blk, x)
            q = R.rms_norm_np(_q_only(attn, a)) * attn.qk_mult  # only the query is computed
            x = x + R.attn_out(attn, R.attend(attn, q, kg, vg, seq, window=None), vg, a)
            x, _ = R.mlp_half(blk, x)
        return x

    def hidden(self, tokens, seq):
        return self.cross_decoder(self.self_decoder(R.embed(self.backbone, tokens), seq), seq)

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)

    def decode_init(self, batch, max_len, device):
        """Decoding state: one retention state per self-decoder layer (H x hd x hd, whatever
        the context) and the single global key / value cache."""
        bb = self.backbone
        H, hd = bb.blocks[0].attn.n, bb.blocks[0].attn.h
        return {"S": [torch.zeros(batch, H, hd, hd, device=device) for _ in range(self.half)],
                "kv": R.KVCache(bb.blocks[self.half].attn, batch, max_len, device)}

    def decode_step(self, tok, pos, seg_start, state):
        bb = self.backbone
        x = R.embed(bb, tok[:, None])
        for i in range(self.half):
            blk = bb.blocks[i]
            x = x + self.gret[i].step(blk, x, pos, seg_start, state["S"][i])
            x, _ = R.mlp_half(blk, x)
        return _cross_step(bb, self.half, self.L, x, pos, seg_start, state["kv"])[:, 0], state


def _cross_step(bb, half, L, x, pos, seg_start, kv, gmu=()):
    """The cross-decoder at one position: block ``half`` makes this position's global key / value (NoPE) and
    attends to the cache; the later blocks compute only their query.  Returns x (and nothing else is stored)."""
    blk = bb.blocks[half]
    attn = blk.attn
    a = R.attn_in(blk, x)
    q, kg, vg = R.qkv(attn, a)
    q, kg = R.rms_norm_np(q) * attn.qk_mult, R.rms_norm_np(kg)
    kv.write(pos, kg[:, 0], vg[:, 0])
    y = R.attend_step(attn, q, kv, pos, seg_start, window=None)
    mem = y.reshape(y.shape[0], 1, attn.n * attn.h)
    x = x + R.attn_out(attn, y, vg, a)
    x, _ = R.mlp_half(blk, x)
    for i in range(half + 1, L):
        blk = bb.blocks[i]
        attn = blk.attn
        a = R.attn_in(blk, x)
        if i in gmu:
            x = x + (mem * F.silu(a @ R.cdt(attn.w_q))) @ R.cdt(attn.w_o)
        else:
            q = R.rms_norm_np(_q_only(attn, a)) * attn.qk_mult
            x = x + R.attn_out(attn, R.attend_step(attn, q, kv, pos, seg_start, window=None), vg, a)
        x, _ = R.mlp_half(blk, x)
    return x


def make_model(cfg, backbone):
    return YOCO(cfg, backbone)
