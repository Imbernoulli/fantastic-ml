"""Mixture-of-Depths — Raposo et al., arXiv:2404.02258 (2024).












































"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_lm import routing as R
from moe_lm.model import rotary_cache, trunc_normal_

CAPACITY = 0.125


def _rope_at(x, pos, theta, S):
    """Half-RoPE of x [B, k, H, hd] at the absolute positions pos [B, k] (= apply_half_rope at those rows)."""
    half = x.shape[-1] // 2
    cos, sin = rotary_cache(S, half, theta, x.device)
    cos, sin = cos[pos][:, :, None, :], sin[pos][:, :, None, :]
    xr = x[..., :half]
    x1, x2 = xr[..., : half // 2], xr[..., half // 2:]
    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    return torch.cat([rot, x[..., half:]], dim=-1)


class RoutedBlockParams(nn.Module):
    def __init__(self, cfg, hidden=128):
        super().__init__()
        D, std = cfg.hidden_dim, cfg.initializer_std
        self.router = R.tag(nn.Parameter(trunc_normal_(torch.empty(D), std)), "mechanism_vector")
        self.p_w1 = R.tag(nn.Parameter(trunc_normal_(torch.empty(D, hidden), std)), "mechanism_matrix")
        self.p_b1 = R.tag(nn.Parameter(torch.zeros(hidden)), "mechanism_vector")
        self.p_w2 = R.tag(nn.Parameter(trunc_normal_(torch.empty(hidden), std)), "mechanism_vector")
        self.p_b2 = R.tag(nn.Parameter(torch.zeros(1)), "mechanism_vector")

    def weight(self, x):
        return (x @ R.cdt(self.router)).float()                                  # [B, S]

    def predict(self, x):
        h = F.silu(x.detach() @ R.cdt(self.p_w1) + R.cdt(self.p_b1))
        return (h @ R.cdt(self.p_w2)).float() + self.p_b2.float()               # [B, S] logits


class MoD(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        # every other block routes; a full-attention block always runs at full capacity
        self.routed = {i: j for j, i in enumerate(b for b in range(0, cfg.num_layers, 2) if not cfg.is_long_layer(b))}
        self.mod = nn.ModuleList([RoutedBlockParams(cfg, cfg.gated_norm_rank) for _ in self.routed])

    def _routed_block(self, blk, x, idx, valid, r, seq):
        """x + r * f(selected) scattered back; idx [B, k] sorted positions, valid [B, k] or None."""
        B, S, D = x.shape
        attn = blk.attn
        ix = idx[..., None].expand(-1, -1, D)
        xs = x.gather(1, ix)
        pos = idx
        segs = seq.segment_ids.gather(1, idx)
        a = R.attn_in(blk, xs)
        q, k, v = R.qkv(attn, a)
        q, k = R.rms_norm_np(q), R.rms_norm_np(k)
        if not attn.nope:
            q, k = _rope_at(q, pos, attn.theta, S), _rope_at(k, pos, attn.theta, S)
        q = q * attn.qk_mult
        allowed = (pos[:, None, :] <= pos[:, :, None]) & (segs[:, None, :] == segs[:, :, None])
        if attn.window is not None:
            allowed = allowed & (pos[:, None, :] > pos[:, :, None] - attn.window)
        if valid is not None:
            allowed = (allowed & valid[:, None, :]) | torch.eye(idx.shape[1], dtype=torch.bool, device=x.device)
        rep = attn.n // attn.m
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.repeat_interleave(rep, 2).transpose(1, 2),
                                           v.repeat_interleave(rep, 2).transpose(1, 2), attn_mask=allowed[:, None],
                                           scale=1.0 / math.sqrt(attn.h)).transpose(1, 2)
        att = R.attn_out(attn, y, v, a)
        mo, _ = R.mlp_delta(blk, xs + att)
        upd = r.gather(1, idx)[..., None].to(xs.dtype) * (att + mo)
        if valid is not None:
            upd = upd * valid[..., None].to(upd.dtype)
        return x.scatter_add(1, ix, upd)

    def _forward(self, tokens, seq):
        bb = self.backbone
        x = R.embed(bb, tokens)
        B, S, _ = x.shape
        bce = x.new_zeros((), dtype=torch.float32)
        for i in range(len(bb.blocks)):
            if i not in self.routed:
                x, _ = R.block(bb, i, x, seq)
                continue
            p = self.mod[self.routed[i]]
            r = p.weight(x)
            logit = p.predict(x)
            if self.training:
                C = max(1, round(CAPACITY * S))
                idx = torch.topk(r, C, dim=1).indices.sort(dim=1).values
                valid = None
                target = torch.zeros_like(logit).scatter(1, idx, 1.0)
                bce = bce + F.binary_cross_entropy_with_logits(logit, target, reduction="sum")
            else:
                sel = logit > 0
                cnt = sel.sum(1)
                kmax = max(1, int(cnt.max()))
                order = torch.argsort((~sel).to(torch.int8), dim=1, stable=True)   # selected first, in order
                idx = order[:, :kmax]
                valid = torch.arange(kmax, device=x.device)[None, :] < cnt[:, None]
            x = self._routed_block(bb.blocks[i], x, idx, valid, r, seq)
        return x, bce

    def hidden(self, tokens, seq):
        return self._forward(tokens, seq)[0]

    def decode_init(self, batch, max_len, device):
        """Decoding state: an ordinary key / value cache per unrouted block (a windowed layer
        keeping its window), and per routed block and row only the ROUTED positions' keys / values (within the
        block's window), grown as tokens are routed."""
        bb = self.backbone
        out = {}
        for i, blk in enumerate(bb.blocks):
            if i in self.routed:
                out[i] = [{"k": None, "v": None, "pos": None} for _ in range(batch)]
            else:
                out[i] = R.KVCache(blk.attn, batch, max_len, device, slots=blk.attn.window)
        return out

    def decode_step(self, tok, pos, seg_start, state):
        bb = self.backbone
        x = R.embed(bb, tok[:, None])
        B = x.shape[0]
        for i, blk in enumerate(bb.blocks):
            if i not in self.routed:
                x = R.block_step(bb, i, x, pos, seg_start, state[i])
                continue
            p = self.mod[self.routed[i]]
            r = p.weight(x)[:, 0]                                               # [B]
            sel = (p.predict(x) > 0)[:, 0]                                      # [B] routed at evaluation
            if not bool(sel.any()):
                continue
            attn = blk.attn
            a = R.attn_in(blk, x)
            q, k, v = R.qkv(attn, a)
            q, k = R.rms_norm_np(q), R.rms_norm_np(k)
            if not attn.nope:
                q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)
            q = q * attn.qk_mult
            ys = []
            for b in range(B):
                if not bool(sel[b]):
                    ys.append(torch.zeros_like(q[b:b + 1]))
                    continue
                c = state[i][b]
                kb, vb = k[b:b + 1, 0, :, None], v[b:b + 1, 0, :, None]      # [1, m, 1, hd]
                pb = torch.tensor([pos], device=x.device)
                if c["k"] is None:
                    c["k"], c["v"], c["pos"] = kb, vb, pb
                else:
                    c["k"], c["v"], c["pos"] = (torch.cat([c["k"], kb], 2), torch.cat([c["v"], vb], 2),
                                                torch.cat([c["pos"], pb]))
                if attn.window is not None:                                     # drop what the window cannot see
                    keep = c["pos"] > pos - attn.window
                    if not bool(keep.all()):
                        c["k"], c["v"], c["pos"] = c["k"][:, :, keep], c["v"][:, :, keep], c["pos"][keep]
                ys.append(R.attend_kv(attn, q[b:b + 1], c["k"], c["v"], c["pos"], pos, seg_start[b:b + 1]))
            y = torch.cat(ys, 0)
            att = R.attn_out(attn, y, v, a)
            mo, _ = R.mlp_delta(blk, x + att)
            upd = r[:, None, None].to(x.dtype) * (att + mo)
            x = x + upd * sel[:, None, None].to(x.dtype)
        return x[:, 0], state

    def loss(self, tokens, loss_weight, seq, ctx):
        h, bce = self._forward(tokens, seq)
        return R.lm_loss_sum(self.backbone, h, tokens, loss_weight) + bce


def make_model(cfg, backbone):
    return MoD(cfg, backbone)
