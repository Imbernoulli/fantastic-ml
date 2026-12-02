"""FusedKV — Lin et al., "Reconstructing KV Caches with Cross-layer Fusion For Enhanced Transformers", arXiv:2512.03870 (ICLR 2026).








































"""
import torch
import torch.nn as nn

from moe_lm import routing as R
from moe_lm.model import rotary_cache


def _q_only(attn, a):
    B, S, _ = a.shape
    return (a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)


class KVCoeff(nn.Module):
    """One reconstruction layer's fusion weights (old: the accumulated / first source, new: the other source)."""

    def __init__(self, m, hd):
        super().__init__()
        self.hd = hd
        nk = hd // 4 + hd // 2
        self.k_old = R.tag(nn.Parameter(torch.randn(m, nk)), "mechanism_vector")
        self.k_new = R.tag(nn.Parameter(torch.randn(m, nk)), "mechanism_vector")
        self.v_old = R.tag(nn.Parameter(torch.randn(m, hd)), "mechanism_vector")
        self.v_new = R.tag(nn.Parameter(torch.randn(m, hd)), "mechanism_vector")

    def _kw(self, w):
        r = self.hd // 4
        return torch.cat([w[:, :r], w[:, :r], w[:, r:]], dim=-1)            # tie the rotation pairs

    @staticmethod
    def _fuse(w_old, old, w_new, new):
        return (old.float() * w_old + new.float() * w_new).to(new.dtype)

    def keys(self, old, new):
        return self._fuse(self._kw(self.k_old), old, self._kw(self.k_new), new)

    def values(self, old, new):
        return self._fuse(self.v_old, old, self.v_new, new)


class FusedKV(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.L = cfg.num_layers
        self.n = self.L // 2
        m, hd = cfg.num_kv_heads, cfg.inferred_head_dim
        self.coeff = nn.ModuleList([KVCoeff(m, hd) for _ in range(self.L - self.n)])

    def hidden(self, tokens, seq):
        bb = self.backbone
        x = R.embed(bb, tokens)
        for i, blk in enumerate(bb.blocks):
            attn = blk.attn
            a = R.attn_in(blk, x)
            rope = not attn.nope
            if i < self.n:                                       # storage layer
                q, k, v = R.qkv(attn, a)
                q, k = R.rms_norm_np(q), R.rms_norm_np(k)        # k_layernorm; fused before RoPE
                if i == 0:
                    k0, v0 = k, v
                if i == self.n - 1:
                    kn, vn = k, v
            else:                                                # reconstruction layer
                c = self.coeff[i - self.n]
                if i == self.n:
                    k, v = c.keys(k0, kn), c.values(v0, vn)
                else:
                    k, v = c.keys(k, kn), c.values(v, v0)
                q = R.rms_norm_np(_q_only(attn, a))
            kr = k
            if rope:
                q, kr = R.apply_half_rope(q, attn.theta), R.apply_half_rope(k, attn.theta)
            q = q * attn.qk_mult
            x = x + R.attn_out(attn, R.attend(attn, q, kr, v, seq), v, a)
            x, _ = R.mlp_half(blk, x)
        return x

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)

    def decode_init(self, batch, max_len, device):
        """Decoding state: the storage layers' caches only.  Layers 0 and n-1 keep their
        normed, pre-RoPE keys and values (the fusion sources) as long as any layer that reads them looks back;
        the other storage layers keep their window; a reconstruction layer stores nothing (its keys / values are
        fused from the sources at every step)."""
        bb = self.backbone
        wins = [blk.attn.window for blk in bb.blocks]
        out = {}
        for i in range(self.n):
            if i in (0, self.n - 1):
                rd = [wins[i]] + wins[self.n:]
                slots = None if any(w is None for w in rd) else max(rd)
            else:
                slots = wins[i]
            out[i] = R.KVCache(bb.blocks[i].attn, batch, max_len, device, slots=slots)
        return out

    def decode_step(self, tok, pos, seg_start, state):
        bb = self.backbone
        x = R.embed(bb, tok[:, None])
        for i, blk in enumerate(bb.blocks):
            attn = blk.attn
            a = R.attn_in(blk, x)
            rope = not attn.nope
            if i < self.n:
                q, k, v = R.qkv(attn, a)
                q, k = R.rms_norm_np(q), R.rms_norm_np(k)
                cache = state[i]
                if i in (0, self.n - 1):                         # a fusion source: cached before RoPE
                    cache.write(pos, k[:, 0], v[:, 0])
                    kk, vv, sp = cache.slots(pos)
                    if rope:
                        q, kk = R.rope_at(q, pos, attn.theta), _rope_pos(kk, sp, attn.theta)
                    y = R.attend_kv(attn, q * attn.qk_mult, kk, vv, sp, pos, seg_start)
                else:
                    if rope:
                        q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)
                    cache.write(pos, k[:, 0], v[:, 0])
                    y = R.attend_step(attn, q * attn.qk_mult, cache, pos, seg_start)
                x = x + R.attn_out(attn, y, v, a)
            else:
                if i == self.n:                                  # the fused keys / values over the sources' slots
                    s0, sn = state[0], state[self.n - 1]
                    k0, v0, sp = s0.slots(pos)
                    kn, vn = sn.at(sp)
                    t = lambda z: z.transpose(1, 2)              # noqa: E731  [B, m, L, hd] <-> [B, L, m, hd]
                    k0, v0, kn, vn = t(k0), t(v0), t(kn), t(vn)
                    fk, fv = k0, v0
                c = self.coeff[i - self.n]
                if i == self.n:
                    fk, fv = c.keys(k0, kn), c.values(v0, vn)
                else:
                    fk, fv = c.keys(fk, kn), c.values(fv, v0)
                kk, vv = fk.transpose(1, 2), fv.transpose(1, 2)
                q = R.rms_norm_np(_q_only(attn, a))
                if rope:
                    q, kk = R.rope_at(q, pos, attn.theta), _rope_pos(kk, sp, attn.theta)
                y = R.attend_kv(attn, q * attn.qk_mult, kk, vv, sp, pos, seg_start)
                vcur = vv[:, :, (sp == pos).nonzero()[0, 0]][:, None]          # this position's fused value
                x = x + R.attn_out(attn, y, vcur, a)
            x, _ = R.mlp_half(blk, x)
        return x[:, 0], state


def _rope_pos(x, positions, theta):
    """Half-RoPE of cached keys x [B, m, L, hd] at their absolute positions (= apply_half_rope at those rows)."""
    half = x.shape[-1] // 2
    n = max(8192, int(positions.max()) + 1)
    cos, sin = rotary_cache(n, half, theta, x.device)
    p = positions.clamp(min=0)
    cos, sin = cos[p][None, None], sin[p][None, None]
    xr = x[..., :half]
    x1, x2 = xr[..., : half // 2], xr[..., half // 2:]
    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    return torch.cat([rot, x[..., half:]], dim=-1)


def make_model(cfg, backbone):
    return FusedKV(cfg, backbone)
