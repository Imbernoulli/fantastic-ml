"""YOCO-SWA — Sun et al., "You Only Cache Once: Decoder-Decoder Architectures for Language Models", arXiv:2405.05254 (NeurIPS 2024).



























"""
import torch.nn as nn
import torch.nn.functional as F

from moe_lm import routing as R


def _q_only(attn, a):
    B, S, _ = a.shape
    return (a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)


class YOCOSWA(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.L = cfg.num_layers
        self.half = self.L // 2
        self.window = cfg.sliding_window

    def self_decoder(self, x, seq):
        bb = self.backbone
        for i in range(self.half):
            blk = bb.blocks[i]
            attn = blk.attn
            a = R.attn_in(blk, x)
            q, k, v = R.qkv(attn, a)
            q, k = R.qk_finish(attn, q, k, rope=True)
            x = x + R.attn_out(attn, R.attend(attn, q, k, v, seq, window=self.window), v, a)
            x, _ = R.mlp_half(blk, x)
        return x

    def cross_decoder(self, x, seq):
        bb = self.backbone
        blk = bb.blocks[self.half]
        attn = blk.attn
        a = R.attn_in(blk, x)
        q, kg, vg = R.qkv(attn, a)
        q, kg = R.qk_finish(attn, q, kg, rope=False)
        x = x + R.attn_out(attn, R.attend(attn, q, kg, vg, seq, window=None), vg, a)
        x, _ = R.mlp_half(blk, x)
        for i in range(self.half + 1, self.L):
            blk = bb.blocks[i]
            attn = blk.attn
            a = R.attn_in(blk, x)
            q = R.rms_norm_np(_q_only(attn, a)) * attn.qk_mult
            x = x + R.attn_out(attn, R.attend(attn, q, kg, vg, seq, window=None), vg, a)
            x, _ = R.mlp_half(blk, x)
        return x

    def hidden(self, tokens, seq):
        return self.cross_decoder(self.self_decoder(R.embed(self.backbone, tokens), seq), seq)

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)

    def decode_init(self, batch, max_len, device):
        """Decoding state: each self-decoder block's window of keys / values and the single
        global key / value cache."""
        bb = self.backbone
        return {"self": [R.KVCache(bb.blocks[i].attn, batch, max_len, device, slots=self.window)
                         for i in range(self.half)],
                "kv": R.KVCache(bb.blocks[self.half].attn, batch, max_len, device)}

    def decode_step(self, tok, pos, seg_start, state):
        bb = self.backbone
        x = R.embed(bb, tok[:, None])
        for i in range(self.half):
            x = R.block_step(bb, i, x, pos, seg_start, state["self"][i], window=self.window, rope=True)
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
    return YOCOSWA(cfg, backbone)
