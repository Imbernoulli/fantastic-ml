"""Cross-Layer Attention — Brandon et al., arXiv:2405.12981 (2024).




























"""
import torch.nn as nn

from moe_lm import routing as R


def cla2_pairs(cfg):
    """{consumer block: producer block}: strictly adjacent pairs (0,1), (2,3), ... (CLA2, Sec. 2.1)."""
    return {i + 1: i for i in range(0, cfg.num_layers - 1, 2)}


def _q_only(attn, a):
    B, S, _ = a.shape
    return (a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)


class CLA(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.producer_of = cla2_pairs(cfg)
        self.producers = set(self.producer_of.values())

    def hidden(self, tokens, seq):
        bb = self.backbone
        x = R.embed(bb, tokens)
        kept = {}
        for i, blk in enumerate(bb.blocks):
            attn = blk.attn
            a = R.attn_in(blk, x)
            if i in self.producer_of:
                k, v = kept.pop(self.producer_of[i])
                q = R.rms_norm_np(_q_only(attn, a))
                pattn = bb.blocks[self.producer_of[i]].attn      # the producer's positional scheme
                if not pattn.nope:
                    q = R.apply_half_rope(q, pattn.theta)
                q = q * attn.qk_mult
            else:
                q, k, v = R.qkv(attn, a)
                q, k = R.qk_finish(attn, q, k)
                if i in self.producers:
                    kept[i] = (k, v)
            x = x + R.attn_out(attn, R.attend(attn, q, k, v, seq), v, a)
            x, _ = R.mlp_half(blk, x)
        return x

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)

    def decode_init(self, batch, max_len, device):
        """Decoding state: one key / value cache per producer (and per unpaired block), as
        long as the longer window of the producer and its consumer; a consumer stores nothing."""
        bb = self.backbone
        out = {}
        for i, blk in enumerate(bb.blocks):
            if i in self.producer_of:
                continue
            wins = [blk.attn.window] + [bb.blocks[c].attn.window for c, p in self.producer_of.items() if p == i]
            slots = None if any(w is None for w in wins) else max(wins)
            out[i] = R.KVCache(blk.attn, batch, max_len, device, slots=slots)
        return out

    def decode_step(self, tok, pos, seg_start, state):
        bb = self.backbone
        x = R.embed(bb, tok[:, None])
        vcur = {}
        for i, blk in enumerate(bb.blocks):
            attn = blk.attn
            a = R.attn_in(blk, x)
            if i in self.producer_of:
                p = self.producer_of[i]
                q = R.rms_norm_np(_q_only(attn, a))
                pattn = bb.blocks[p].attn
                if not pattn.nope:
                    q = R.rope_at(q, pos, pattn.theta)
                q = q * attn.qk_mult
                cache, v = state[p], vcur[p]
            else:
                q, k, v = R.qkv(attn, a)
                q, k = R.rms_norm_np(q), R.rms_norm_np(k)
                if not attn.nope:
                    q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)
                q = q * attn.qk_mult
                cache = state[i]
                cache.write(pos, k[:, 0], v[:, 0])
                vcur[i] = v
            x = x + R.attn_out(attn, R.attend_step(attn, q, cache, pos, seg_start), v, a)
            x, _ = R.mlp_half(blk, x)
        return x[:, 0], state


def make_model(cfg, backbone):
    return CLA(cfg, backbone)
