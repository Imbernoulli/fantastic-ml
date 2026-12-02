"""SVFormer — Zhou et al., "Value Residual Learning", arXiv:2410.17897 (2024).



















"""
import torch.nn as nn

from moe_lm import routing as R


class SVFormer(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone

    def hidden(self, tokens, seq):
        bb = self.backbone
        x = R.embed(bb, tokens)
        for i, blk in enumerate(bb.blocks):
            attn = blk.attn
            a = R.attn_in(blk, x)
            if i == 0:
                q, k, v1 = R.qkv(attn, a)
            else:
                B, S, _ = a.shape
                q = (a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)
                k = (a @ R.cdt(attn.w_k)).view(B, S, attn.m, attn.h)
            q, k = R.qk_finish(attn, q, k)
            x = x + R.attn_out(attn, R.attend(attn, q, k, v1, seq), v1, a)
            x, _ = R.mlp_half(blk, x)
        return x

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)

    def decode_init(self, batch, max_len, device):
        """Decoding state: each block's keys over its own window, and one cache of block 0's
        values over the longest window any block reads."""
        bb = self.backbone
        wins = [blk.attn.window for blk in bb.blocks]
        vslots = None if any(w is None for w in wins) else max(wins)
        return {"k": [R.KVCache(blk.attn, batch, max_len, device, slots=blk.attn.window, parts="k")
                      for blk in bb.blocks],
                "v": R.KVCache(bb.blocks[0].attn, batch, max_len, device, slots=vslots, parts="v")}

    def decode_step(self, tok, pos, seg_start, state):
        bb = self.backbone
        x = R.embed(bb, tok[:, None])
        vc = state["v"]
        for i, blk in enumerate(bb.blocks):
            attn = blk.attn
            a = R.attn_in(blk, x)
            B = a.shape[0]
            q = (a @ R.cdt(attn.w_q)).view(B, 1, attn.n, attn.h)
            k = (a @ R.cdt(attn.w_k)).view(B, 1, attn.m, attn.h)
            if i == 0:
                v1 = (a @ R.cdt(attn.w_v)).view(B, 1, attn.m, attn.h)
                vc.write(pos, None, v1[:, 0])
            q, k = R.rms_norm_np(q), R.rms_norm_np(k)
            if not attn.nope:
                q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)
            q = q * attn.qk_mult
            kc = state["k"][i]
            kc.write(pos, k[:, 0], None)
            kk, _, kpos = kc.slots(pos)
            _, vsel = vc.at(kpos)                                # block 0's values at the key slots' positions
            y = R.attend_kv(attn, q, kk, vsel, kpos, pos, seg_start)
            x = x + R.attn_out(attn, y, v1, a)
            x, _ = R.mlp_half(blk, x)
        return x[:, 0], state


def make_model(cfg, backbone):
    return SVFormer(cfg, backbone)
