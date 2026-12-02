"""SWA — Beltagy et al., "Longformer", arXiv:2004.05150 (2020).















"""
import torch.nn as nn

from moe_lm import routing as R


class SWA(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.window = cfg.sliding_window

    def hidden(self, tokens, seq):
        bb = self.backbone
        x = R.embed(bb, tokens)
        for blk in bb.blocks:
            attn = blk.attn
            a = R.attn_in(blk, x)
            q, k, v = R.qkv(attn, a)
            q, k = R.qk_finish(attn, q, k, rope=True)
            x = x + R.attn_out(attn, R.attend(attn, q, k, v, seq, window=self.window), v, a)
            x, _ = R.mlp_half(blk, x)
        return x

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)

    def decode_init(self, batch, max_len, device):
        """Decoding state: every block keeps only its window of keys / values."""
        bb = self.backbone
        return [R.KVCache(blk.attn, batch, max_len, device, slots=self.window) for blk in bb.blocks]

    def decode_step(self, tok, pos, seg_start, state):
        bb = self.backbone
        x = R.embed(bb, tok[:, None])
        for i in range(R.n_blocks(bb)):
            x = R.block_step(bb, i, x, pos, seg_start, state[i], window=self.window, rope=True)
        return x[:, 0], state


def make_model(cfg, backbone):
    return SWA(cfg, backbone)
