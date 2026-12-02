"""ResFormer — Zhou et al., "Value Residual Learning", arXiv:2410.17897 (2024).






















"""
import torch.nn as nn

from moe_lm import routing as R

LAMBDA_1, LAMBDA_2 = 0.5, 0.5        # modeling_llama_resformer.py:382


class ResFormer(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone

    def hidden(self, tokens, seq):
        bb = self.backbone
        x = R.embed(bb, tokens)
        for i, blk in enumerate(bb.blocks):
            attn = blk.attn
            a = R.attn_in(blk, x)
            q, k, v = R.qkv(attn, a)
            if i == 0:
                v1 = v
            else:
                v = LAMBDA_2 * v1 + LAMBDA_1 * v
            q, k = R.qk_finish(attn, q, k)
            x = x + R.attn_out(attn, R.attend(attn, q, k, v, seq), v, a)
            x, _ = R.mlp_half(blk, x)
        return x

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)


def make_model(cfg, backbone):
    return ResFormer(cfg, backbone)
