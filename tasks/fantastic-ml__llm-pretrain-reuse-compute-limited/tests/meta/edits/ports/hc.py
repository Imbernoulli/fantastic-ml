"""Hyper-Connections — Zhu et al., arXiv:2409.19606 (ICLR 2025).



























"""
import torch
import torch.nn as nn

from moe_lm import routing as R


class HyperConnection(nn.Module):
    def __init__(self, dim, rate, layer_id, eps):
        super().__init__()
        a0 = torch.zeros(rate, 1)
        a0[layer_id % rate, 0] = 1.0
        self.rate, self.eps = rate, eps
        self.static_alpha = R.tag(nn.Parameter(torch.cat([a0, torch.eye(rate)], dim=1)), "mechanism_vector")
        self.static_beta = R.tag(nn.Parameter(torch.ones(rate)), "mechanism_vector")
        self.dynamic_alpha_fn = R.tag(nn.Parameter(torch.zeros(dim, rate + 1)), "mechanism_vector")
        self.dynamic_alpha_scale = R.tag(nn.Parameter(torch.full((1,), 0.01)), "mechanism_vector")
        self.dynamic_beta_fn = R.tag(nn.Parameter(torch.zeros(dim)), "mechanism_vector")
        self.dynamic_beta_scale = R.tag(nn.Parameter(torch.full((1,), 0.01)), "mechanism_vector")
        self.norm_weight = R.tag(nn.Parameter(torch.ones(dim)), "mechanism_vector")

    def width(self, h):                                   # h [B, S, n, D]
        hf = h.float()
        nh = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_weight.float()).to(h.dtype)
        alpha = torch.tanh(nh @ R.cdt(self.dynamic_alpha_fn)) * R.cdt(self.dynamic_alpha_scale) \
            + R.cdt(self.static_alpha)                    # [B, S, n, n+1]
        beta = torch.tanh(nh @ R.cdt(self.dynamic_beta_fn)) * R.cdt(self.dynamic_beta_scale) \
            + R.cdt(self.static_beta)                     # [B, S, n]
        mix = torch.einsum("bsmk,bsmd->bskd", alpha, h)   # alpha^T h: [B, S, n+1, D]
        return mix, beta

    @staticmethod
    def depth(mix, out, beta):
        return out[..., None, :] * beta[..., None] + mix[..., 1:, :]


class HC(nn.Module):
    RATE = 4

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        D, L = cfg.hidden_dim, cfg.num_layers
        self.hc = nn.ModuleList([HyperConnection(D, self.RATE, k, cfg.layer_norm_eps) for k in range(2 * L)])

    def hidden(self, tokens, seq):
        bb = self.backbone
        x = R.embed(bb, tokens)
        h = x[..., None, :].expand(*x.shape[:-1], self.RATE, x.shape[-1])
        for i, blk in enumerate(bb.blocks):
            mix, beta = self.hc[2 * i].width(h)
            h = HyperConnection.depth(mix, R.attn_delta(blk, mix[..., 0, :], seq), beta)
            mix, beta = self.hc[2 * i + 1].width(h)
            h = HyperConnection.depth(mix, R.mlp_delta(blk, mix[..., 0, :])[0], beta)
        return h.sum(-2)

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)


def make_model(cfg, backbone):
    return HC(cfg, backbone)
