"""Huginn.
Huang et al., "Towards Looped Models Done Right, Part I", arXiv:2610.23036, 2026.























"""
import math

import torch
import torch.nn as nn

from moe_lm import routing as R


class Huginn(nn.Module):
    T = 8

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        L, D = cfg.num_layers, cfg.hidden_dim
        self.P = self.C = round(2 * L / 7)
        self.R = L - self.P - self.C
        self.D = D
        self.w_in = R.tag(nn.Parameter(torch.eye(D)), "mechanism_matrix")
        inv_softplus_1 = 1.0 + math.log(-math.expm1(-1.0))
        self.dt_bias = R.tag(nn.Parameter(torch.full((D,), inv_softplus_1)), "mechanism_vector")
        self.A_log = R.tag(nn.Parameter(torch.zeros(D)), "mechanism_vector")   # log(a = 1.0)

    def _init_state(self, e):
        if self.training:
            return torch.randn_like(e).mul(self.D ** -0.5)
        B, S, D = e.shape
        dim = torch.arange(D, device=e.device, dtype=torch.float32).view(1, 1, -1)
        pos = torch.arange(S, device=e.device, dtype=torch.float32).view(1, -1, 1)
        row = torch.arange(B, device=e.device, dtype=torch.float32).view(-1, 1, 1) * 0.037719
        st = dim.expand(B, S, D).clone()
        st.mul_(0.013579).add_(pos * 0.021713).add_(row).add_(0.123457).sin_().mul_(43758.5453123)
        st.sub_(st.floor()).clamp_(1e-6, 1.0 - 1e-6).mul_(2.0).sub_(1.0).erfinv_().mul_(math.sqrt(2.0 / D))
        return st.to(e.dtype)

    def _inject(self, h, e):
        dt = torch.nn.functional.softplus(self.dt_bias.float()).to(h.dtype)
        decay = torch.exp(-dt * torch.exp(self.A_log.float()).to(h.dtype))
        return h * decay + dt * (e @ R.cdt(self.w_in))

    def _forward(self, tokens, seq):
        bb = self.backbone
        e = R.stack(bb, R.embed(bb, tokens), seq, range(self.P))
        h = self._init_state(e)
        rec = range(self.P, self.P + self.R)
        for _ in range(self.T):
            h = R.stack(bb, self._inject(h, e), seq, rec)
        return R.stack(bb, h, seq, range(self.P + self.R, self.P + self.R + self.C))

    def hidden(self, tokens, seq):
        return self._forward(tokens, seq)

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self._forward(tokens, seq), tokens, loss_weight)


def make_model(cfg, backbone):
    return Huginn(cfg, backbone)
