"""Ouro.
Zhu et al., "Scaling Latent Reasoning via Looped Language Models", arXiv:2510.25741, 2025.





















"""
import torch
import torch.nn as nn

from moe_lm import routing as R


class Ouro(nn.Module):
    T = 4
    BETA = 0.05

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        D = cfg.hidden_dim
        self.gate_w = R.tag(nn.Parameter(torch.randn(D, 1) * 0.02), "mechanism_vector")
        self.gate_b = R.tag(nn.Parameter(torch.zeros(1)), "mechanism_vector")

    def _steps(self, tokens, seq):
        bb = self.backbone
        x = R.embed(bb, tokens)
        outs = []
        for t in range(self.T):
            x = R.stack(bb, x, seq)
            outs.append(x)                       # raw state after application t
            if t < self.T - 1:
                x = R.final(bb, x)               # the normed state feeds the next application
        return outs

    def hidden(self, tokens, seq):
        return self._steps(tokens, seq)[-1]      # return the final iterate

    def loss(self, tokens, loss_weight, seq, ctx):
        bb = self.backbone
        losses, lambdas = [], []
        for h in self._steps(tokens, seq):
            losses.append(R.token_nll(bb, h, tokens))
            n = R.final(bb, h)
            lambdas.append(torch.sigmoid((n @ R.cdt(self.gate_w)).squeeze(-1).float() + self.gate_b.float()))
        remaining = torch.ones_like(lambdas[0])
        q = []
        for t in range(self.T):
            if t < self.T - 1:
                q.append(lambdas[t] * remaining)
                remaining = remaining * (1.0 - lambdas[t])
            else:
                q.append(remaining)
        q = torch.stack(q, 0)
        per_tok = (q * torch.stack(losses, 0)).sum(0) + self.BETA * (q * torch.log(q.clamp_min(1e-9))).sum(0)
        return (per_tok * loss_weight.float()).sum()


def make_model(cfg, backbone):
    return Ouro(cfg, backbone)
