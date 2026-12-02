"""mHC — Xie et al., "mHC: Manifold-Constrained Hyper-Connections", arXiv:2512.24880 (2025).

































"""
import torch
import torch.nn as nn

from moe_lm import routing as R

EPS = 1e-6


def sinkhorn(logits, repeat=20, eps=EPS):
    m = logits.softmax(-1) + eps
    m = m / (m.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        m = m / (m.sum(-1, keepdim=True) + eps)
        m = m / (m.sum(-2, keepdim=True) + eps)
    return m


class MHCSite(nn.Module):
    def __init__(self, dim, n, site):
        super().__init__()
        self.n = n
        self.phi = R.tag(nn.Parameter(torch.zeros(n * dim, (2 + n) * n)), "mechanism_vector")
        bp = torch.full((n,), -4.0)
        bp[site % n] = 4.0
        self.base = R.tag(nn.Parameter(torch.cat([bp, torch.zeros(n), 4.0 * torch.eye(n).flatten()])),
                          "mechanism_vector")
        self.scale = R.tag(nn.Parameter(torch.full((3,), 0.01)), "mechanism_vector")

    def apply(self, h, fn):
        B, S, n, D = h.shape
        xt = R.rms_norm_np(h.reshape(B, S, n * D).float(), EPS)
        mix = xt @ self.phi.float()
        pw, qw, rw = mix.split([n, n, n * n], dim=-1)
        pb, qb, rb = self.base.float().split([n, n, n * n])
        a = self.scale.float()
        pre = (torch.sigmoid(a[0] * pw + pb) + EPS).to(h.dtype)
        post = (2 * torch.sigmoid(a[1] * qw + qb)).to(h.dtype)
        res = sinkhorn((a[2] * rw + rb).view(B, S, n, n)).to(h.dtype)
        out = fn((pre[..., None] * h).sum(-2))
        return torch.einsum("bsmn,bsmd->bsnd", res, h) + post[..., None] * out[..., None, :]


class MHCHead(nn.Module):
    def __init__(self, dim, n):
        super().__init__()
        self.phi = R.tag(nn.Parameter(torch.zeros(n * dim, n)), "mechanism_vector")
        self.base = R.tag(nn.Parameter(torch.zeros(n)), "mechanism_vector")
        self.scale = R.tag(nn.Parameter(torch.full((1,), 0.01)), "mechanism_vector")

    def forward(self, h):
        B, S, n, D = h.shape
        xt = R.rms_norm_np(h.reshape(B, S, n * D).float(), EPS)
        w = torch.sigmoid((xt @ self.phi.float()) * self.scale.float() + self.base.float()) + EPS
        return (w.to(h.dtype)[..., None] * h).sum(-2)


class MHC(nn.Module):
    RATE = 4

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        D, L = cfg.hidden_dim, cfg.num_layers
        self.sites = nn.ModuleList([MHCSite(D, self.RATE, k) for k in range(2 * L)])
        self.head = MHCHead(D, self.RATE)

    def hidden(self, tokens, seq):
        bb = self.backbone
        x = R.embed(bb, tokens)
        h = x[..., None, :].expand(*x.shape[:-1], self.RATE, x.shape[-1])
        for i, blk in enumerate(bb.blocks):
            h = self.sites[2 * i].apply(h, lambda z, blk=blk: R.attn_delta(blk, z, seq))
            h = self.sites[2 * i + 1].apply(h, lambda z, blk=blk: R.mlp_delta(blk, z)[0])
        return self.head(h)

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)


def make_model(cfg, backbone):
    return MHC(cfg, backbone)
