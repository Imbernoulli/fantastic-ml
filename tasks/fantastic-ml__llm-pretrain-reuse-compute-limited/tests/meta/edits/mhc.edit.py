"""mHC — Xie et al., "mHC: Manifold-Constrained Hyper-Connections", arXiv:2512.24880 (2025).



































"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""mHC — Xie et al., "mHC: Manifold-Constrained Hyper-Connections", arXiv:2512.24880 (2025).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\nEPS = 1e-6\n\n\ndef sinkhorn(logits, repeat=20, eps=EPS):\n    m = logits.softmax(-1) + eps\n    m = m / (m.sum(-2, keepdim=True) + eps)\n    for _ in range(repeat - 1):\n        m = m / (m.sum(-1, keepdim=True) + eps)\n        m = m / (m.sum(-2, keepdim=True) + eps)\n    return m\n\n\nclass MHCSite(nn.Module):\n    def __init__(self, dim, n, site):\n        super().__init__()\n        self.n = n\n        self.phi = R.tag(nn.Parameter(torch.zeros(n * dim, (2 + n) * n)), "mechanism_vector")\n        bp = torch.full((n,), -4.0)\n        bp[site % n] = 4.0\n        self.base = R.tag(nn.Parameter(torch.cat([bp, torch.zeros(n), 4.0 * torch.eye(n).flatten()])),\n                          "mechanism_vector")\n        self.scale = R.tag(nn.Parameter(torch.full((3,), 0.01)), "mechanism_vector")\n\n    def apply(self, h, fn):\n        B, S, n, D = h.shape\n        xt = R.rms_norm_np(h.reshape(B, S, n * D).float(), EPS)\n        mix = xt @ self.phi.float()\n        pw, qw, rw = mix.split([n, n, n * n], dim=-1)\n        pb, qb, rb = self.base.float().split([n, n, n * n])\n        a = self.scale.float()\n        pre = (torch.sigmoid(a[0] * pw + pb) + EPS).to(h.dtype)\n        post = (2 * torch.sigmoid(a[1] * qw + qb)).to(h.dtype)\n        res = sinkhorn((a[2] * rw + rb).view(B, S, n, n)).to(h.dtype)\n        out = fn((pre[..., None] * h).sum(-2))\n        return torch.einsum("bsmn,bsmd->bsnd", res, h) + post[..., None] * out[..., None, :]\n\n\nclass MHCHead(nn.Module):\n    def __init__(self, dim, n):\n        super().__init__()\n        self.phi = R.tag(nn.Parameter(torch.zeros(n * dim, n)), "mechanism_vector")\n        self.base = R.tag(nn.Parameter(torch.zeros(n)), "mechanism_vector")\n        self.scale = R.tag(nn.Parameter(torch.full((1,), 0.01)), "mechanism_vector")\n\n    def forward(self, h):\n        B, S, n, D = h.shape\n        xt = R.rms_norm_np(h.reshape(B, S, n * D).float(), EPS)\n        w = torch.sigmoid((xt @ self.phi.float()) * self.scale.float() + self.base.float()) + EPS\n        return (w.to(h.dtype)[..., None] * h).sum(-2)\n\n\nclass MHC(nn.Module):\n    RATE = 4\n\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        D, L = cfg.hidden_dim, cfg.num_layers\n        self.sites = nn.ModuleList([MHCSite(D, self.RATE, k) for k in range(2 * L)])\n        self.head = MHCHead(D, self.RATE)\n\n    def hidden(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        h = x[..., None, :].expand(*x.shape[:-1], self.RATE, x.shape[-1])\n        for i, blk in enumerate(bb.blocks):\n            h = self.sites[2 * i].apply(h, lambda z, blk=blk: R.attn_delta(blk, z, seq))\n            h = self.sites[2 * i + 1].apply(h, lambda z, blk=blk: R.mlp_delta(blk, z)[0])\n        return self.head(h)\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)\n\n\ndef make_model(cfg, backbone):\n    return MHC(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
