"""Hyper-Connections — Zhu et al., arXiv:2409.19606 (ICLR 2025).





























"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""Hyper-Connections — Zhu et al., arXiv:2409.19606 (ICLR 2025).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\n\nclass HyperConnection(nn.Module):\n    def __init__(self, dim, rate, layer_id, eps):\n        super().__init__()\n        a0 = torch.zeros(rate, 1)\n        a0[layer_id % rate, 0] = 1.0\n        self.rate, self.eps = rate, eps\n        self.static_alpha = R.tag(nn.Parameter(torch.cat([a0, torch.eye(rate)], dim=1)), "mechanism_vector")\n        self.static_beta = R.tag(nn.Parameter(torch.ones(rate)), "mechanism_vector")\n        self.dynamic_alpha_fn = R.tag(nn.Parameter(torch.zeros(dim, rate + 1)), "mechanism_vector")\n        self.dynamic_alpha_scale = R.tag(nn.Parameter(torch.full((1,), 0.01)), "mechanism_vector")\n        self.dynamic_beta_fn = R.tag(nn.Parameter(torch.zeros(dim)), "mechanism_vector")\n        self.dynamic_beta_scale = R.tag(nn.Parameter(torch.full((1,), 0.01)), "mechanism_vector")\n        self.norm_weight = R.tag(nn.Parameter(torch.ones(dim)), "mechanism_vector")\n\n    def width(self, h):                                   # h [B, S, n, D]\n        hf = h.float()\n        nh = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_weight.float()).to(h.dtype)\n        alpha = torch.tanh(nh @ R.cdt(self.dynamic_alpha_fn)) * R.cdt(self.dynamic_alpha_scale) \\\n            + R.cdt(self.static_alpha)                    # [B, S, n, n+1]\n        beta = torch.tanh(nh @ R.cdt(self.dynamic_beta_fn)) * R.cdt(self.dynamic_beta_scale) \\\n            + R.cdt(self.static_beta)                     # [B, S, n]\n        mix = torch.einsum("bsmk,bsmd->bskd", alpha, h)   # alpha^T h: [B, S, n+1, D]\n        return mix, beta\n\n    @staticmethod\n    def depth(mix, out, beta):\n        return out[..., None, :] * beta[..., None] + mix[..., 1:, :]\n\n\nclass HC(nn.Module):\n    RATE = 4\n\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        D, L = cfg.hidden_dim, cfg.num_layers\n        self.hc = nn.ModuleList([HyperConnection(D, self.RATE, k, cfg.layer_norm_eps) for k in range(2 * L)])\n\n    def hidden(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        h = x[..., None, :].expand(*x.shape[:-1], self.RATE, x.shape[-1])\n        for i, blk in enumerate(bb.blocks):\n            mix, beta = self.hc[2 * i].width(h)\n            h = HyperConnection.depth(mix, R.attn_delta(blk, mix[..., 0, :], seq), beta)\n            mix, beta = self.hc[2 * i + 1].width(h)\n            h = HyperConnection.depth(mix, R.mlp_delta(blk, mix[..., 0, :])[0], beta)\n        return h.sum(-2)\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)\n\n\ndef make_model(cfg, backbone):\n    return HC(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
