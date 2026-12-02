"""Huginn.
Huang et al., "Towards Looped Models Done Right, Part I", arXiv:2610.23036, 2026.

























"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""Huginn.\nHuang et al., "Towards Looped Models Done Right, Part I", arXiv:2610.23036, 2026.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport math\n\nimport torch\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\n\nclass Huginn(nn.Module):\n    T = 8\n\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        L, D = cfg.num_layers, cfg.hidden_dim\n        self.P = self.C = round(2 * L / 7)\n        self.R = L - self.P - self.C\n        self.D = D\n        self.w_in = R.tag(nn.Parameter(torch.eye(D)), "mechanism_matrix")\n        inv_softplus_1 = 1.0 + math.log(-math.expm1(-1.0))\n        self.dt_bias = R.tag(nn.Parameter(torch.full((D,), inv_softplus_1)), "mechanism_vector")\n        self.A_log = R.tag(nn.Parameter(torch.zeros(D)), "mechanism_vector")   # log(a = 1.0)\n\n    def _init_state(self, e):\n        if self.training:\n            return torch.randn_like(e).mul(self.D ** -0.5)\n        B, S, D = e.shape\n        dim = torch.arange(D, device=e.device, dtype=torch.float32).view(1, 1, -1)\n        pos = torch.arange(S, device=e.device, dtype=torch.float32).view(1, -1, 1)\n        row = torch.arange(B, device=e.device, dtype=torch.float32).view(-1, 1, 1) * 0.037719\n        st = dim.expand(B, S, D).clone()\n        st.mul_(0.013579).add_(pos * 0.021713).add_(row).add_(0.123457).sin_().mul_(43758.5453123)\n        st.sub_(st.floor()).clamp_(1e-6, 1.0 - 1e-6).mul_(2.0).sub_(1.0).erfinv_().mul_(math.sqrt(2.0 / D))\n        return st.to(e.dtype)\n\n    def _inject(self, h, e):\n        dt = torch.nn.functional.softplus(self.dt_bias.float()).to(h.dtype)\n        decay = torch.exp(-dt * torch.exp(self.A_log.float()).to(h.dtype))\n        return h * decay + dt * (e @ R.cdt(self.w_in))\n\n    def _forward(self, tokens, seq):\n        bb = self.backbone\n        e = R.stack(bb, R.embed(bb, tokens), seq, range(self.P))\n        h = self._init_state(e)\n        rec = range(self.P, self.P + self.R)\n        for _ in range(self.T):\n            h = R.stack(bb, self._inject(h, e), seq, rec)\n        return R.stack(bb, h, seq, range(self.P + self.R, self.P + self.R + self.C))\n\n    def hidden(self, tokens, seq):\n        return self._forward(tokens, seq)\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self._forward(tokens, seq), tokens, loss_weight)\n\n\ndef make_model(cfg, backbone):\n    return Huginn(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 39,
        "end_line": 59,
        "content": _CONTENT,
    },
]
