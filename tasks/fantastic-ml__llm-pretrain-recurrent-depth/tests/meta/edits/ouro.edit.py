"""Ouro.
Zhu et al., "Scaling Latent Reasoning via Looped Language Models", arXiv:2510.25741, 2025.























"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""Ouro.\nZhu et al., "Scaling Latent Reasoning via Looped Language Models", arXiv:2510.25741, 2025.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\n\nclass Ouro(nn.Module):\n    T = 4\n    BETA = 0.05\n\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        D = cfg.hidden_dim\n        self.gate_w = R.tag(nn.Parameter(torch.randn(D, 1) * 0.02), "mechanism_vector")\n        self.gate_b = R.tag(nn.Parameter(torch.zeros(1)), "mechanism_vector")\n\n    def _steps(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        outs = []\n        for t in range(self.T):\n            x = R.stack(bb, x, seq)\n            outs.append(x)                       # raw state after application t\n            if t < self.T - 1:\n                x = R.final(bb, x)               # the normed state feeds the next application\n        return outs\n\n    def hidden(self, tokens, seq):\n        return self._steps(tokens, seq)[-1]      # return the final iterate\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        bb = self.backbone\n        losses, lambdas = [], []\n        for h in self._steps(tokens, seq):\n            losses.append(R.token_nll(bb, h, tokens))\n            n = R.final(bb, h)\n            lambdas.append(torch.sigmoid((n @ R.cdt(self.gate_w)).squeeze(-1).float() + self.gate_b.float()))\n        remaining = torch.ones_like(lambdas[0])\n        q = []\n        for t in range(self.T):\n            if t < self.T - 1:\n                q.append(lambdas[t] * remaining)\n                remaining = remaining * (1.0 - lambdas[t])\n            else:\n                q.append(remaining)\n        q = torch.stack(q, 0)\n        per_tok = (q * torch.stack(losses, 0)).sum(0) + self.BETA * (q * torch.log(q.clamp_min(1e-9))).sum(0)\n        return (per_tok * loss_weight.float()).sum()\n\n\ndef make_model(cfg, backbone):\n    return Ouro(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 39,
        "end_line": 59,
        "content": _CONTENT,
    },
]
