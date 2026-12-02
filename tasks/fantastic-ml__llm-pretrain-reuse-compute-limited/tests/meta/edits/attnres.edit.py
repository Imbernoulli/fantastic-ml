"""Attention Residuals — Kimi Team, arXiv:2603.15031 (2026).


































"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""Attention Residuals — Kimi Team, arXiv:2603.15031 (2026).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\n\nclass AttnRes(nn.Module):\n    # Pseudo-query step size: the pseudo-query is w = QUERY_SCALE * w\', with w\' the zero-initialised\n    # parameter. Adam moves w\' by a scale-free amount, so this multiplies the pseudo-queries\' effective\n    # learning rate by QUERY_SCALE and changes nothing else (same optimizer, schedule and other rates).\n    # The paper sets no separate rate for them (its variants share the baseline\'s hyperparameters,\n    # Sec. 5.1); 0.03 is the best of x3 / x1 / x0.1 / x0.03 on held-out loss.\n    QUERY_SCALE = 0.03\n\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        D, L = cfg.hidden_dim, cfg.num_layers\n        self.eps = cfg.layer_norm_eps\n        n_sites = 2 * L + 1\n        self.query = R.tag(nn.Parameter(torch.zeros(n_sites, D)), "mechanism_vector")\n        self.norm_weight = R.tag(nn.Parameter(torch.ones(n_sites, D)), "mechanism_vector")\n\n    def _mix(self, site, vals, rinv):\n        """sum_i softmax_i(w_site^T RMSNorm_site(v_i)) v_i over the sources so far."""\n        w = (self.QUERY_SCALE * self.query[site] * self.norm_weight[site]).to(vals[0].dtype)\n        logits = torch.stack([(v @ w).float() * r for v, r in zip(vals, rinv)], 0)     # [n, B, S]\n        a = torch.softmax(logits, 0).to(vals[0].dtype)\n        out = a[0][..., None] * vals[0]\n        for i in range(1, len(vals)):\n            out = out + a[i][..., None] * vals[i]\n        return out\n\n    def _add(self, vals, rinv, v):\n        vals.append(v)\n        rinv.append(torch.rsqrt(v.float().pow(2).mean(-1) + self.eps))\n\n    def hidden(self, tokens, seq):\n        bb = self.backbone\n        vals, rinv = [], []\n        self._add(vals, rinv, R.embed(bb, tokens))\n        site = 0\n        for blk in bb.blocks:\n            self._add(vals, rinv, R.attn_delta(blk, self._mix(site, vals, rinv), seq))\n            site += 1\n            self._add(vals, rinv, R.mlp_delta(blk, self._mix(site, vals, rinv))[0])\n            site += 1\n        return self._mix(site, vals, rinv)\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)\n\n\ndef make_model(cfg, backbone):\n    return AttnRes(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
