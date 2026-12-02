"""T2Mlr.
Cai et al., "T2MLR: Transformer with Temporal Middle-Layer Recurrence", arXiv:2607.15178, 2026.






















































"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""T2Mlr.\nCai et al., "T2MLR: Transformer with Temporal Middle-Layer Recurrence", arXiv:2607.15178, 2026.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport math\n\nimport torch\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\n\ndef clamp_rescale(y, eps=1e-6, clamp=5.0):\n    """recurrent_residual_to_recurrent_cache_post_norm: detached 1/RMS, clamped to [1/5, 5]."""\n    yf = y.detach().float()\n    rms = torch.sqrt(torch.mean(yf * yf, dim=-1, keepdim=True) + eps)\n    return y * (1.0 / rms).clamp(min=1.0 / clamp, max=clamp).to(y.dtype)\n\n\ndef shift_reset(c, starts):\n    prev = torch.cat([torch.zeros_like(c[:, :1]), c[:, :-1]], dim=1)\n    return torch.where(starts[..., None], torch.zeros_like(prev), prev)\n\n\nclass T2MLR(nn.Module):\n    D_FORWARD = 16\n    D_BACKWARD = 4\n    PRELUDE_FRAC = 8.0 / 30.0\n    CACHE_RESIDUAL = True\n    EVAL = "recurrent"\n\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        L, D = cfg.num_layers, cfg.hidden_dim\n        self.L = L\n        p = int(round(self.PRELUDE_FRAC * L))\n        self.ls, self.le = p, L - p - 1                     # mixer before block ls; cache after block le\n        b = 1.0 / math.sqrt(D)\n        self.w_rec = R.tag(nn.Parameter(torch.empty(D, D).uniform_(-b, b)), "mechanism_matrix")\n        xs = math.sqrt(2.0 / (2 * D + D))                    # xavier normal, gain 1, Linear(2D -> D)\n        bb_ = 1.0 / math.sqrt(2 * D)\n        self.f_cur = R.tag(nn.Parameter(torch.randn(2 * D, D) * xs), "mechanism_matrix")\n        self.f_rec = R.tag(nn.Parameter(torch.randn(2 * D, D) * xs), "mechanism_matrix")\n        self.b_cur = R.tag(nn.Parameter(torch.empty(D).uniform_(-bb_, bb_)), "mechanism_vector")\n        self.b_rec = R.tag(nn.Parameter(torch.empty(D).uniform_(-bb_, bb_)), "mechanism_vector")\n        self.g_cur = R.tag(nn.Parameter(torch.zeros(1)), "mechanism_vector")\n        self.g_rec = R.tag(nn.Parameter(torch.zeros(1)), "mechanism_vector")\n\n    def mix(self, x, c):\n        r = c @ R.cdt(self.w_rec)\n        feats = torch.cat([x, r], dim=-1)\n        gr = torch.sigmoid(feats @ R.cdt(self.f_rec) + R.cdt(self.b_rec))\n        gc = torch.sigmoid(feats @ R.cdt(self.f_cur) + R.cdt(self.b_cur))\n        tr = torch.tanh(self.g_rec.float()).to(x.dtype)\n        tc = torch.tanh(self.g_cur.float()).to(x.dtype)\n        return x + r * gr * tr + x * gc * tc\n\n    def _mid(self):\n        return range(self.ls, self.le + 1)\n\n    def _jacobi(self, tokens, seq, d_forward, d_backward):\n        bb = self.backbone\n        starts = R.segment_start_mask(seq)\n        xs = R.stack(bb, R.embed(bb, tokens), seq, range(self.ls))\n        with torch.no_grad():                                 # seed: no mixer; detached (d_backward < d_forward)\n            c = shift_reset(R.stack(bb, xs, seq, self._mid()), starts)\n        for d in range(d_forward - 1):\n            grad = (d_forward - 1 - d) <= d_backward and torch.is_grad_enabled()\n            with torch.set_grad_enabled(grad):\n                out = R.stack(bb, self.mix(xs, c), seq, self._mid())\n                if self.CACHE_RESIDUAL:\n                    out = clamp_rescale(out + c)\n            if not grad:\n                out = out.detach()\n            c = shift_reset(out, starts)\n        return R.stack(bb, self.mix(xs, c), seq, range(self.ls, self.L))\n\n    def hidden(self, tokens, seq, d_forward=None):\n        return self._jacobi(tokens, seq, d_forward or self.D_FORWARD, self.D_BACKWARD)\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        h = self._jacobi(tokens, seq, self.D_FORWARD, self.D_BACKWARD)\n        return R.lm_loss_sum(self.backbone, h, tokens, loss_weight)\n\n    # ---- exact recurrence ----\n    def decode_init(self, batch, max_len, device):\n        bb = self.backbone\n        return {"kv": R.new_caches(bb, range(self.L), batch, max_len, device), "c": None}\n\n    def decode_step(self, tok, pos, seg_start, state):\n        bb = self.backbone\n        x = R.embed(bb, tok[:, None])\n        for i in range(self.ls):\n            x = R.block_step(bb, i, x, pos, seg_start, state["kv"][i])\n        if state["c"] is None:\n            c = torch.zeros_like(x)\n        else:\n            c = torch.where((seg_start == pos)[:, None, None], torch.zeros_like(state["c"]), state["c"])\n        x = self.mix(x, c)\n        for i in self._mid():\n            x = R.block_step(bb, i, x, pos, seg_start, state["kv"][i])\n        state["c"] = clamp_rescale(x + c) if self.CACHE_RESIDUAL else x\n        for i in range(self.le + 1, self.L):\n            x = R.block_step(bb, i, x, pos, seg_start, state["kv"][i])\n        return x[:, 0], state\n\n\ndef make_model(cfg, backbone):\n    return T2MLR(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 39,
        "end_line": 59,
        "content": _CONTENT,
    },
]
