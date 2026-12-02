"""Hrm.
HRM-Text, arXiv:2605.20613, 2026.




















"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""Hrm.\nHRM-Text, arXiv:2605.20613, 2026.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\n\nclass HRM(nn.Module):\n    H_CYCLES, L_CYCLES = 2, 3\n    BP_MIN, BP_MAX, BP_WARMUP = 2, 5, 0.2\n\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        L = cfg.num_layers\n        self.h_blocks, self.l_blocks = range(0, L // 2), range(L // 2, L)\n        z = torch.empty(cfg.hidden_dim).normal_().fmod_(3.0).mul_(1.014762601732121)   # trunc_normal_init_(std=1)\n        self.register_buffer("zL_init", z.to(torch.bfloat16), persistent=True)        # bf16, as the repo\n\n    def bp_steps(self, ctx):\n        if ctx is None or not self.training:\n            return self.BP_MAX\n        warm = ctx.num_steps * self.BP_WARMUP\n        progress = min(1.0, ctx.step / warm) if warm > 0 else 1.0\n        return self.BP_MIN + int(progress * (self.BP_MAX - self.BP_MIN))\n\n    def _module(self, blocks, x, seq):\n        return R.rms_norm_np(R.stack(self.backbone, x, seq, blocks))\n\n    def _forward(self, tokens, seq, bp):\n        zH = R.embed(self.backbone, tokens)\n        zL = self.zL_init.to(zH.dtype).expand_as(zH)\n        h_bp = min(self.H_CYCLES, bp - 1)\n        l_bp = bp - h_bp\n        n_l = self.H_CYCLES * self.L_CYCLES\n        grad = torch.is_grad_enabled()\n        for i in range(self.H_CYCLES):\n            for k in range(i * self.L_CYCLES, (i + 1) * self.L_CYCLES):\n                with torch.set_grad_enabled(grad and k >= n_l - l_bp):\n                    zL = self._module(self.l_blocks, zL + zH, seq)\n            with torch.set_grad_enabled(grad and i >= self.H_CYCLES - h_bp):\n                zH = self._module(self.h_blocks, zH + zL, seq)\n        return zH\n\n    def hidden(self, tokens, seq):\n        return self._forward(tokens, seq, self.BP_MAX)\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self._forward(tokens, seq, self.bp_steps(ctx)), tokens, loss_weight)\n\n\ndef make_model(cfg, backbone):\n    return HRM(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 39,
        "end_line": 59,
        "content": _CONTENT,
    },
]
