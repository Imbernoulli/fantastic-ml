"""default_wsd.

The default recipe with the warmup-stable-decay schedule (Hu et al., MiniCPM, arXiv:2404.06395;
Hagele et al., arXiv:2405.18392): 100M-token warmup, peak held, final 10% linear decay to zero, on both
learning-rate groups; everything else as the default recipe.

Plan: 8 of the 8 passes over the pool.


"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""default_wsd.\n\nThe default recipe with the warmup-stable-decay schedule (Hu et al., MiniCPM, arXiv:2404.06395;\nHagele et al., arXiv:2405.18392): 100M-token warmup, peak held, final 10% linear decay to zero, on both\nlearning-rate groups; everything else as the default recipe.\n\nPlan: 8 of the 8 passes over the pool.\n"""\nWARMUP_TOKENS, TOKENS_PER_STEP, DECAY_FRAC = 100_000_000, 32 * 8192, 0.10\n\n\nclass Hooks(HK.Hooks):\n    pass\n\n\nclass Trainer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.dec = HK.HookedDecoder(backbone, Hooks())\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        h = self.dec.states(tokens, seq, ctx)\n        return HK.lm_loss(self.backbone, h, HK.next_labels(tokens), loss_weight)\n\n    def hidden(self, tokens, seq):\n        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)\n\n\ndef make_model(cfg, backbone):\n    return Trainer(cfg, backbone)\n\n\ndef wsd(peak, n, warmup_steps, decay_frac):\n    w = min(max(1, warmup_steps), n)\n    d = max(1, int(round(decay_frac * n)))\n    def lr(count):\n        if count < w:\n            return peak * count / w\n        if count < n - d:\n            return peak\n        return peak * max(n - count, 0) / d\n    return lr\n\n\nclass Recipe(O.MuonHRecipe):\n    def __init__(self, groups, ctx):\n        super().__init__(groups, ctx)\n        w = round(WARMUP_TOKENS / TOKENS_PER_STEP)\n        self.lr = wsd(self.cfg.learning_rate, ctx.num_steps, w, DECAY_FRAC)\n        self.adam_lr = wsd(self.cfg.adam_lr, ctx.num_steps, w, DECAY_FRAC)\n\n\nPER_PARAMETER = True\n\ndef build_optimizer(groups, ctx):\n    return Recipe(groups, ctx)\n\n\ndef batch_sizes(ctx):\n    return [ctx.batch_size] * ctx.num_steps\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 46,
        "end_line": 84,
        "content": _CONTENT,
    },
]
