"""gating_dropout (Gate-Expert-Drop) (WSD).

Liu et al., ICML 2022, arXiv:2205.14336.

With probability P per training step (one draw for the whole step, shared by every layer and
every GPU) the gating network and the routed experts are skipped: the tokens go straight to
what follows the routed experts.  The always-on shared expert is not gated and keeps running,
as the dense feed-forward sublayers do in the paper's model.  On the other steps the router
input is jittered, the paper's baseline (Fedus et al., arXiv:2101.03961), with this task's
validation-selected router-jitter strength eps = 0.4 (the lookup below returns 0.4 at the task's repeat 8).

Plan: 4 of the 8 passes over the pool.

Schedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.


"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""gating_dropout (Gate-Expert-Drop) (WSD).\n\nLiu et al., ICML 2022, arXiv:2205.14336.\n\nWith probability P per training step (one draw for the whole step, shared by every layer and\nevery GPU) the gating network and the routed experts are skipped: the tokens go straight to\nwhat follows the routed experts.  The always-on shared expert is not gated and keeps running,\nas the dense feed-forward sublayers do in the paper\'s model.  On the other steps the router\ninput is jittered, the paper\'s baseline (Fedus et al., arXiv:2101.03961), with this task\'s\nvalidation-selected router-jitter strength eps = 0.4 (the lookup below returns 0.4 at the task\'s repeat 8).\n\nPlan: 4 of the 8 passes over the pool.\n\nSchedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.\n"""\n\n\nWARMUP_TOKENS, TOKENS_PER_STEP, DECAY_FRAC = 100_000_000, 32 * 8192, 0.10\n\n\ndef wsd(peak, n, warmup_steps, decay_frac):\n    w = min(max(1, warmup_steps), n)\n    d = max(1, int(round(decay_frac * n)))\n    def lr(count):\n        if count < w:\n            return peak * count / w\n        if count < n - d:\n            return peak\n        return peak * max(n - count, 0) / d\n    return lr\n\n\nclass Recipe(O.MuonHRecipe):\n    def __init__(self, groups, ctx):\n        super().__init__(groups, ctx)\n        w = round(WARMUP_TOKENS / TOKENS_PER_STEP)\n        self.lr = wsd(self.cfg.learning_rate, ctx.num_steps, w, DECAY_FRAC)\n        self.adam_lr = wsd(self.cfg.adam_lr, ctx.num_steps, w, DECAY_FRAC)\nP = 0.2\nEPS_BY_R = {4: 0.2, 8: 0.4, 16: 0.4, 32: 0.4, 64: 0.4}\n\n\ndef by_repeat(table, repeat):\n    """Select the table entry nearest in log repetition count; ties use the larger count."""\n    r = max(float(repeat or 1), 1.0)\n    return table[min(table, key=lambda g: (abs(math.log2(g) - math.log2(r)), -g))]\n\n\nclass Hooks(HK.Hooks):\n    def __init__(self):\n        self._step, self._drop = None, False\n\n    def _dropped(self, ctx):\n        if ctx.step != self._step:\n            g = torch.Generator().manual_seed(1_000_003 + int(ctx.step))\n            self._step, self._drop = ctx.step, bool(torch.rand((), generator=g) < P)\n        return self._drop\n\n    def router_input(self, x, layer, ctx):\n        if self._dropped(ctx):\n            return x\n        eps = by_repeat(EPS_BY_R, ctx.extra.get("repeat"))\n        return x * torch.empty_like(x).uniform_(1.0 - eps, 1.0 + eps)\n\n    def branch(self, y, kind, layer, ctx):\n        if kind == "moe" and self._dropped(ctx):\n            return torch.zeros_like(y)\n        return y\n\n\nclass Trainer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.dec = HK.HookedDecoder(backbone, Hooks())\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        h = self.dec.states(tokens, seq, ctx)\n        return HK.lm_loss(self.backbone, h, HK.next_labels(tokens), loss_weight)\n\n    def hidden(self, tokens, seq):\n        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)\n\n\ndef make_model(cfg, backbone):\n    return Trainer(cfg, backbone)\n\n\nPER_PARAMETER = True\n\n\ndef build_optimizer(groups, ctx):\n    return Recipe(groups, ctx)\n\n\ndef _plan_full(ctx):\n    return [ctx.batch_size] * ctx.num_steps\n\n\nPLAN_SCALE = 0.5\n\n\ndef batch_sizes(ctx):\n    plan = _plan_full(ctx)\n    return plan[:max(1, round(PLAN_SCALE * len(plan)))]\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 46,
        "end_line": 84,
        "content": _CONTENT,
    },
]
