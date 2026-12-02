"""ema_blend (WSD).

Mandal et al., "q0: Primitives for Hyper-Epoch Pretraining", arXiv:2606.03938.

Plan: 4 of the 8 passes over the pool.

Schedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.


"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""ema_blend (WSD).\n\nMandal et al., "q0: Primitives for Hyper-Epoch Pretraining", arXiv:2606.03938.\n\nPlan: 4 of the 8 passes over the pool.\n\nSchedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.\n"""\n\n\nWARMUP_TOKENS, TOKENS_PER_STEP, DECAY_FRAC = 100_000_000, 32 * 8192, 0.10\n\n\ndef wsd(peak, n, warmup_steps, decay_frac):\n    w = min(max(1, warmup_steps), n)\n    d = max(1, int(round(decay_frac * n)))\n    def lr(count):\n        if count < w:\n            return peak * count / w\n        if count < n - d:\n            return peak\n        return peak * max(n - count, 0) / d\n    return lr\n\n\nclass Recipe(O.MuonHRecipe):\n    def __init__(self, groups, ctx):\n        super().__init__(groups, ctx)\n        w = round(WARMUP_TOKENS / TOKENS_PER_STEP)\n        self.lr = wsd(self.cfg.learning_rate, ctx.num_steps, w, DECAY_FRAC)\n        self.adam_lr = wsd(self.cfg.adam_lr, ctx.num_steps, w, DECAY_FRAC)\nSTART, EVERY, DECAY, FINAL_W = 0.9, 10, 0.95, 0.6\n\n\nclass Hooks(HK.Hooks):\n    pass\n\n\nclass Trainer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.dec = HK.HookedDecoder(backbone, Hooks())\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        h = self.dec.states(tokens, seq, ctx)\n        return HK.lm_loss(self.backbone, h, HK.next_labels(tokens), loss_weight)\n\n    def hidden(self, tokens, seq):\n        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)\n\n\ndef make_model(cfg, backbone):\n    return Trainer(cfg, backbone)\n\n\nclass EMABlend(O.PluginOptimizer):\n    def __init__(self, groups, ctx):\n        self.inner = Recipe(groups, ctx)\n        self.n = ctx.num_steps\n        self.start = int(START * self.n)\n        self.shadow = None\n\n    def params(self):\n        return self.inner.params()\n\n    @torch.no_grad()\n    def step(self, step):\n        info = self.inner.step(step)\n        done = step + 1                                   # updates applied so far\n        if done == self.start or (self.shadow is None and done > self.start):\n            self.shadow = [p.detach().clone() for p in self.params()]\n        elif self.shadow is not None and (done - self.start) % EVERY == 0:\n            for s, p in zip(self.shadow, self.params()):\n                s.lerp_(p, 1.0 - DECAY)\n        return info\n\n    @torch.no_grad()\n    def finalize(self):\n        if self.shadow is not None:\n            for s, p in zip(self.shadow, self.params()):\n                p.mul_(FINAL_W).add_(s, alpha=1.0 - FINAL_W)\n\n    def state_dict(self):\n        return {"inner": self.inner.state_dict(), "shadow": self.shadow}\n\n    def load_state_dict(self, sd):\n        self.inner.load_state_dict(sd["inner"])\n        self.shadow = sd["shadow"]\n\n\nPER_PARAMETER = True\n\n\ndef build_optimizer(groups, ctx):\n    return EMABlend(groups, ctx)\n\n\ndef _plan_full(ctx):\n    return [ctx.batch_size] * ctx.num_steps\n\n\nPLAN_SCALE = 0.5\n\n\ndef batch_sizes(ctx):\n    plan = _plan_full(ctx)\n    return plan[:max(1, round(PLAN_SCALE * len(plan)))]\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 46,
        "end_line": 84,
        "content": _CONTENT,
    },
]
