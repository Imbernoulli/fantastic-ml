"""ema_blend.

Mandal et al., "q0: Primitives for Hyper-Epoch Pretraining", arXiv:2606.03938.

Plan: 4 of the 8 passes over the pool.


"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""ema_blend.\n\nMandal et al., "q0: Primitives for Hyper-Epoch Pretraining", arXiv:2606.03938.\n\nPlan: 4 of the 8 passes over the pool.\n"""\nSTART, EVERY, DECAY, FINAL_W = 0.9, 10, 0.95, 0.6\n\n\nclass Hooks(HK.Hooks):\n    pass\n\n\nclass Trainer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.dec = HK.HookedDecoder(backbone, Hooks())\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        h = self.dec.states(tokens, seq, ctx)\n        return HK.lm_loss(self.backbone, h, HK.next_labels(tokens), loss_weight)\n\n    def hidden(self, tokens, seq):\n        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)\n\n\ndef make_model(cfg, backbone):\n    return Trainer(cfg, backbone)\n\n\nclass EMABlend(O.PluginOptimizer):\n    def __init__(self, groups, ctx):\n        self.inner = O.MuonHRecipe(groups, ctx)\n        self.n = ctx.num_steps\n        self.start = int(START * self.n)\n        self.shadow = None\n\n    def params(self):\n        return self.inner.params()\n\n    @torch.no_grad()\n    def step(self, step):\n        info = self.inner.step(step)\n        done = step + 1                                   # updates applied so far\n        if done == self.start or (self.shadow is None and done > self.start):\n            self.shadow = [p.detach().clone() for p in self.params()]\n        elif self.shadow is not None and (done - self.start) % EVERY == 0:\n            for s, p in zip(self.shadow, self.params()):\n                s.lerp_(p, 1.0 - DECAY)\n        return info\n\n    @torch.no_grad()\n    def finalize(self):\n        if self.shadow is not None:\n            for s, p in zip(self.shadow, self.params()):\n                p.mul_(FINAL_W).add_(s, alpha=1.0 - FINAL_W)\n\n    def state_dict(self):\n        return {"inner": self.inner.state_dict(), "shadow": self.shadow}\n\n    def load_state_dict(self, sd):\n        self.inner.load_state_dict(sd["inner"])\n        self.shadow = sd["shadow"]\n\n\nPER_PARAMETER = True\n\n\ndef build_optimizer(groups, ctx):\n    return EMABlend(groups, ctx)\n\n\ndef _plan_full(ctx):\n    return [ctx.batch_size] * ctx.num_steps\n\n\nPLAN_SCALE = 0.5\n\n\ndef batch_sizes(ctx):\n    plan = _plan_full(ctx)\n    return plan[:max(1, round(PLAN_SCALE * len(plan)))]\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 46,
        "end_line": 84,
        "content": _CONTENT,
    },
]
