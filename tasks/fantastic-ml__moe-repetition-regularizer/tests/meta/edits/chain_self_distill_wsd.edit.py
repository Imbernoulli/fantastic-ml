"""chain_self_distill (WSD).

Mandal et al., "q0: Primitives for Hyper-Epoch Pretraining", arXiv:2606.03938.

Plan: 4 of the 8 passes over the pool.

Schedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.


"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""chain_self_distill (WSD).\n\nMandal et al., "q0: Primitives for Hyper-Epoch Pretraining", arXiv:2606.03938.\n\nPlan: 4 of the 8 passes over the pool.\n\nSchedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.\n"""\n\n\nWARMUP_TOKENS, TOKENS_PER_STEP, DECAY_FRAC = 100_000_000, 32 * 8192, 0.10\n\n\ndef wsd(peak, n, warmup_steps, decay_frac):\n    w = min(max(1, warmup_steps), n)\n    d = max(1, int(round(decay_frac * n)))\n    def lr(count):\n        if count < w:\n            return peak * count / w\n        if count < n - d:\n            return peak\n        return peak * max(n - count, 0) / d\n    return lr\n\n\nclass Recipe(O.MuonHRecipe):\n    def __init__(self, groups, ctx):\n        super().__init__(groups, ctx)\n        w = round(WARMUP_TOKENS / TOKENS_PER_STEP)\n        self.lr = wsd(self.cfg.learning_rate, ctx.num_steps, w, DECAY_FRAC)\n        self.adam_lr = wsd(self.cfg.adam_lr, ctx.num_steps, w, DECAY_FRAC)\nfrom moe_lm.model import Transformer\n\nALPHA, TEMP = 0.45, 1.2\nEPOCHS_PER_CYCLE = 2.0\n\n\nclass Hooks(HK.Hooks):\n    pass\n\n\nclass Trainer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.cfg = cfg\n        self.dec = HK.HookedDecoder(backbone, Hooks())\n        self._teacher = []                 # [frozen snapshot] -- a plain list: not a registered submodule\n        self._cycle = 0\n\n    @torch.no_grad()\n    def _snapshot(self):\n        bb = self.backbone\n        if not self._teacher:\n            with torch.device(bb.token_embed.device):\n                t = Transformer(self.cfg, remat=False)\n            t.to(dtype=bb.token_embed.dtype)\n            t.eval()\n            for p in t.parameters():\n                p.requires_grad_(False)\n            self._teacher.append(t)\n        self._teacher[0].load_state_dict(bb.state_dict())\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        cycle = int(ctx.extra.get("epoch", 0.0) // EPOCHS_PER_CYCLE)\n        if cycle > self._cycle:            # a cycle ended before this step: snapshot the current weights\n            self._cycle = cycle\n            self._snapshot()\n        h = self.dec.states(tokens, seq, ctx)\n        labels = HK.next_labels(tokens)\n        if not self._teacher:\n            return HK.lm_loss(self.backbone, h, labels, loss_weight)\n        t = self._teacher[0]\n        with torch.no_grad():\n            ht = HK.HookedDecoder(t).states(tokens, seq)\n        return HK.distill_loss(self.backbone, h, t, ht, labels, loss_weight, ALPHA, TEMP)\n\n    def hidden(self, tokens, seq):\n        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)\n\n\ndef make_model(cfg, backbone):\n    return Trainer(cfg, backbone)\n\n\nPER_PARAMETER = True\n\n\ndef build_optimizer(groups, ctx):\n    return Recipe(groups, ctx)\n\n\ndef _plan_full(ctx):\n    r = float(ctx.extra.get("repeat", 1))\n    frac = 0.97 / (1.0 + max(r - 2.0, 0.0) / (3.0 * r))\n    return [ctx.batch_size] * int(frac * ctx.num_steps)\n\n\nPLAN_SCALE = 0.6443298969072164\n\n\ndef batch_sizes(ctx):\n    plan = _plan_full(ctx)\n    return plan[:max(1, round(PLAN_SCALE * len(plan)))]\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 46,
        "end_line": 84,
        "content": _CONTENT,
    },
]
