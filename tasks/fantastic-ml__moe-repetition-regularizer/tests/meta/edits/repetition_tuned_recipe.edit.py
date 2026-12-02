"""repetition_tuned_recipe.

Min, "Scaling Repeated-Data Pretraining: Batch Size, Regularization, and GPU-Time Tradeoffs", arXiv:2610.15965.

The paper's repetition-tuned recipe on the decoder's MuonH update: WSD schedule (100M-token warmup, 10% terminal
decay), z-loss 1e-5, embedding weight decay 0.3, and the batch size tuned together with the learning rate (x1/2, x2 steps) and the epoch count
by the paper's coordinate search (Sec. 3.1, App. A.2).

Plan: batch 64 x 4096 = 32 x 8192 tokens per step (the default batch; the search ended there), the decoder's
learning rate (x1), 8 passes over the pool.


"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""repetition_tuned_recipe.\n\nMin, "Scaling Repeated-Data Pretraining: Batch Size, Regularization, and GPU-Time Tradeoffs", arXiv:2610.15965.\n\nThe paper\'s repetition-tuned recipe on the decoder\'s MuonH update: WSD schedule (100M-token warmup, 10% terminal\ndecay), z-loss 1e-5, embedding weight decay 0.3, and the batch size tuned together with the learning rate (x1/2, x2 steps) and the epoch count\nby the paper\'s coordinate search (Sec. 3.1, App. A.2).\n\nPlan: batch 64 x 4096 = 32 x 8192 tokens per step (the default batch; the search ended there), the decoder\'s\nlearning rate (x1), 8 passes over the pool.\n"""\nLR_SCALE = 1.0\nPASSES = 8\nTOKENS_PER_STEP = 64 * 4096\nZ_LOSS = 1e-05\nWARMUP_TOKENS, DECAY_FRAC = 100_000_000, 0.10\n\n\nclass Hooks(HK.Hooks):\n    pass\n\n\nclass Trainer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.dec = HK.HookedDecoder(backbone, Hooks())\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        h = self.dec.states(tokens, seq, ctx)\n        return HK.lm_loss(self.backbone, h, HK.next_labels(tokens), loss_weight, z_loss=Z_LOSS)\n\n    def hidden(self, tokens, seq):\n        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)\n\n\ndef make_model(cfg, backbone):\n    return Trainer(cfg, backbone)\n\n\ndef cosine_to_zero(peak, n, warmup=0.01):\n    w = max(1, int(warmup * n))\n\n    def lr(count):\n        if count < w:\n            return peak * count / w\n        t = min(max(count - w, 0) / max(n - w, 1), 1.0)\n        return peak * 0.5 * (1.0 + math.cos(math.pi * t))\n    return lr\n\n\ndef wsd(peak, n, warmup_steps, decay_frac):\n    w = min(max(1, warmup_steps), n)\n    d = max(1, int(round(decay_frac * n)))\n\n    def lr(count):\n        if count < w:\n            return peak * count / w\n        if count < n - d:\n            return peak\n        return peak * max(n - count, 0) / d\n    return lr\n\n\nEMBEDDING_WD = 0.3\n\n\nclass Recipe(O.MuonHRecipe):\n    """The decoder\'s MuonH update with this recipe\'s learning-rate schedule (both learning-rate groups)."""\n\n    def __init__(self, groups, ctx):\n        super().__init__(groups, ctx)\n        n = ctx.num_steps\n        if SCHEDULE == "cosine":\n            self.lr = cosine_to_zero(self.cfg.learning_rate * LR_SCALE, n)\n            self.adam_lr = cosine_to_zero(self.cfg.adam_lr * LR_SCALE, n)\n        else:\n            w = round(WARMUP_TOKENS / TOKENS_PER_STEP)\n            self.lr = wsd(self.cfg.learning_rate * LR_SCALE, n, w, DECAY_FRAC)\n            self.adam_lr = wsd(self.cfg.adam_lr * LR_SCALE, n, w, DECAY_FRAC)\n\n\nSCHEDULE = \'wsd\'\nPER_PARAMETER = True\n\n\nclass EmbeddingDecayRecipe(Recipe):\n    def __init__(self, groups, ctx):\n        super().__init__(groups, ctx)\n        self._embedding = [pi.param for pi in groups["adam"] if pi.kind == "embedding"]\n\n    @torch.no_grad()\n    def step(self, step):\n        out = super().step(step)\n        lr = self.adam_lr(self.count - 1)\n        factor = max(0.0, 1.0 - lr * EMBEDDING_WD)\n        for p in self._embedding:\n            p.mul_(factor)\n        return out\n\n\ndef build_optimizer(groups, ctx):\n    return EmbeddingDecayRecipe(groups, ctx)\n\n\ndef batch_sizes(ctx):\n    per = TOKENS_PER_STEP // ctx.seq_len\n    total = int(PASSES / ctx.extra.get("repeat", 8) * ctx.batch_size * ctx.num_steps) // per * per\n    return [per] * (total // per)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 46,
        "end_line": 84,
        "content": _CONTENT,
    },
]
