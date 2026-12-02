"""expert_output_masking (EOM) (WSD).

Jha et al., "Data Scarcity and Model Sparsity: Mixtures-of-Experts Overfit More to Repeated Data", arXiv:2609.11917.

Strength: p = 0.1, the smallest value of the paper's grid {0.1, 0.2, 0.4} (Jha et al. sec. 4), fixed and not swept
on this task; the paper gives no per-repetition table,
and the lookup below returns 0.1 at the task's repeat 8.  Only the routed experts' outputs are masked: the
always-on shared expert (absent from the paper's model) is not masked, so less is masked than in the paper.

Plan: 4 of the 8 passes over the pool.

Schedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.


"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""expert_output_masking (EOM) (WSD).\n\nJha et al., "Data Scarcity and Model Sparsity: Mixtures-of-Experts Overfit More to Repeated Data", arXiv:2609.11917.\n\nStrength: p = 0.1, the smallest value of the paper\'s grid {0.1, 0.2, 0.4} (Jha et al. sec. 4), fixed and not swept\non this task; the paper gives no per-repetition table,\nand the lookup below returns 0.1 at the task\'s repeat 8.  Only the routed experts\' outputs are masked: the\nalways-on shared expert (absent from the paper\'s model) is not masked, so less is masked than in the paper.\n\nPlan: 4 of the 8 passes over the pool.\n\nSchedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.\n"""\n\n\nWARMUP_TOKENS, TOKENS_PER_STEP, DECAY_FRAC = 100_000_000, 32 * 8192, 0.10\n\n\ndef wsd(peak, n, warmup_steps, decay_frac):\n    w = min(max(1, warmup_steps), n)\n    d = max(1, int(round(decay_frac * n)))\n    def lr(count):\n        if count < w:\n            return peak * count / w\n        if count < n - d:\n            return peak\n        return peak * max(n - count, 0) / d\n    return lr\n\n\nclass Recipe(O.MuonHRecipe):\n    def __init__(self, groups, ctx):\n        super().__init__(groups, ctx)\n        w = round(WARMUP_TOKENS / TOKENS_PER_STEP)\n        self.lr = wsd(self.cfg.learning_rate, ctx.num_steps, w, DECAY_FRAC)\n        self.adam_lr = wsd(self.cfg.adam_lr, ctx.num_steps, w, DECAY_FRAC)\nP_BY_R = {4: 0.1, 8: 0.1, 16: 0.2, 32: 0.4, 64: 0.4}\n\n\ndef by_repeat(table, repeat):\n    """Select the table entry nearest in log repetition count; ties use the larger count."""\n    r = max(float(repeat or 1), 1.0)\n    return table[min(table, key=lambda g: (abs(math.log2(g) - math.log2(r)), -g))]\n\n\nclass Hooks(HK.Hooks):\n    def slot_out(self, yk, sel, cw, layer, ctx):\n        p = by_repeat(P_BY_R, ctx.extra.get("repeat"))\n        keep = torch.rand(yk.shape[0], yk.shape[1], 1, device=yk.device) >= p\n        return yk * keep.to(yk.dtype)\n\n\nclass Trainer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.dec = HK.HookedDecoder(backbone, Hooks())\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        h = self.dec.states(tokens, seq, ctx)\n        return HK.lm_loss(self.backbone, h, HK.next_labels(tokens), loss_weight)\n\n    def hidden(self, tokens, seq):\n        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)\n\n\ndef make_model(cfg, backbone):\n    return Trainer(cfg, backbone)\n\n\nPER_PARAMETER = True\n\n\ndef build_optimizer(groups, ctx):\n    return Recipe(groups, ctx)\n\n\ndef _plan_full(ctx):\n    return [ctx.batch_size] * ctx.num_steps\n\n\nPLAN_SCALE = 0.5\n\n\ndef batch_sizes(ctx):\n    plan = _plan_full(ctx)\n    return plan[:max(1, round(PLAN_SCALE * len(plan)))]\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 46,
        "end_line": 84,
        "content": _CONTENT,
    },
]
