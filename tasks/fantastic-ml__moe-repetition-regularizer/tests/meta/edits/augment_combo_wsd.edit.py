"""augment_combo (WSD).

Chen et al., "Demystifying Training-Time Augmentation for Data-Constrained LM Pretraining", arXiv:2606.16246.

Plan: 6 of the 8 passes over the pool.

Schedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.


"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""augment_combo (WSD).\n\nChen et al., "Demystifying Training-Time Augmentation for Data-Constrained LM Pretraining", arXiv:2606.16246.\n\nPlan: 6 of the 8 passes over the pool.\n\nSchedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.\n"""\n\n\nWARMUP_TOKENS, TOKENS_PER_STEP, DECAY_FRAC = 100_000_000, 32 * 8192, 0.10\n\n\ndef wsd(peak, n, warmup_steps, decay_frac):\n    w = min(max(1, warmup_steps), n)\n    d = max(1, int(round(decay_frac * n)))\n    def lr(count):\n        if count < w:\n            return peak * count / w\n        if count < n - d:\n            return peak\n        return peak * max(n - count, 0) / d\n    return lr\n\n\nclass Recipe(O.MuonHRecipe):\n    def __init__(self, groups, ctx):\n        super().__init__(groups, ctx)\n        w = round(WARMUP_TOKENS / TOKENS_PER_STEP)\n        self.lr = wsd(self.cfg.learning_rate, ctx.num_steps, w, DECAY_FRAC)\n        self.adam_lr = wsd(self.cfg.adam_lr, ctx.num_steps, w, DECAY_FRAC)\nRANDOM_RATE = 0.05\nR2L_PROB = 0.5\nMAX_OFFSET = 5\nOFFSET_TEMP = 1.0\nN_REGULAR = 128000\nEOS = 128001\nCTRL_BASE = 128011              # <l2r>, <r2l>, <next_1> .. <next_5> = CTRL_BASE + 0 .. 6\n\n\nclass Hooks(HK.Hooks):\n    pass\n\n\nclass Trainer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.dec = HK.HookedDecoder(backbone, Hooks())\n\n    def views(self, tokens, loss_weight):\n        B, S = tokens.shape\n        dev = tokens.device\n        repl = torch.randint(0, N_REGULAR, tokens.shape, device=dev)\n        noisy = torch.where(torch.rand(tokens.shape, device=dev) < RANDOM_RATE, repl, tokens)\n        r2l = torch.rand(B, device=dev) < R2L_PROB\n        p = torch.exp(-torch.arange(MAX_OFFSET, device=dev, dtype=torch.float32) / OFFSET_TEMP)\n        off = torch.multinomial(p / p.sum(), B, replacement=True) + 1                      # [B] in 1..5\n        plain = (~r2l) & (off == 1)\n        clean = torch.where(r2l[:, None], tokens.flip(1), tokens)\n        src = torch.where(r2l[:, None], noisy.flip(1), noisy)\n        pos = torch.arange(S, device=dev)[None, :]\n        j = pos - 2 + off[:, None]                                  # the source index each position predicts\n        valid = (pos >= 1) & (j >= 0) & (j <= S - 1)\n        lab_p = torch.gather(clean, 1, j.clamp(0, S - 1))\n        ctrl_dir = CTRL_BASE + r2l.long()\n        ctrl_off = CTRL_BASE + 1 + off\n        x_p = torch.cat([ctrl_dir[:, None], ctrl_off[:, None], src[:, :S - 2]], dim=1)\n        x = torch.where(plain[:, None], noisy, x_p)\n        labels = torch.where(plain[:, None], HK.next_labels(tokens), lab_p)\n        weight = torch.where(plain[:, None], loss_weight, valid.to(loss_weight.dtype))\n        # attention: the plain view keeps the document segmentation, prefixed views see the whole window\n        seg_src = torch.where(plain[:, None], tokens, torch.zeros_like(tokens))\n        return x, labels, weight, SeqInfo.from_tokens(seg_src, EOS)\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        x, labels, weight, seq2 = self.views(tokens, loss_weight)\n        h = self.dec.states(x, seq2, ctx)\n        return HK.lm_loss(self.backbone, h, labels, weight)\n\n    def hidden(self, tokens, seq):\n        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)\n\n\ndef make_model(cfg, backbone):\n    return Trainer(cfg, backbone)\n\n\nPER_PARAMETER = True\n\n\ndef build_optimizer(groups, ctx):\n    return Recipe(groups, ctx)\n\n\ndef _plan_full(ctx):\n    return [ctx.batch_size] * ctx.num_steps\n\n\nPLAN_SCALE = 0.75\n\n\ndef batch_sizes(ctx):\n    plan = _plan_full(ctx)\n    return plan[:max(1, round(PLAN_SCALE * len(plan)))]\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 46,
        "end_line": 84,
        "content": _CONTENT,
    },
]
