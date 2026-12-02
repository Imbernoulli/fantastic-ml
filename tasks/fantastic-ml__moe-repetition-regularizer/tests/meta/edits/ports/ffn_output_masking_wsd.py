"""ffn_output_masking (FOM) (WSD).

Jha et al., "Data Scarcity and Model Sparsity: Mixtures-of-Experts Overfit More to Repeated Data", arXiv:2609.11917.

Strength: p = 0.1, the smallest value of the paper's grid {0.1, 0.2, 0.4} (Jha et al. sec. 4), fixed and not swept
on this task; the paper gives no per-repetition table,
and the lookup below returns 0.1 at the task's repeat 8.  The whole MLP output is masked, shared expert included.

Plan: 4 of the 8 passes over the pool.

Schedule: WSD (100M-token warmup, peak held, final 10% linear decay) on both learning-rate groups.
"""


WARMUP_TOKENS, TOKENS_PER_STEP, DECAY_FRAC = 100_000_000, 32 * 8192, 0.10


def wsd(peak, n, warmup_steps, decay_frac):
    w = min(max(1, warmup_steps), n)
    d = max(1, int(round(decay_frac * n)))
    def lr(count):
        if count < w:
            return peak * count / w
        if count < n - d:
            return peak
        return peak * max(n - count, 0) / d
    return lr


class Recipe(O.MuonHRecipe):
    def __init__(self, groups, ctx):
        super().__init__(groups, ctx)
        w = round(WARMUP_TOKENS / TOKENS_PER_STEP)
        self.lr = wsd(self.cfg.learning_rate, ctx.num_steps, w, DECAY_FRAC)
        self.adam_lr = wsd(self.cfg.adam_lr, ctx.num_steps, w, DECAY_FRAC)
P_BY_R = {4: 0.1, 8: 0.1, 16: 0.1, 32: 0.2, 64: 0.4}


def by_repeat(table, repeat):
    """Select the table entry nearest in log repetition count; ties use the larger count."""
    r = max(float(repeat or 1), 1.0)
    return table[min(table, key=lambda g: (abs(math.log2(g) - math.log2(r)), -g))]


class Hooks(HK.Hooks):
    def branch(self, y, kind, layer, ctx):
        if kind != "mlp":
            return y
        p = by_repeat(P_BY_R, ctx.extra.get("repeat"))
        keep = torch.rand(y.shape[0], y.shape[1], 1, device=y.device) >= p
        return y * keep.to(y.dtype)


class Trainer(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.dec = HK.HookedDecoder(backbone, Hooks())

    def loss(self, tokens, loss_weight, seq, ctx):
        h = self.dec.states(tokens, seq, ctx)
        return HK.lm_loss(self.backbone, h, HK.next_labels(tokens), loss_weight)

    def hidden(self, tokens, seq):
        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)


def make_model(cfg, backbone):
    return Trainer(cfg, backbone)


PER_PARAMETER = True


def build_optimizer(groups, ctx):
    return Recipe(groups, ctx)


def _plan_full(ctx):
    return [ctx.batch_size] * ctx.num_steps


PLAN_SCALE = 0.5


def batch_sizes(ctx):
    plan = _plan_full(ctx)
    return plan[:max(1, round(PLAN_SCALE * len(plan)))]
