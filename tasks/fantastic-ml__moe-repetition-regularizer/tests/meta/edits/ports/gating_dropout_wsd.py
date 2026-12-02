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
P = 0.2
EPS_BY_R = {4: 0.2, 8: 0.4, 16: 0.4, 32: 0.4, 64: 0.4}


def by_repeat(table, repeat):
    """Select the table entry nearest in log repetition count; ties use the larger count."""
    r = max(float(repeat or 1), 1.0)
    return table[min(table, key=lambda g: (abs(math.log2(g) - math.log2(r)), -g))]


class Hooks(HK.Hooks):
    def __init__(self):
        self._step, self._drop = None, False

    def _dropped(self, ctx):
        if ctx.step != self._step:
            g = torch.Generator().manual_seed(1_000_003 + int(ctx.step))
            self._step, self._drop = ctx.step, bool(torch.rand((), generator=g) < P)
        return self._drop

    def router_input(self, x, layer, ctx):
        if self._dropped(ctx):
            return x
        eps = by_repeat(EPS_BY_R, ctx.extra.get("repeat"))
        return x * torch.empty_like(x).uniform_(1.0 - eps, 1.0 + eps)

    def branch(self, y, kind, layer, ctx):
        if kind == "moe" and self._dropped(ctx):
            return torch.zeros_like(y)
        return y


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
