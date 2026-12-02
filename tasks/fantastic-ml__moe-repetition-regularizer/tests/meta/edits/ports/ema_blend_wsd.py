"""ema_blend (WSD).

Mandal et al., "q0: Primitives for Hyper-Epoch Pretraining", arXiv:2606.03938.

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
START, EVERY, DECAY, FINAL_W = 0.9, 10, 0.95, 0.6


class Hooks(HK.Hooks):
    pass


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


class EMABlend(O.PluginOptimizer):
    def __init__(self, groups, ctx):
        self.inner = Recipe(groups, ctx)
        self.n = ctx.num_steps
        self.start = int(START * self.n)
        self.shadow = None

    def params(self):
        return self.inner.params()

    @torch.no_grad()
    def step(self, step):
        info = self.inner.step(step)
        done = step + 1                                   # updates applied so far
        if done == self.start or (self.shadow is None and done > self.start):
            self.shadow = [p.detach().clone() for p in self.params()]
        elif self.shadow is not None and (done - self.start) % EVERY == 0:
            for s, p in zip(self.shadow, self.params()):
                s.lerp_(p, 1.0 - DECAY)
        return info

    @torch.no_grad()
    def finalize(self):
        if self.shadow is not None:
            for s, p in zip(self.shadow, self.params()):
                p.mul_(FINAL_W).add_(s, alpha=1.0 - FINAL_W)

    def state_dict(self):
        return {"inner": self.inner.state_dict(), "shadow": self.shadow}

    def load_state_dict(self, sd):
        self.inner.load_state_dict(sd["inner"])
        self.shadow = sd["shadow"]


PER_PARAMETER = True


def build_optimizer(groups, ctx):
    return EMABlend(groups, ctx)


def _plan_full(ctx):
    return [ctx.batch_size] * ctx.num_steps


PLAN_SCALE = 0.5


def batch_sizes(ctx):
    plan = _plan_full(ctx)
    return plan[:max(1, round(PLAN_SCALE * len(plan)))]
