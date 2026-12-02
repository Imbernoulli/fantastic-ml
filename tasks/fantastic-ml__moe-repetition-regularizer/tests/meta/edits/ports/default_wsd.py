"""default_wsd.

The default recipe with the warmup-stable-decay schedule (Hu et al., MiniCPM, arXiv:2404.06395;
Hagele et al., arXiv:2405.18392): 100M-token warmup, peak held, final 10% linear decay to zero, on both
learning-rate groups; everything else as the default recipe.

Plan: 8 of the 8 passes over the pool.
"""
WARMUP_TOKENS, TOKENS_PER_STEP, DECAY_FRAC = 100_000_000, 32 * 8192, 0.10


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


PER_PARAMETER = True

def build_optimizer(groups, ctx):
    return Recipe(groups, ctx)


def batch_sizes(ctx):
    return [ctx.batch_size] * ctx.num_steps
