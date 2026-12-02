"""token_replacement (WSD).

Chen et al., "Demystifying Training-Time Augmentation for Data-Constrained LM Pretraining", arXiv:2606.16246.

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
RATE = 0.15
N_REGULAR = 128000


class Hooks(HK.Hooks):
    pass


class Trainer(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.dec = HK.HookedDecoder(backbone, Hooks())

    def loss(self, tokens, loss_weight, seq, ctx):
        repl = torch.randint(0, N_REGULAR, tokens.shape, device=tokens.device)
        x = torch.where(torch.rand(tokens.shape, device=tokens.device) < RATE, repl, tokens)
        h = self.dec.states(x, seq, ctx)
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
