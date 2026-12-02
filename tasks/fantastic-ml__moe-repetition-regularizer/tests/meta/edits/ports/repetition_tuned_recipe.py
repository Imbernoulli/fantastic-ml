"""repetition_tuned_recipe.

Min, "Scaling Repeated-Data Pretraining: Batch Size, Regularization, and GPU-Time Tradeoffs", arXiv:2610.15965.

The paper's repetition-tuned recipe on the decoder's MuonH update: WSD schedule (100M-token warmup, 10% terminal
decay), z-loss 1e-5, embedding weight decay 0.3, and the batch size tuned together with the learning rate (x1/2, x2 steps) and the epoch count
by the paper's coordinate search (Sec. 3.1, App. A.2).

Plan: batch 64 x 4096 = 32 x 8192 tokens per step (the default batch; the search ended there), the decoder's
learning rate (x1), 8 passes over the pool.
"""
LR_SCALE = 1.0
PASSES = 8
TOKENS_PER_STEP = 64 * 4096
Z_LOSS = 1e-05
WARMUP_TOKENS, DECAY_FRAC = 100_000_000, 0.10


class Hooks(HK.Hooks):
    pass


class Trainer(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.dec = HK.HookedDecoder(backbone, Hooks())

    def loss(self, tokens, loss_weight, seq, ctx):
        h = self.dec.states(tokens, seq, ctx)
        return HK.lm_loss(self.backbone, h, HK.next_labels(tokens), loss_weight, z_loss=Z_LOSS)

    def hidden(self, tokens, seq):
        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)


def make_model(cfg, backbone):
    return Trainer(cfg, backbone)


def cosine_to_zero(peak, n, warmup=0.01):
    w = max(1, int(warmup * n))

    def lr(count):
        if count < w:
            return peak * count / w
        t = min(max(count - w, 0) / max(n - w, 1), 1.0)
        return peak * 0.5 * (1.0 + math.cos(math.pi * t))
    return lr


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


EMBEDDING_WD = 0.3


class Recipe(O.MuonHRecipe):
    """The decoder's MuonH update with this recipe's learning-rate schedule (both learning-rate groups)."""

    def __init__(self, groups, ctx):
        super().__init__(groups, ctx)
        n = ctx.num_steps
        if SCHEDULE == "cosine":
            self.lr = cosine_to_zero(self.cfg.learning_rate * LR_SCALE, n)
            self.adam_lr = cosine_to_zero(self.cfg.adam_lr * LR_SCALE, n)
        else:
            w = round(WARMUP_TOKENS / TOKENS_PER_STEP)
            self.lr = wsd(self.cfg.learning_rate * LR_SCALE, n, w, DECAY_FRAC)
            self.adam_lr = wsd(self.cfg.adam_lr * LR_SCALE, n, w, DECAY_FRAC)


SCHEDULE = 'wsd'
PER_PARAMETER = True


class EmbeddingDecayRecipe(Recipe):
    def __init__(self, groups, ctx):
        super().__init__(groups, ctx)
        self._embedding = [pi.param for pi in groups["adam"] if pi.kind == "embedding"]

    @torch.no_grad()
    def step(self, step):
        out = super().step(step)
        lr = self.adam_lr(self.count - 1)
        factor = max(0.0, 1.0 - lr * EMBEDDING_WD)
        for p in self._embedding:
            p.mul_(factor)
        return out


def build_optimizer(groups, ctx):
    return EmbeddingDecayRecipe(groups, ctx)


def batch_sizes(ctx):
    per = TOKENS_PER_STEP // ctx.seq_len
    total = int(PASSES / ctx.extra.get("repeat", 8) * ctx.batch_size * ctx.num_steps) // per * per
    return [per] * (total // per)
