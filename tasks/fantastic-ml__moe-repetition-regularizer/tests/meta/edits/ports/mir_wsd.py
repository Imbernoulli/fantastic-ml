"""mir (WSD).

Xu et al., "Data-Constrained Language Model Pretraining: Improved Regularization and Scaling Laws", arXiv:2606.06888.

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
MASK_TOKEN = 128002
MASK_MAX = 0.5
AUX_WEIGHT = 0.4
LTR = 8
ATTN_DROPOUT = 0.1
PLAN_FRACTION = 0.49


class Hooks(HK.Hooks):
    def branch(self, y, kind, layer, ctx):
        return F.dropout(y, ATTN_DROPOUT, training=True) if kind == "attn" else y


class Trainer(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.dec = HK.HookedDecoder(backbone, Hooks())

    def loss(self, tokens, loss_weight, seq, ctx):
        labels = HK.next_labels(tokens)
        main = HK.lm_loss(self.backbone, self.dec.states(tokens, seq, ctx), labels, loss_weight)
        B, S = tokens.shape
        r = torch.rand(B, 1, device=tokens.device) * MASK_MAX
        m = torch.rand(B, S, device=tokens.device) < r
        m[:, :LTR] = False
        xm = torch.where(m, torch.full_like(tokens, MASK_TOKEN), tokens)
        aux = HK.lm_loss(self.backbone, self.dec.states(xm, seq, ctx), labels, loss_weight)
        return main + AUX_WEIGHT * aux

    def hidden(self, tokens, seq):
        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)


def make_model(cfg, backbone):
    return Trainer(cfg, backbone)


PER_PARAMETER = True


def build_optimizer(groups, ctx):
    return Recipe(groups, ctx)


def batch_sizes(ctx):
    return [ctx.batch_size] * int(PLAN_FRACTION * ctx.num_steps)
