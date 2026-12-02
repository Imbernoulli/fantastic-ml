"""chain_self_distill (WSD).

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
from moe_lm.model import Transformer

ALPHA, TEMP = 0.45, 1.2
EPOCHS_PER_CYCLE = 2.0


class Hooks(HK.Hooks):
    pass


class Trainer(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg
        self.dec = HK.HookedDecoder(backbone, Hooks())
        self._teacher = []                 # [frozen snapshot] -- a plain list: not a registered submodule
        self._cycle = 0

    @torch.no_grad()
    def _snapshot(self):
        bb = self.backbone
        if not self._teacher:
            with torch.device(bb.token_embed.device):
                t = Transformer(self.cfg, remat=False)
            t.to(dtype=bb.token_embed.dtype)
            t.eval()
            for p in t.parameters():
                p.requires_grad_(False)
            self._teacher.append(t)
        self._teacher[0].load_state_dict(bb.state_dict())

    def loss(self, tokens, loss_weight, seq, ctx):
        cycle = int(ctx.extra.get("epoch", 0.0) // EPOCHS_PER_CYCLE)
        if cycle > self._cycle:            # a cycle ended before this step: snapshot the current weights
            self._cycle = cycle
            self._snapshot()
        h = self.dec.states(tokens, seq, ctx)
        labels = HK.next_labels(tokens)
        if not self._teacher:
            return HK.lm_loss(self.backbone, h, labels, loss_weight)
        t = self._teacher[0]
        with torch.no_grad():
            ht = HK.HookedDecoder(t).states(tokens, seq)
        return HK.distill_loss(self.backbone, h, t, ht, labels, loss_weight, ALPHA, TEMP)

    def hidden(self, tokens, seq):
        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)


def make_model(cfg, backbone):
    return Trainer(cfg, backbone)


PER_PARAMETER = True


def build_optimizer(groups, ctx):
    return Recipe(groups, ctx)


def _plan_full(ctx):
    r = float(ctx.extra.get("repeat", 1))
    frac = 0.97 / (1.0 + max(r - 2.0, 0.0) / (3.0 * r))
    return [ctx.batch_size] * int(frac * ctx.num_steps)


PLAN_SCALE = 0.6443298969072164


def batch_sizes(ctx):
    plan = _plan_full(ctx)
    return plan[:max(1, round(PLAN_SCALE * len(plan)))]
