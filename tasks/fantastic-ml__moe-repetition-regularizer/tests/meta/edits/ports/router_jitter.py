"""router_jitter.

Fedus, Zoph & Shazeer, Switch Transformer, arXiv:2101.03961; Jha et al., arXiv:2609.11917.

Strength: eps = 0.4, selected on held-out validation loss from the paper's grid {0.1, 0.2, 0.4} (Jha et al. sec. 4)
at this plan; the paper gives no per-repetition table, and the lookup below returns 0.4 at the task's repeat 8.

Plan: 4 of the 8 passes over the pool.
"""
EPS_BY_R = {4: 0.2, 8: 0.4, 16: 0.4, 32: 0.4, 64: 0.4}


def by_repeat(table, repeat):
    """Select the table entry nearest in log repetition count; ties use the larger count."""
    r = max(float(repeat or 1), 1.0)
    return table[min(table, key=lambda g: (abs(math.log2(g) - math.log2(r)), -g))]


class Hooks(HK.Hooks):
    def router_input(self, x, layer, ctx):
        eps = by_repeat(EPS_BY_R, ctx.extra.get("repeat"))
        return x * torch.empty_like(x).uniform_(1.0 - eps, 1.0 + eps)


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
    return O.MuonHRecipe(groups, ctx)


def _plan_full(ctx):
    return [ctx.batch_size] * ctx.num_steps


PLAN_SCALE = 0.5


def batch_sizes(ctx):
    plan = _plan_full(ctx)
    return plan[:max(1, round(PLAN_SCALE * len(plan)))]
