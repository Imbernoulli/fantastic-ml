"""gating_dropout (Gate-Expert-Drop).

Liu et al., ICML 2022, arXiv:2205.14336.

With probability P per training step (one draw for the whole step, shared by every layer and
every GPU) the gating network and the routed experts are skipped: the tokens go straight to
what follows the routed experts.  The always-on shared expert is not gated and keeps running,
as the dense feed-forward sublayers do in the paper's model.  On the other steps the router
input is jittered, the paper's baseline (Fedus et al., arXiv:2101.03961), with this task's
validation-selected router-jitter strength eps = 0.4 (the lookup below returns 0.4 at the task's repeat 8).

Plan: 4 of the 8 passes over the pool.
"""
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
    return O.MuonHRecipe(groups, ctx)


def _plan_full(ctx):
    return [ctx.batch_size] * ctx.num_steps


PLAN_SCALE = 0.5


def batch_sizes(ctx):
    plan = _plan_full(ctx)
    return plan[:max(1, round(PLAN_SCALE * len(plan)))]
