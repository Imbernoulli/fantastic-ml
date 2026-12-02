"""token_replacement.

Chen et al., "Demystifying Training-Time Augmentation for Data-Constrained LM Pretraining", arXiv:2606.16246.

Plan: 4 of the 8 passes over the pool.
"""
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
    return O.MuonHRecipe(groups, ctx)


def _plan_full(ctx):
    return [ctx.batch_size] * ctx.num_steps


PLAN_SCALE = 0.5


def batch_sizes(ctx):
    plan = _plan_full(ctx)
    return plan[:max(1, round(PLAN_SCALE * len(plan)))]
