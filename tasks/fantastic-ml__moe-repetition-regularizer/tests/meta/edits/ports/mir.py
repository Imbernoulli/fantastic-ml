"""mir.

Xu et al., "Data-Constrained Language Model Pretraining: Improved Regularization and Scaling Laws", arXiv:2606.06888.











"""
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
    return O.MuonHRecipe(groups, ctx)


def batch_sizes(ctx):
    return [ctx.batch_size] * int(PLAN_FRACTION * ctx.num_steps)
