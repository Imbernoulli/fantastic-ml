"""augment_combo.

Chen et al., "Demystifying Training-Time Augmentation for Data-Constrained LM Pretraining", arXiv:2606.16246.

Plan: 6 of the 8 passes over the pool.
"""
RANDOM_RATE = 0.05
R2L_PROB = 0.5
MAX_OFFSET = 5
OFFSET_TEMP = 1.0
N_REGULAR = 128000
EOS = 128001
CTRL_BASE = 128011              # <l2r>, <r2l>, <next_1> .. <next_5> = CTRL_BASE + 0 .. 6


class Hooks(HK.Hooks):
    pass


class Trainer(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.dec = HK.HookedDecoder(backbone, Hooks())

    def views(self, tokens, loss_weight):
        B, S = tokens.shape
        dev = tokens.device
        repl = torch.randint(0, N_REGULAR, tokens.shape, device=dev)
        noisy = torch.where(torch.rand(tokens.shape, device=dev) < RANDOM_RATE, repl, tokens)
        r2l = torch.rand(B, device=dev) < R2L_PROB
        p = torch.exp(-torch.arange(MAX_OFFSET, device=dev, dtype=torch.float32) / OFFSET_TEMP)
        off = torch.multinomial(p / p.sum(), B, replacement=True) + 1                      # [B] in 1..5
        plain = (~r2l) & (off == 1)
        clean = torch.where(r2l[:, None], tokens.flip(1), tokens)
        src = torch.where(r2l[:, None], noisy.flip(1), noisy)
        pos = torch.arange(S, device=dev)[None, :]
        j = pos - 2 + off[:, None]                                  # the source index each position predicts
        valid = (pos >= 1) & (j >= 0) & (j <= S - 1)
        lab_p = torch.gather(clean, 1, j.clamp(0, S - 1))
        ctrl_dir = CTRL_BASE + r2l.long()
        ctrl_off = CTRL_BASE + 1 + off
        x_p = torch.cat([ctrl_dir[:, None], ctrl_off[:, None], src[:, :S - 2]], dim=1)
        x = torch.where(plain[:, None], noisy, x_p)
        labels = torch.where(plain[:, None], HK.next_labels(tokens), lab_p)
        weight = torch.where(plain[:, None], loss_weight, valid.to(loss_weight.dtype))
        # attention: the plain view keeps the document segmentation, prefixed views see the whole window
        seg_src = torch.where(plain[:, None], tokens, torch.zeros_like(tokens))
        return x, labels, weight, SeqInfo.from_tokens(seg_src, EOS)

    def loss(self, tokens, loss_weight, seq, ctx):
        x, labels, weight, seq2 = self.views(tokens, loss_weight)
        h = self.dec.states(x, seq2, ctx)
        return HK.lm_loss(self.backbone, h, labels, weight)

    def hidden(self, tokens, seq):
        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)


def make_model(cfg, backbone):
    return Trainer(cfg, backbone)


PER_PARAMETER = True


def build_optimizer(groups, ctx):
    return O.MuonHRecipe(groups, ctx)


def _plan_full(ctx):
    return [ctx.batch_size] * ctx.num_steps


PLAN_SCALE = 0.75


def batch_sizes(ctx):
    plan = _plan_full(ctx)
    return plan[:max(1, round(PLAN_SCALE * len(plan)))]
