"""regularized_recipe.

Kim, Kotha, Liang & Hashimoto, "Pre-training under infinite compute", arXiv:2509.14786.

Per-size hyperparameters (Fig. 3):
150M / 300M / 600M / 1.4B: weight decay 0.8 / 1.6 / 3.2 / 3.2.
Size rows: 746.6M (d512) -> 600M; 2.04B (d768) -> 1.4B.
Both selected rows: peak learning rate 1e-3, weight decay 3.2.







"""
PEAK_LR, WEIGHT_DECAY, BETAS, EPS, CLIP, WARMUP = 1e-3, 3.2, (0.9, 0.95), 1e-8, 1.0, 0.01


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


def cosine_to_zero(peak, n, warmup):
    w = max(1, int(warmup * n))

    def lr(count):
        if count < w:
            return peak * count / w
        t = min(max(count - w, 0) / max(n - w, 1), 1.0)
        return peak * 0.5 * (1.0 + math.cos(math.pi * t))
    return lr


class AdamW(O.PluginOptimizer):
    """AdamW with decoupled weight decay (torch convention: p -= lr * wd * p) and global-norm clipping."""

    def __init__(self, groups, ctx):
        self.items = [pi for g in groups.values() for pi in g]
        self.decay = {id(pi.param): (pi.param.ndim >= 2 and pi.kind != "embedding") for pi in self.items}
        self.lr = cosine_to_zero(PEAK_LR, ctx.num_steps, WARMUP)
        self.state, self.count = {}, 0

    def params(self):
        return [pi.param for pi in self.items]

    @torch.no_grad()
    def step(self, step):
        ps = [p for p in self.params() if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in ps]))
        scale = torch.clamp(CLIP / (norm + 1e-6), max=1.0)
        lr = self.lr(self.count)
        t = self.count + 1
        b1, b2 = BETAS
        for p in ps:
            st = self.state.setdefault(p, {"m": torch.zeros_like(p), "v": torch.zeros_like(p)})
            g = p.grad * scale
            st["m"].mul_(b1).add_(g, alpha=1 - b1)
            st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
            if self.decay[id(p)]:
                p.mul_(1.0 - lr * WEIGHT_DECAY)
            denom = (st["v"] / (1 - b2 ** t)).sqrt_().add_(EPS)
            p.addcdiv_(st["m"], denom, value=-lr / (1 - b1 ** t))
        self.count += 1
        return {"lr": lr, "grad_norm": float(norm)}

    def state_dict(self):
        names = {pi.param: pi.name for pi in self.items}
        return {"count": self.count, "state": {names[p]: v for p, v in self.state.items()}}

    def load_state_dict(self, sd):
        by = {pi.name: pi.param for pi in self.items}
        self.count = sd["count"]
        self.state = {by[n]: v for n, v in sd["state"].items()}


PER_PARAMETER = False          # global-norm clipping needs every gradient


def build_optimizer(groups, ctx):
    return AdamW(groups, ctx)


TOKENS_PER_STEP = 64 * 4096


def batch_sizes(ctx):
    per = TOKENS_PER_STEP // ctx.seq_len
    total = ctx.batch_size * ctx.num_steps
    return [per] * (total // per) + ([total % per] if total % per else [])
