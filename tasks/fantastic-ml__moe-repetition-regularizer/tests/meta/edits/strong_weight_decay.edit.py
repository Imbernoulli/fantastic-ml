"""strong_weight_decay.

Lovelace et al., "Prescriptive Scaling Laws for Data Constrained Training", arXiv:2605.01640.

Plan: 4 of the 8 passes over the pool.


"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""strong_weight_decay.\n\nLovelace et al., "Prescriptive Scaling Laws for Data Constrained Training", arXiv:2605.01640.\n\nPlan: 4 of the 8 passes over the pool.\n"""\nPEAK_LR, WEIGHT_DECAY, BETAS, EPS, CLIP, WARMUP, MIN_RATIO = 2e-4, 1.0, (0.9, 0.95), 1e-8, 1.0, 0.01, 0.1\nTOKENS_PER_STEP = 128 * 512\n\n\nclass Hooks(HK.Hooks):\n    pass\n\n\nclass Trainer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.dec = HK.HookedDecoder(backbone, Hooks())\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        h = self.dec.states(tokens, seq, ctx)\n        return HK.lm_loss(self.backbone, h, HK.next_labels(tokens), loss_weight)\n\n    def hidden(self, tokens, seq):\n        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)\n\n\ndef make_model(cfg, backbone):\n    return Trainer(cfg, backbone)\n\n\ndef cosine_to_floor(peak, n, warmup):\n    w = max(1, int(warmup * n))\n\n    def lr(count):\n        if count < w:\n            return peak * count / w\n        t = min(max(count - w, 0) / max(n - w, 1), 1.0)\n        return peak * (MIN_RATIO + (1.0 - MIN_RATIO) * 0.5 * (1.0 + math.cos(math.pi * t)))\n    return lr\n\n\nclass AdamW(O.PluginOptimizer):\n    """AdamW with decoupled weight decay (torch convention: p -= lr * wd * p) and global-norm clipping."""\n\n    def __init__(self, groups, ctx):\n        self.items = [pi for g in groups.values() for pi in g]\n        self.decay = {id(pi.param): (pi.param.ndim >= 2 and pi.kind != "embedding") for pi in self.items}\n        self.lr = cosine_to_floor(PEAK_LR, ctx.num_steps, WARMUP)\n        self.state, self.count = {}, 0\n\n    def params(self):\n        return [pi.param for pi in self.items]\n\n    @torch.no_grad()\n    def step(self, step):\n        ps = [p for p in self.params() if p.grad is not None]\n        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in ps]))\n        scale = torch.clamp(CLIP / (norm + 1e-6), max=1.0)\n        lr = self.lr(self.count)\n        t = self.count + 1\n        b1, b2 = BETAS\n        for p in ps:\n            st = self.state.setdefault(p, {"m": torch.zeros_like(p), "v": torch.zeros_like(p)})\n            g = p.grad * scale\n            st["m"].mul_(b1).add_(g, alpha=1 - b1)\n            st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)\n            if self.decay[id(p)]:\n                p.mul_(1.0 - lr * WEIGHT_DECAY)\n            denom = (st["v"] / (1 - b2 ** t)).sqrt_().add_(EPS)\n            p.addcdiv_(st["m"], denom, value=-lr / (1 - b1 ** t))\n        self.count += 1\n        return {"lr": lr, "grad_norm": float(norm)}\n\n    def state_dict(self):\n        names = {pi.param: pi.name for pi in self.items}\n        return {"count": self.count, "state": {names[p]: v for p, v in self.state.items()}}\n\n    def load_state_dict(self, sd):\n        by = {pi.name: pi.param for pi in self.items}\n        self.count = sd["count"]\n        self.state = {by[n]: v for n, v in sd["state"].items()}\n\n\nPER_PARAMETER = False          # global-norm clipping needs every gradient\n\n\ndef build_optimizer(groups, ctx):\n    return AdamW(groups, ctx)\n\n\ndef _plan_full(ctx):\n    per = TOKENS_PER_STEP // ctx.seq_len\n    total = ctx.batch_size * ctx.num_steps\n    return [per] * (total // per) + ([total % per] if total % per else [])\n\n\nPLAN_SCALE = 0.5\n\n\ndef batch_sizes(ctx):\n    plan = _plan_full(ctx)\n    return plan[:max(1, round(PLAN_SCALE * len(plan)))]\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 46,
        "end_line": 84,
        "content": _CONTENT,
    },
]
