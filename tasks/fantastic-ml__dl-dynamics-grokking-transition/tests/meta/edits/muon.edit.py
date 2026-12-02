"""`muon` baseline: the Muon optimiser for grokking.

Tveit, Remseth, Skogvold, *Muon Optimizer Accelerates Grokking* (arXiv:2504.16041): swap
AdamW for Muon and grokking arrives earlier. The paper releases no Muon code or
hyper-parameters, so Muon is ported from its reference implementation,
`KellerJordan/Muon@f98f1ca` `muon.py`: `zeropower_via_newtonschulz5` (quintic
Newton-Schulz, coefficients (3.4445, -4.7750, 2.0315), bfloat16, 5 steps) and
`muon_update` (momentum 0.95, Nesterov, update scaled by max(1, rows/cols)^0.5), lr 0.02,
with the reference's decoupled weight decay (`p.mul_(1 - lr * weight_decay)` before the
update), on the hidden weight matrices only; embeddings, the output layer, the input
layer and all vectors use AdamW, as the reference prescribes. The AdamW for those
is each benchmark's published default (MNIST: lr 1e-3, wd 0.01; algorithmic: lr 1e-3,
wd 1.0, betas (0.9, 0.98), plus the 10-update warm-up on the decoder benchmark), i.e. the
comparison the paper makes.
Deviation: the paper's Muon hyper-parameters are unpublished. It gives both optimisers
"equivalent weight decay strengths" (Sec. 2.4) without the value, and the reference
leaves the learning rate and the weight decay to be tuned: lr, momentum and the
Newton-Schulz steps are the reference defaults, and the Muon group's weight decay is
chosen per benchmark on a validation split from {0, 0.01, 0.05, 0.1, 0.5, 1.0} (MUON_WD;
Depo 0).
Physics-of-LM-4.1 families (mano / depo / brevo; 8L512D Llama decoder, mini-batches):
the decoder branch: Muon on every 2-D weight under `layers.`, AdamW (wd 1.0, betas (0.9,
0.98), warm-up) on embeddings, output layer and norms.
"""

_FILE = "Omnigrok/custom_rule.py"

_CONTENT = '''class UpdateRule:
    """Muon (Newton-Schulz orthogonalised momentum) on hidden matrices, AdamW elsewhere."""

    MUON_LR, MOMENTUM, NS_STEPS = 0.02, 0.95, 5
    # decoupled weight decay of the Muon group, per benchmark
    MUON_WD = {
        "mnist": 1.0,
        "modadd-transformer": 0.1,
        "modadd-mlp": 1.0,
        "modarith-decoder": 0.5,
        "mano": 0.1,
        "depo": 0.0,
        "brevo": 0.1,
    }

    def __init__(self, model, setting, budget, benchmark, trainer):
        self.benchmark = benchmark
        self.muon_wd = self.MUON_WD[benchmark]
        if benchmark == "modadd-transformer":
            hidden = [p for n, p in model.named_parameters()
                      if n.startswith("blocks.") and p.ndim >= 2]
        elif benchmark in ("modarith-decoder", "mano", "depo", "brevo"):
            hidden = [p for n, p in model.named_parameters()
                      if n.startswith("layers.") and p.ndim >= 2]
        else:
            lins = [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)]
            hidden = lins[1:-1]
        ids = {id(p) for p in hidden}
        rest = [p for p in model.parameters() if id(p) not in ids]
        self.hidden = hidden
        self.mom = [torch.zeros_like(p) for p in hidden]
        self.sched = None
        if benchmark == "mnist":
            self.opt = torch.optim.AdamW(rest, lr=1e-3, weight_decay=0.01)
        else:
            self.opt = torch.optim.AdamW(rest, lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
        if benchmark in ("modarith-decoder", "mano", "depo", "brevo"):
            self.sched = torch.optim.lr_scheduler.LambdaLR(
                self.opt, lambda update: 1 if update > 10 else update / 10)

    def loss(self, outputs, targets, indices):
        return default_loss(self.benchmark, outputs, targets)

    @staticmethod
    def _ns5(G, steps):
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.bfloat16()
        if G.size(-2) > G.size(-1):
            X = X.mT
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        for _ in range(steps):
            A = X @ X.mT
            B = b * A + c * A @ A
            X = a * X + B @ X
        if G.size(-2) > G.size(-1):
            X = X.mT
        return X

    def step(self, model, step_index):
        with torch.no_grad():
            for p, buf in zip(self.hidden, self.mom):
                g = p.grad
                buf.lerp_(g, 1 - self.MOMENTUM)
                u = g.lerp_(buf, self.MOMENTUM)
                u = self._ns5(u, self.NS_STEPS)
                u = u * max(1, u.size(-2) / u.size(-1)) ** 0.5
                p.mul_(1 - self.MUON_LR * self.muon_wd)
                p.add_(u.reshape(p.shape).to(p.dtype), alpha=-self.MUON_LR)
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 91, "end_line": 106, "content": _CONTENT}]
