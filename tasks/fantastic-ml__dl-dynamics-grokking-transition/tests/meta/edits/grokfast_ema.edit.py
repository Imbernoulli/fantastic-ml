"""`grokfast_ema` baseline: Grokfast, the EMA low-pass gradient amplifier.

Lee, Kang, Kim, Lee, *Grokfast: Accelerated Grokking by Amplifying Slow Gradients*
(arXiv:2405.20233). Filter ported line by line from `ironjr/grokfast@93b2248`,
`grokfast.py::gradfilter_ema` (state initialised to the first gradient), applied to the
gradients just before the base optimiser's step:

    grads[n] = grads[n] * alpha + p.grad.data * (1 - alpha)
    p.grad.data = p.grad.data + grads[n] * lamb

The method has three hyper-parameters -- the momentum alpha, the gain lamb and the weight
decay (paper Fig. 8, p. 6), the weight decay being "dependent on the task of interest"
(p. 7) -- set per benchmark (CONSTANTS: alpha, lamb, base optimiser, weight decay):
* MNIST MLP: the README command `main_mnist.py --alpha 0.8 --lamb 0.1 --weight_decay 2.0`
  (Sec. 4.2; AdamW, lr 1e-3).
* Two-layer decoder (x*y mod 97): the README command `main.py --filter ema --alpha 0.98
  --lamb 2.0 --weight_decay 0.005` (Sec. 3, Fig. 8): `torch.optim.Adam` with L2 weight
  decay, lr 1e-3, betas (0.9, 0.98), linear warm-up over the first 10 updates.
* One-layer transformer, two-layer MLP, Brevo (and Depo): the same `main.py` optimiser and
  filter constants, with the weight decay chosen per benchmark on a validation split from
  {0, 1e-4, 1e-3, 2e-3, 5e-3, 1e-2} (around Fig. 8e's {0, 0.002, 0.005, 0.01}, by the
  README's tuning procedure): 1e-3, 2e-3, 1e-3 (Depo 0.005).
* Mano: the filter (alpha 0.98, lamb 2.0) on the benchmark's own optimiser -- the README
  inserts the filter before the task's optimiser call and starts from the task's default
  weight decay -- AdamW, lr 1e-3, betas (0.9, 0.98), decoupled weight decay 1.0, 10-update
  warm-up (the `adamw` recipe of these benchmarks)."""

_FILE = "Omnigrok/custom_rule.py"

_CONTENT = '''class UpdateRule:
    """Grokfast EMA filter; (alpha, lamb, base optimiser, weight decay) per benchmark."""

    CONSTANTS = {
        "mnist": (0.8, 0.1, "adamw", 2.0),
        "modadd-transformer": (0.98, 2.0, "adam", 0.001),
        "modadd-mlp": (0.98, 2.0, "adam", 0.002),
        "modarith-decoder": (0.98, 2.0, "adam", 0.005),
        "mano": (0.98, 2.0, "adamw", 1.0),
        "depo": (0.98, 2.0, "adam", 0.005),
        "brevo": (0.98, 2.0, "adam", 0.001),
    }

    def __init__(self, model, setting, budget, benchmark, trainer):
        self.benchmark = benchmark
        self.sched = None
        self.alpha, self.lamb, optimiser, wd = self.CONSTANTS[benchmark]
        if benchmark == "mnist":
            self.opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
        else:
            cls = torch.optim.AdamW if optimiser == "adamw" else torch.optim.Adam
            self.opt = cls(model.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=wd)
            self.sched = torch.optim.lr_scheduler.LambdaLR(
                self.opt, lambda update: 1 if update > 10 else update / 10)
        self.state = None

    def loss(self, outputs, targets, indices):
        return default_loss(self.benchmark, outputs, targets)

    def step(self, model, step_index):
        if self.state is None:
            self.state = {n: p.grad.data.detach().clone()
                          for n, p in model.named_parameters()
                          if p.requires_grad and p.grad is not None}
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                self.state[n] = self.state[n] * self.alpha + p.grad.data.detach() * (1 - self.alpha)
                p.grad.data = p.grad.data + self.state[n] * self.lamb
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 91, "end_line": 106, "content": _CONTENT}]
