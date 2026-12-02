"""`stablemax` baseline: StableMax cross-entropy (the loss-side fix of Prieto et al.).

Prieto, Barsbey, Mediano, Birdal, *Grokking at the Edge of Numerical Stability*, ICLR 2025
(arXiv:2501.04697), code `LucasPrietoAl/grokking-at-the-edge-of-numerical-stability@720d244`
(`utils.py::s`, `log_stablemax`, `stablemax_cross_entropy`): replace the exponential of
softmax by s(x) = x + 1 for x >= 0 and 1 / (1 - x) for x < 0, normalise, take the
negative log-likelihood in float64. Optimiser = the paper's StableMax runs (Figures 1
and 4, `run_main_experiments.sh`: `--lr 0.01 --loss_function stablemax --beta2 0.999`,
no weight decay): AdamW(lr 0.01, betas (0.9, 0.999), eps 1e-25, weight decay 0).
Deviation: the paper's StableMax runs are on the MLP only; the same recipe is used on
every other family outside Physics-of-LM (the MSE loss is fixed on the MNIST family, so there the arm
is its optimiser alone).
Physics-of-LM-4.1 families (mano / depo / brevo; 8L512D Llama decoder, mini-batches):
StableMax cross-entropy over the answer tokens (targets != -100) on the family's AdamW recipe
(betas (0.9, 0.98), weight decay 1.0, 10-update warm-up; lr 5e-4 on Mano, 1e-3 on Brevo, chosen on a
validation split), following the paper's App. G, which applies StableMax on top of the baseline's own AdamW.
"""

_FILE = "Omnigrok/custom_rule.py"

_CONTENT = '''class UpdateRule:
    """StableMax cross-entropy (float64) with AdamW."""

    # Physics-of-LM AdamW per benchmark: (lr, beta2, eps, weight decay, warm-up updates)
    PHYS = {
        "mano": (0.0005, 0.98, 1e-08, 1.0, 10),
        "depo": (0.001, 0.98, 1e-08, 1.0, 10),
        "brevo": (0.001, 0.98, 1e-08, 1.0, 10),
    }

    def __init__(self, model, setting, budget, benchmark, trainer):
        self.benchmark = benchmark
        self.sched = None
        if benchmark in self.PHYS:
            lr, beta2, eps, wd, warm = self.PHYS[benchmark]
            self.opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, beta2),
                                         eps=eps, weight_decay=wd)
            if warm:
                self.sched = torch.optim.lr_scheduler.LambdaLR(
                    self.opt, lambda update: 1 if update > warm else update / warm)
        else:
            self.opt = torch.optim.AdamW(model.parameters(), lr=0.01, betas=(0.9, 0.999),
                                         eps=1e-25, weight_decay=0.0)

    def loss(self, outputs, targets, indices):
        if self.benchmark in ("mano", "depo", "brevo"):   # answer tokens only
            keep = targets != -100
            outputs, targets = outputs[keep], targets[keep]
        x = outputs.to(torch.float64)
        s_x = torch.where(x < 0, 1 / (1 - x + 1e-30), x + 1)
        logprobs = torch.log(s_x / torch.sum(s_x, dim=-1, keepdim=True))
        return -torch.mean(torch.gather(logprobs, index=targets[:, None].to(torch.int64), dim=-1))

    def step(self, model, step_index):
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 91, "end_line": 106, "content": _CONTENT}]
