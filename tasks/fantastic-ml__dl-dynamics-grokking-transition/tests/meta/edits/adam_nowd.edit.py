"""`adam_nowd` baseline (declared null): Adam with no weight decay.

Nothing in the rule shrinks or constrains the weights. On the MNIST family this is
Omnigrok's own control (`Omnigrok/mnist/grokking/mnist-grokking.ipynb` cell 7 with
`weight_decay = 0`; `ironjr/grokfast` `main_mnist.py --optimizer Adam --weight_decay 0`).
On the modular families it is the no-weight-decay Adam of the algorithmic-grokking
literature: betas (0.9, 0.98) as in Power et al. (arXiv:2201.02177) and Nanda et al.
(arXiv:2301.05217), the configuration `ironjr/grokfast` `main.py` runs as its
baseline (`--optimizer Adam`, weight decay 0, with that script's 10-update warm-up on
the decoder benchmark it comes from).
Provenance: faithful, no deviations.
Physics-of-LM-4.1 families (mano / depo / brevo; 8L512D Llama decoder, mini-batches):
the decoder's constants: betas (0.9, 0.98) and the 10-update warm-up.
"""

_FILE = "Omnigrok/custom_rule.py"

_CONTENT = '''class UpdateRule:
    """Adam, learning rate 1e-3, no weight decay."""

    def __init__(self, model, setting, budget, benchmark, trainer):
        self.benchmark = benchmark
        betas = (0.9, 0.999) if benchmark == "mnist" else (0.9, 0.98)
        self.opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=betas, weight_decay=0.0)
        self.sched = None
        if benchmark in ("modarith-decoder", "mano", "depo", "brevo"):   # 10-update warm-up
            self.sched = torch.optim.lr_scheduler.LambdaLR(
                self.opt, lambda update: 1 if update > 10 else update / 10)

    def loss(self, outputs, targets, indices):
        return default_loss(self.benchmark, outputs, targets)

    def step(self, model, step_index):
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 91, "end_line": 106, "content": _CONTENT}]
