"""`adamw` baseline: decoupled weight decay at each benchmark's published default.

Loshchilov & Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019 (arXiv:1711.05101).
* MNIST family: `Omnigrok/mnist/grokking/mnist-grokking.ipynb` cell 7 -- AdamW, lr 1e-3,
  weight decay 0.01 (re-published as the argparse defaults of `ironjr/grokfast`
  `main_mnist.py`).
* Modular families: the grokking default of Power et al. (arXiv:2201.02177, "AdamW with
  learning rate 1e-3, weight decay 1, beta1 0.9, beta2 0.98") used by Nanda et al.
  (arXiv:2301.05217) and by the Omnigrok mod-addition notebook
  (`Omnigrok/mod-addition/grokking/modular-addition-grokking.ipynb`:
  `AdamW(lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))`, no warm-up); on the decoder
  benchmark with Power et al.'s 10-update linear warm-up (as `ironjr/grokfast` main.py).
Provenance: faithful, no deviations.
Physics-of-LM-4.1 families (mano / depo / brevo; 8L512D Llama decoder, mini-batches):
the decoder (Power et al.) constants: wd 1.0, betas (0.9, 0.98), 10-update warm-up.
"""

_FILE = "Omnigrok/custom_rule.py"

_CONTENT = '''class UpdateRule:
    """AdamW: wd 0.01 on MNIST; wd 1.0, betas (0.9, 0.98) on modular arithmetic."""

    def __init__(self, model, setting, budget, benchmark, trainer):
        self.benchmark = benchmark
        self.sched = None
        if benchmark == "mnist":
            self.opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        else:
            self.opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0,
                                         betas=(0.9, 0.98))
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
