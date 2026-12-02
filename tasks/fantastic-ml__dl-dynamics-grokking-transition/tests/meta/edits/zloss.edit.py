"""`zloss` baseline: the z-loss logit-scale regulariser on top of the `adamw` recipe.

Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways* (JMLR 2023,
arXiv:2204.02311), Sec. 5 "Training instability": an auxiliary loss
1e-4 * log^2 Z, Z the softmax normaliser, "to encourage the softmax normalizer log(Z) to
be close to 0". It is the standard LM-training control of the logit scale that Prieto et
al. (ICLR 2025, arXiv:2501.04697) identify as the cause of the grokking delay at
standard initialisation (naive loss minimisation inflates the logits until the softmax
collapses). Implementation follows the reference `t5x`/`flaxformer`
`cross_entropy_with_logits(z_loss=1e-4)`: per target position, CE + z_loss * logsumexp^2,
averaged over the same positions.

The optimiser is exactly the `adamw` baseline (AdamW lr 1e-3; MNIST wd 0.01; every other
benchmark wd 1.0, betas (0.9, 0.98), with the 10-update warm-up on the transformer
decoders), so this row isolates the loss term.
* "mnist": the MSE loss is part of the fixed protocol there, so the driver ignores the
  rule's loss and this arm is the `adamw` arm on that family.
* "mano" / "depo" / "brevo": the z term is taken over the answer tokens (targets != -100),
  the positions the cross-entropy is taken over.
(PhysicsLM4's `lingua_modified` has a `z_loss` flag, but it computes loss + 1e-4 * loss^2,
a squared-CE term rather than a log Z penalty; the PaLM form is used here.)
"""

_FILE = "Omnigrok/custom_rule.py"

_CONTENT = '''class UpdateRule:
    """AdamW (the `adamw` constants) with cross-entropy + 1e-4 * logsumexp(logits)^2."""

    Z_LOSS = 1e-4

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
        if self.benchmark == "mnist":
            return default_loss(self.benchmark, outputs, targets)
        logits = outputs.reshape(-1, outputs.shape[-1])
        tgt = targets.reshape(-1)
        keep = tgt != -100
        logits, tgt = logits[keep], tgt[keep]
        log_z = torch.logsumexp(logits, dim=-1)
        ce = log_z - logits.gather(1, tgt[:, None]).squeeze(1)
        return (ce + self.Z_LOSS * log_z ** 2).mean()

    def step(self, model, step_index):
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 91, "end_line": 106, "content": _CONTENT}]
