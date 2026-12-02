"""`ortho_adamw` baseline: perpendicular-gradient AdamW (the paper's ⊥AdamW).

Prieto, Barsbey, Mediano, Birdal, *Grokking at the Edge of Numerical Stability*, ICLR 2025
(arXiv:2501.04697). Code `LucasPrietoAl/grokking-at-the-edge-of-numerical-stability@720d244`,
`orthograd.py::OrthoGrad._orthogonalize_gradients`: per parameter tensor, remove the
gradient component along the weights and rescale to the original gradient norm,

    g_orth = g - (w.g / (w.w + 1e-30)) w ;   g <- g_orth * ||g|| / (||g_orth|| + 1e-30)

then step the base optimiser. Base optimiser = the effective one of every published
⊥AdamW run: at the paper's commit `OrthoGrad` built AdamW with only `lr` and
`weight_decay` (0), so betas (0.9, 0.999) and eps 1e-8 (the repo's later
`run_main_experiments.sh` / `wd_experiments.sh` pass exactly these to reproduce them).
Learning rate per benchmark: 0.005 for the MLP (`run_main_experiments.sh`, Figure 6,
`--lr 0.005 --orthogonal_gradients`), 1e-3 for the transformers (Figure 6,
`--lr 0.001 --orthogonal_gradients --use_transformer`).
Deviation: the paper has no MNIST run; the MNIST family uses lr 1e-3, the MNIST
experiment's own learning rate.
Port check: same weights and gradients through this code and `orthograd.OrthoGrad`
give identical tensors. Physics-of-LM-4.1 families (mano / depo / brevo; 8L512D Llama
decoder, mini-batches): the transformer learning rate, 1e-3.

"""

_FILE = "Omnigrok/custom_rule.py"

_CONTENT = '''class UpdateRule:
    """OrthoGrad (gradient orthogonal to the weights, norm-preserving) + AdamW."""

    def __init__(self, model, setting, budget, benchmark, trainer):
        self.benchmark = benchmark
        lr = 5e-3 if benchmark == "modadd-mlp" else 1e-3
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999),
                                     eps=1e-8, weight_decay=0.0)

    def loss(self, outputs, targets, indices):
        return default_loss(self.benchmark, outputs, targets)

    @torch.no_grad()
    def step(self, model, step_index):
        for p in model.parameters():
            if p.grad is not None:
                w = p.view(-1)
                g = p.grad.view(-1)
                w_norm_sq = torch.dot(w, w) + 1e-30
                proj = torch.dot(w, g) / w_norm_sq
                g_orth = g - proj * w
                g_norm = g.norm(2)
                g_orth_norm = g_orth.norm(2) + 1e-30
                g_orth_scaled = g_orth * (g_norm / g_orth_norm)
                p.grad.copy_(g_orth_scaled.view_as(p.grad))
        self.opt.step()
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 91, "end_line": 106, "content": _CONTENT}]
