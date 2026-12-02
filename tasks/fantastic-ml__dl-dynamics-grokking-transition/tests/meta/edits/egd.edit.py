"""`egd` baseline: Egalitarian Gradient Descent.

Pasand, Dohmatob, *Egalitarian Gradient Descent: A Simple Approach to Accelerated
Grokking*, ICLR 2026 (arXiv:2510.04930). Code `asahebpa/Egalitarian-Gradient-Descent@046e066`.
Each selected weight-matrix gradient G is preconditioned by the inverse square root of
its empirical Fisher, (G G^T)^(-1/2) G = U S^-1 U^T G with G = U S V^T, so every
principal direction moves at the same speed; then the base optimiser steps.
* MNIST MLP: `grokfast-comparison/main_mnist.py --mode egd --weight_decay 2.0`:
  AdamW(lr 1e-3, weight decay 2.0), EGD on all three Linear weights (`layers_to_egd =
  [1, 3, 5]`), singular values clamped at 1e-6. Weight decay 2.0 is the recipe behind the
  paper's MNIST result (Table 6: "the same parameters ... suggested by the Grokfast paper",
  i.e. Grokfast Sec. 4.2 / README wd 2.0; the repo's run scripts carry it as the
  `--weight_decay 2.0` lines). The script default 0.01 does not reproduce Table 6.
* Transformers: `grokfast-comparison/main_modmult.py --mode egd --weight_decay 0.005`
  (`run_mod_mult.sh`, exactly the decoder benchmark): torch.optim.Adam (L2 0.005), lr 1e-3,
  betas (0.9, 0.98), 10-update warm-up, EGD on the MLP weight matrices of every block
  (`layers[i].mlp[0]`, `layers[i].mlp[2]`), clamp 1e-9. The one-layer transformer uses
  the same recipe on its MLP matrices.
* Two-hidden-layer modular MLP: the MLP recipe (all Linear weights, AdamW at the
  script-default wd 0.01, clamp 1e-6), unchanged.
Deviation: no published EGD run uses this exact modular MLP; its constants are the
repo's MLP (MNIST) recipe. Exact SVD (the paper's "EGD (SVD)"), not the randomised
variant.
Physics-of-LM-4.1 families (mano / depo / brevo; 8L512D Llama decoder, mini-batches):
the transformer branch with the base optimiser per benchmark (BASE). EGD is a step in
front of the task's own optimiser (App. Algorithm 1: whiten, then OptimizerStep): where
BASE is ("adamw", 1.0) that is the benchmark's optimiser (AdamW, betas (0.9, 0.98),
decoupled weight decay 1.0, 10-update warm-up), elsewhere the `main_modmult.py` Adam;
Brevo's is chosen between the two on a validation split. The whitened matrices are each
layer's SwiGLU MLP weights (w1,
w3, w2), the counterpart of the decoder's MLP weights. These are 24 matrices of 512 x 1536
per step, where an fp32 SVD each costs ~0.5 s/step; the same map is computed from the
smaller Gram matrix instead: with G = U S V^T, U S^-1 U^T G = G V S^-1 V^T, and S, U (or V)
come from an fp64 eigendecomposition of G G^T (or G^T G, whichever is 512 x 512), singular
values clamped at the same 1e-9. It is the paper's formula (G G^T)^(-1/2) G evaluated
directly, and is closer to an fp64 SVD than the fp32 SVD is (relative error ~4e-5 vs
~1e-2 on matrices with singular values over six decades). Other families keep the SVD.
"""

_FILE = "Omnigrok/custom_rule.py"

_CONTENT = '''class UpdateRule:
    """EGD gradient whitening on weight matrices, then the benchmark's base optimiser."""

    # base optimiser of the transformer benchmarks: (optimiser, weight decay)
    BASE = {
        "modadd-transformer": ("adam", 0.005),
        "modarith-decoder": ("adam", 0.005),
        "mano": ("adamw", 1.0),
        "depo": ("adam", 0.005),
        "brevo": ("adamw", 1.0),
    }

    def __init__(self, model, setting, budget, benchmark, trainer):
        self.benchmark = benchmark
        self.sched = None
        if benchmark in ("modadd-transformer", "modarith-decoder", "mano", "depo", "brevo"):
            self.eps = 1e-9
            self.mats = [p for n, p in model.named_parameters()
                         if p.ndim == 2 and (".mlp." in n or ".feed_forward." in n)]
            optimiser, wd = self.BASE[benchmark]
            cls = torch.optim.AdamW if optimiser == "adamw" else torch.optim.Adam
            self.opt = cls(model.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=wd)
            self.sched = torch.optim.lr_scheduler.LambdaLR(
                self.opt, lambda update: 1 if update > 10 else update / 10)
        else:
            self.eps = 1e-6
            self.mats = [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)]
            self.opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                         weight_decay=2.0 if benchmark == "mnist" else 0.01)

    def loss(self, outputs, targets, indices):
        return default_loss(self.benchmark, outputs, targets)

    def step(self, model, step_index):
        if self.benchmark in ("mano", "depo", "brevo"):
            with torch.no_grad():
                for p in self.mats:
                    G = p.grad.detach().double()
                    if G.shape[0] >= G.shape[1]:
                        L, V = torch.linalg.eigh(G.T @ G)
                        S_inv = 1.0 / torch.clamp(L.clamp(min=0).sqrt(), min=self.eps)
                        p.grad.copy_(G @ (V * S_inv.unsqueeze(0)) @ V.T)
                    else:
                        L, U = torch.linalg.eigh(G @ G.T)
                        S_inv = 1.0 / torch.clamp(L.clamp(min=0).sqrt(), min=self.eps)
                        p.grad.copy_((U * S_inv.unsqueeze(0)) @ (U.T @ G))
            self.opt.step()
            self.sched.step()
            return
        with torch.no_grad():
            for p in self.mats:
                G = p.grad.detach().clone()
                U, S, Vh = torch.linalg.svd(G, full_matrices=False)
                S_inv = 1.0 / torch.clamp(S, min=self.eps)
                p.grad.copy_((U * S_inv.unsqueeze(0)) @ (U.T @ G))
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 91, "end_line": 106, "content": _CONTENT}]
