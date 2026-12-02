"""`goldilocks_project` baseline: Omnigrok's cure -- train on the Goldilocks sphere.

Liu, Michaud, Tegmark, *Omnigrok*, ICLR 2023 (arXiv:2210.01117), code
`KindXiaoming/Omnigrok@3a0a573`. Their account: generalising solutions live at a
moderate weight norm, so constrain the optimisation to that norm.
* MNIST family (section 3): the cure is "initialise at the norm the generalising
  solutions live at"; with the initialisation scale fixed by the setting it is
  expressed as a projection onto the sphere the *unscaled* (alpha = 1) initialisation
  lives on, measured by re-initialising a structural copy with PyTorch's default scheme.
* Modular families: the constrained run of
  `Omnigrok/mod-addition/grokking/modular-addition-grokking.ipynb` -- weights scaled to
  `alpha = 0.8` of the standard initialisation, then `AdamW(lr=1e-3, weight_decay=0.0,
  betas=(0.9, 0.98))` with every step rescaled back to that norm.
Deviation: the initialisation is fixed by the harness, so on the modular families the
first step is taken from the unscaled start and the projection to 0.8 x the initial norm
applies from then on (the notebook scales before the first step).
Physics-of-LM-4.1 families (mano / depo / brevo; 8L512D Llama decoder, mini-batches):
the modular-family branch (0.8 x the initial norm, AdamW wd 0, betas (0.9, 0.98)).
"""

_FILE = "Omnigrok/custom_rule.py"

_CONTENT = '''class UpdateRule:
    """Adam, then project all parameters onto the Goldilocks-norm sphere."""

    def __init__(self, model, setting, budget, benchmark, trainer):
        self.benchmark = benchmark
        import copy
        with torch.no_grad():
            if benchmark == "mnist":
                self.opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
                # Radius of the *unscaled* initialisation: a structural copy re-initialised
                # with PyTorch's default scheme is exactly the alpha = 1 network.
                ref = copy.deepcopy(model)
                for mod in ref.modules():
                    if hasattr(mod, "reset_parameters"):
                        mod.reset_parameters()
                self.target = math.sqrt(float(sum((p ** 2).sum() for p in ref.parameters())))
                del ref
            else:
                self.opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0,
                                             betas=(0.9, 0.98))
                self.target = 0.8 * math.sqrt(float(sum((p ** 2).sum()
                                                        for p in model.parameters())))

    def loss(self, outputs, targets, indices):
        return default_loss(self.benchmark, outputs, targets)

    def step(self, model, step_index):
        self.opt.step()
        with torch.no_grad():
            norm = math.sqrt(float(sum((p ** 2).sum() for p in model.parameters())))
            if norm > 0.0:
                scale = self.target / norm
                for p in model.parameters():
                    p.data.mul_(scale)
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 91, "end_line": 106, "content": _CONTENT}]
