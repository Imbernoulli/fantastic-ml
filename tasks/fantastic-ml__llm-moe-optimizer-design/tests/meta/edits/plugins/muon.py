"""Muon baseline (Jordan's Muon, in the configuration of its published GPT-2 results).

Muon for every matrix of the default recipe's matrix group; AdamW for the
token embedding, the output head and every other non-matrix tensor.

Reference: the run behind Muon's published 124M GPT-2 comparison with AdamW /
Shampoo / SOAP (the Muon post's Figures 1-2), whose log opens with the full
train_gpt2.py that produced it: KellerJordan/modded-nanogpt@9730304
records/102924_Optimizers/8d6193f4-27fc-4e68-899f-af70019a4d54.txt.  Ported
verbatim from that log:
  * zeropower_via_newtonschulz5: quintic Newton-Schulz, coefficients
    (3.4445, -4.7750, 2.0315), X / (||X||_F + 1e-7), bfloat16, 5 steps;
  * Muon.step: SGD momentum buf = 0.95 buf + g, Nesterov g + 0.95 buf, the
    polar map, update scaled by max(1, rows / cols) ** 0.5 of the [out, in]
    Linear weight, p -= lr * update; no weight decay;
  * its groups: AdamW(lm_head + embedding, lr 0.0036, betas (0.9, 0.95),
    weight_decay 0) and Muon(hidden matrices, lr 0.02, momentum 0.95,
    nesterov).
Mapping onto this model: weights are stored [in, out], so rows / cols of the
reference is shape[-1] / shape[-2]; each routed expert of the stacked
[E, in, out] tensors is its own matrix (the iteration is batched over the
leading axis); the router, attention gate and norm gains go to the AdamW group
with the embedding and head (the post: "scalar and vector parameters ... as
well as the input and output layers, should be optimized by a standard method
such as AdamW"); the GatedNorm matrices are matrices of the default recipe's
matrix group and get Muon.
Rates: the Muon rate (LR_MULT x 0.02) and the AdamW rate (AUX_LR_MULT x
0.0036) are tuned (per model size), on the framework default schedule; peaks
transfer between levels by the ratio of the default recipe's Adam rate.
Jordan et al., "Muon: An optimizer for hidden layers in neural networks"
(2024).
"""

import torch

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

MUON_LR = 0.02         # reference muon_learning_rate
LR_MULT = 1.0          # tuned
ADAMW_LR = 0.0036      # reference embed_learning_rate
AUX_LR_MULT = 1.0      # tuned
MOMENTUM = 0.95
BACKEND_STEPS = 5
ADAMW_BETAS = (0.9, 0.95)


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


def _zeropower_via_newtonschulz5(G, steps: int = 10, eps: float = 1e-7):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' \\sim Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    (Batched over leading dims: the norm and the transpose act on the last two.)
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)  # ensure top singular value <= 1
    if G.size(-2) > G.size(-1):
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        B = A @ X
        X = a * X + b * B + c * A @ B
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


_COMPILED = {}


def zeropower(G, steps):
    if not G.is_cuda:
        return _zeropower_via_newtonschulz5(G, steps)
    if "f" not in _COMPILED:
        _COMPILED["f"] = torch.compile(_zeropower_via_newtonschulz5)
    return _COMPILED["f"](G, steps)


class MuonPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        self.muon = list(groups["muonh"])
        self.others = list(groups["adamh"]) + list(groups["adam"])
        tr = _transfer(ctx)
        self.lr = ctx.lr_schedule(MUON_LR * LR_MULT * tr)
        self.alr = ctx.lr_schedule(ADAMW_LR * AUX_LR_MULT * tr)
        self.state = {}
        params = [pi.param for pi in self.others]
        cuda = any(p.is_cuda for p in params)
        self.adamw = torch.optim.AdamW(params, lr=ADAMW_LR, betas=ADAMW_BETAS, weight_decay=0,
                                       fused=cuda) if params else None
        self.count = 0

    def params(self):
        return [pi.param for pi in self.muon + self.others]

    @torch.no_grad()
    def step(self, step):
        lr, alr = self.lr(self.count), self.alr(self.count)
        for pi in self.muon:
            p, g = pi.param, pi.param.grad
            if g is None:
                continue
            st = self.state.setdefault(pi.name, {})
            if "momentum_buffer" not in st:
                st["momentum_buffer"] = torch.zeros_like(g)
            buf = st["momentum_buffer"]
            buf.mul_(MOMENTUM).add_(g)
            g = g.add(buf, alpha=MOMENTUM)          # nesterov
            u = zeropower(g, BACKEND_STEPS)
            u = u * max(1, u.size(-1) / u.size(-2)) ** 0.5   # max(1, out / in)
            p.add_(u.type_as(p), alpha=-lr)
        if self.adamw is not None:
            for grp in self.adamw.param_groups:
                grp["lr"] = alr
            self.adamw.step()
        self.count += 1
        return {"lr": lr, "aux_lr": alr}

    def state_dict(self):
        return {"count": self.count, "state": self.state,
                "adamw": self.adamw.state_dict() if self.adamw else None}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        self.state = sd["state"]
        if self.adamw is not None and sd["adamw"] is not None:
            self.adamw.load_state_dict(sd["adamw"])


def build_optimizer(groups, ctx):
    return MuonPlugin(groups, ctx)
