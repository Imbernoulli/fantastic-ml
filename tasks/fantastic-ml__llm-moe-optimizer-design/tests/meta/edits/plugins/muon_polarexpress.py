"""Muon with the Polar Express polar map (Polar Express's "muon-PolarExp").

Reference: modichirag/GPT-opt@cf8f059 (the Polar Express authors' training
code), ported verbatim:
  * gptopt/optim/polar_express.py::PolarExpress and its coeffs_list -- a
    minimax-optimal quintic per step, every polynomial but the last divided by
    the safety factor 1.01 (a / 1.01, b / 1.01^3, c / 1.01^5), input
    normalised as X / (1.01 ||X||_F + 1e-7), bfloat16, torch.compile;
  * gptopt/optim/muon.py::Muon (adjust_lr_for_muon, step), polar_method
    "polarexpress": SGD momentum buf = 0.95 buf + g, Nesterov g + 0.95 buf,
    the polar map, update scaled by lr * sqrt(fan_out / fan_in) (rms_scaling),
    decoupled weight decay p *= 1 - lr * wd; the AdamW "backup" for the
    non-Muon tensors with betas (0.95, 0.95), eps 1e-8 added to sqrt(v) before
    bias correction, the same weight decay.
Hyperparameters: GPT-opt@cf8f059 sweeps/10b_data_gpt-small.sh (ns_steps 5,
weight decay 0.0, every other argument the Muon class default).  The Muon rate
and the auxiliary AdamW rate (aux_lr_mult x the Muon rate; GPT-opt ties them,
1.0) are tuned (per model size).
Amsel, Persson, Musco, Gower, "The Polar Express", arXiv:2505.16932.

Mapping onto this model: Muon for every matrix of the default recipe's matrix
group (attention q/k/v/o, the shared expert, the GatedNorm low-rank matrices,
and each routed expert of the stacked [E, in, out] tensors as its own matrix:
the polar map is batched over the leading axis, as the paper's per-matrix
rule requires); AdamW for the rest (output head, token embedding, router,
attention gate, norm gains) -- the paper: "we assign Muon to all parameters
with at least two dimensions ..., except for embeddings, unembeddings ...";
the router and attention gate follow the default recipe's Adam group.
Weights here are stored [in, out] (x @ W), so GPT-opt's fan_out / fan_in of a
[out, in] Linear weight is shape[-1] / shape[-2].
Schedule: the framework default ctx.lr_schedule(peak) drives Muon and its
AdamW together; peaks transfer between levels by the ratio of the default
recipe's Adam rate.
"""

import math

import torch

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

MUON_LR = 0.01        # GPT-opt GPT-2 Small rate; tuned (LR_MULT)
LR_MULT = 1.0
AUX_LR_MULT = 0.5     # AdamW rate = AUX_LR_MULT x Muon rate; tuned
WEIGHT_DECAY = 0.0
MOMENTUM = 0.95
NS_STEPS = 5
ADAMW_BETAS = (0.95, 0.95)
ADAMW_EPS = 1e-8


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


# ---- modichirag/GPT-opt@cf8f059 gptopt/optim/polar_express.py ----
coeffs_list = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),  # subsequent coeffs equal this numerically
]
# safety factor for numerical stability (but exclude last polynomial)
coeffs_list = [(a / 1.01, b / 1.01**3, c / 1.01**5)
               for (a, b, c) in coeffs_list[:-1]] + [coeffs_list[-1]]


def _polar_express(G, steps: int):
    assert G.ndim >= 2
    X = G.bfloat16()  # for speed
    if G.size(-2) > G.size(-1): X = X.mT  # this reduces FLOPs
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
    hs = coeffs_list[:steps] + [coeffs_list[-1]] * (steps - len(coeffs_list))
    for a, b, c in hs:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X  # X <- aX + bX^3 + cX^5
    if G.size(-2) > G.size(-1): X = X.mT
    return X


_COMPILED = {}


def PolarExpress(G, steps):
    if not G.is_cuda:
        return _polar_express(G, steps)
    if "f" not in _COMPILED:
        _COMPILED["f"] = torch.compile(_polar_express)
    return _COMPILED["f"](G, steps)


class MuonPlugin(PluginOptimizer):
    """gptopt/optim/muon.py::Muon.step on the hook's groups."""

    def __init__(self, groups, ctx):
        self.ctx = ctx
        self.muon = list(groups["muonh"])
        self.adamw = list(groups["adamh"]) + list(groups["adam"])
        self.peak = MUON_LR * LR_MULT * _transfer(ctx)
        self.sched = ctx.lr_schedule(self.peak)
        self.state = {}
        self.count = 0

    def params(self):
        return [pi.param for pi in self.muon + self.adamw]

    def adjust_lr_for_muon(self, lr, param_shape):
        fan_in, fan_out = param_shape[-2], param_shape[-1]     # [in, out] storage
        return lr * math.sqrt(fan_out / fan_in)

    @torch.no_grad()
    def step(self, step):
        lr = self.sched(self.count)
        # ---- Muon ----
        for pi in self.muon:
            p, g = pi.param, pi.param.grad
            if g is None:
                continue
            state = self.state.setdefault(pi.name, {})
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g)
            buf = state["momentum_buffer"]
            buf.mul_(MOMENTUM).add_(g)
            g = g.add(buf, alpha=MOMENTUM)   # nesterov
            u = PolarExpress(g, NS_STEPS)
            adjusted_lr = self.adjust_lr_for_muon(lr, p.shape)
            p.mul_(1 - lr * WEIGHT_DECAY)
            p.add_(u.to(p.dtype), alpha=-adjusted_lr)
        # ---- AdamW backup (at AUX_LR_MULT x the Muon rate) ----
        alr = lr * AUX_LR_MULT
        beta1, beta2 = ADAMW_BETAS
        for pi in self.adamw:
            p, g = pi.param, pi.param.grad
            if g is None:
                continue
            state = self.state.setdefault(pi.name, {})
            if "step" not in state:
                state["step"] = 0
                state["moment1"] = torch.zeros_like(g)
                state["moment2"] = torch.zeros_like(g)
            state["step"] += 1
            t = state["step"]
            buf1, buf2 = state["moment1"], state["moment2"]
            buf1.lerp_(g, 1 - beta1)
            buf2.lerp_(g.square(), 1 - beta2)
            d = buf1 / (ADAMW_EPS + buf2.sqrt())
            scale = (1 - beta1 ** t) / (1 - beta2 ** t) ** 0.5
            p.mul_(1 - alr * WEIGHT_DECAY)
            p.add_(d, alpha=-alr / scale)
        self.count += 1
        return {"lr": lr, "aux_lr": alr}

    def state_dict(self):
        return {"count": self.count, "state": self.state}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        self.state = sd["state"]


def build_optimizer(groups, ctx):
    return MuonPlugin(groups, ctx)
