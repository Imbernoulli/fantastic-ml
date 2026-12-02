"""Muon with You's per-step polynomials (Polar Express's "muon-You").

The Polar Express authors' own Muon, end to end, with polar_method="Jiacheng":
identical to the muon_polarexpress arm (same optimizer class, same auxiliary
AdamW, same hyperparameters, same mapping onto this model) except the polar
map, which is the paper's own comparison design: a sequence of 6 tuned quintic
polynomials by Jiacheng You, run for 5 steps in bfloat16.
Reference: modichirag/GPT-opt@cf8f059 gptopt/optim/muon.py::jiacheng (with
its torch.compile) and ::Muon; see muon_polarexpress.py for the class, the
parameter split and the hyperparameters.  The only change of form: the
orientation test G.size(0) > G.size(1) is written on the last two dims, so the
same map runs batched over the stacked experts.
Amsel, Persson, Musco, Gower, "The Polar Express", arXiv:2505.16932.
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


# ---- modichirag/GPT-opt@cf8f059 gptopt/optim/muon.py::jiacheng ----
def _jiacheng(G, steps):
    """
    Jiacheng optimized polynomials
    """
    assert len(G.shape) >= 2
    abc_list = [
        (3955/1024, -8306/1024, 5008/1024),
        (3735/1024, -6681/1024, 3463/1024),
        (3799/1024, -6499/1024, 3211/1024),
        (4019/1024, -6385/1024, 2906/1024),
        (2677/1024, -3029/1024, 1162/1024),
        (2172/1024, -1833/1024,  682/1024)
    ]
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    if steps > len(abc_list):
        steps = len(abc_list)
    for a, b, c in abc_list[:steps]:
        A = X @ X.mT
        B = (
            b * A + c * A @ A
        )  # adapted from suggestion, and
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


_COMPILED = {}


def PolarExpress(G, steps):   # the class's polar_factorizer slot (polar_method="Jiacheng")
    if not G.is_cuda:
        return _jiacheng(G, steps)
    if "f" not in _COMPILED:
        _COMPILED["f"] = torch.compile(_jiacheng)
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
