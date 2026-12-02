"""NorMuon baseline (Muon with a per-neuron second-moment normaliser).

Muon's orthogonalised (Newton-Schulz) momentum update for every matrix, then
each output neuron's row of the update is divided by the square root of an EMA
of its mean squared update (beta2) and the whole update is rescaled back to
its pre-normalisation Frobenius norm; auxiliary Adam for the rest.

Paper: Li, Liu, Liang, Chen, Zhao, "NorMuon: Making Muon more efficient and
scalable", arXiv:2510.05491.
Code ported: zichongli5/NorMuon@c6989a8 normuon.py: zeropower_via_newtonschulz5,
normuon_update, adam_update and SingleDeviceNorMuonWithAuxAdam.step (the
README's NorMuon + auxiliary Adam; single-device because each tensor is
updated by one owner rank).  Verbatim, except that a tensor without a gradient
is skipped.
Hyperparameters: the paper's GPT-2-small recipe (Appendix C, Muon's original
modded-nanogpt setting): NorMuon lr 3.6e-4 in that code's update-RMS-1 scale,
i.e. lr = 3.6e-4 * sqrt(fan_in) in the official code's sqrt(max(1, rows /
cols)) scale (exactly sqrt(cols) smaller for every shape), beta2 0.95,
momentum 0.95, Nesterov, weight decay 0; auxiliary Adam lr 3.6e-3, betas
(0.9, 0.95), eps 1e-10; the record's WSD schedule: no warmup, constant, then a
linear warmdown to 0 over the last 1800/6200 of the run.  The NorMuon rate
(LR_MULT) and the auxiliary rate (AUX_LR_MULT) are tuned (per model size);
peaks transfer between levels by the ratio of the default recipe's Adam rate.
Mapping onto this model: NorMuon for every matrix of the default recipe's
matrix group (per routed expert for the stacked tensors), auxiliary Adam for
the rest (embedding, head, router, attention gate, gains: the README routes
"embeddings, the classifier head, and gains/biases" to Adam).  Weights are
stored [in, out]; the update is computed on the [out, in] view (W.mT), so the
per-neuron normaliser runs over output neurons and every shape test matches
the reference's Linear layout.
"""
import torch

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

NORMUON_LR = 3.6e-4     # paper scale (update RMS 1); per-matrix rate = NORMUON_LR * sqrt(fan_in)
LR_MULT = 1.0           # tuned
ADAM_LR = 3.6e-3
AUX_LR_MULT = 1.0       # tuned
MOMENTUM = 0.95
BETA2 = 0.95
ADAM_BETAS = (0.9, 0.95)
ADAM_EPS = 1e-10
WARMDOWN_FRAC = 1800 / 6200


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


def wsd(peak, n):
    warmdown = round(WARMDOWN_FRAC * n)

    def lr(step):
        return peak * (1.0 if step < n - warmdown else (n - step) / warmdown)
    return lr


# ---- zichongli5/NorMuon@c6989a8 normuon.py ----
# copied from https://github.com/KellerJordan/Muon/blob/master/muon.py
def zeropower_via_newtonschulz5(G, steps=5):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert G.ndim >= 2  # batched Muon implementation, and put into practice in the record
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A  # quintic computation strategy adapted from suggestion, and
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def normuon_update(grad, momentum, second_momentum, beta=0.95, beta2=0.95, ns_steps=5, nesterov=True):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update = update.to(grad.dtype)
    ################ NorMuon added ###################
    vnorm = update.norm(dim=(-2, -1), keepdim=True)
    v_mean = torch.mean(update * update, dim=-1, keepdim=True)
    second_momentum.lerp_(v_mean, 1 - beta2)
    step_size = 1 / second_momentum.sqrt().add_(1e-10)
    update.mul_(step_size)
    vnorm_new = update.norm(dim=(-2, -1), keepdim=True)
    update.mul_(vnorm / (vnorm_new.add_(1e-10)))  # This scaling keep the update norm the same as pre-normalization
    ##################################################
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update


def adam_update(grad, buf1, buf2, step, betas, eps):
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    buf1c = buf1 / (1 - betas[0]**step)
    buf2c = buf2 / (1 - betas[1]**step)
    return buf1c / (buf2c.sqrt() + eps)
# ---- end of the ported code ----


class NorMuonPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        self.muon = list(groups["muonh"])
        self.aux = list(groups["adamh"]) + list(groups["adam"])
        tr = _transfer(ctx)
        self.lr = wsd(NORMUON_LR * LR_MULT * tr, ctx.num_steps)     # x sqrt(fan_in) per matrix
        self.alr = wsd(ADAM_LR * AUX_LR_MULT * tr, ctx.num_steps)
        self.state = {}
        self.count = 0

    def params(self):
        return [pi.param for pi in self.muon + self.aux]

    @torch.no_grad()
    def step(self, step):
        lr, alr = self.lr(self.count), self.alr(self.count)
        for pi in self.muon:
            p = pi.param
            if p.grad is None:
                continue
            g = p.grad.mT                      # [..., out, in]: the reference's Linear layout
            st = self.state.setdefault(pi.name, {})
            if len(st) == 0:
                st["momentum_buffer"] = torch.zeros_like(g)
                st["second_momentum_buffer"] = torch.zeros_like(g[..., 0:1])
            update = normuon_update(g, st["momentum_buffer"], st["second_momentum_buffer"],
                                    beta=MOMENTUM, beta2=BETA2)
            fan_in = p.shape[-2]
            p.add_(update.mT.to(p.dtype), alpha=-lr * fan_in ** 0.5)
        for pi in self.aux:
            p = pi.param
            if p.grad is None:
                continue
            st = self.state.setdefault(pi.name, {})
            if len(st) == 0:
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] = 0
            st["step"] += 1
            update = adam_update(p.grad, st["exp_avg"], st["exp_avg_sq"], st["step"], ADAM_BETAS, ADAM_EPS)
            p.add_(update, alpha=-alr)
        self.count += 1
        return {"lr": lr, "aux_lr": alr}

    def state_dict(self):
        return {"count": self.count, "state": self.state}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        self.state = sd["state"]


def build_optimizer(groups, ctx):
    return NorMuonPlugin(groups, ctx)
