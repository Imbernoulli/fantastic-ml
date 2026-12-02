"""Scion baseline (norm-constrained linear-minimisation-oracle updates).

Every parameter is updated by -lr * scale * lmo(momentum), the LMO of a
per-layer norm ball: the spectral norm for matrices (Newton-Schulz
orthogonalisation, scaled by sqrt(max(1, d_out / d_in))) and the sign
(l-infinity) norm for the embedding, the output head and the other non-matrix
tensors; the "constrained" variant shrinks the weights by (1 - lr) every step,
which is decoupled weight decay.

Paper: Pethick, Xie, Antonakopoulos, Zhu, Silveti-Falls, Cevher, "Training
Deep Learning Models with Norm-Constrained LMOs", ICML 2025, arXiv:2502.07529.
Code ported: LIONS-EPFL/scion@756fa8b scion.py: Spectral, Sign, norm_dict,
Scion.step, zeropower_via_newtonschulz5.  Verbatim, except: Sign.lmo's
`d_out, d_in = g.shape` moves under `if self.normalized` (1-D gains take the
unnormalised sign LMO); the Newton-Schulz map and the spectral scale act on
the last two dims (batched over routed experts; weights are stored [in, out],
so d_out / d_in = shape[-1] / shape[-2]); unused norms are not carried.
Hyperparameters: Wen, Hall, Ma, Liang, arXiv:2509.02046, tuned Scion (130M,
1x Chinchilla; Wen et al.'s released sweep results, .../scion/130m/1/result.json
best_config), as Levanter's ScionConfig runs it: spectral rate 0.016,
scion_to_signum_lr 0.2, momentum 0.95 (EMA, both paths), weight decay 0.1,
backend_steps 10, max_grad_norm 1 applied to the sign path only (Levanter
clips the signum branch, never the spectral one), WSD with no warmup, constant
for 20% of the steps and linear to 0 over the last 80%.  In the official
code's terms: Spectral(max=True, steps=10), momentum = 1 - 0.95, constrained
rate lr_c = weight_decay * lr with scale 1 / weight_decay (= Levanter's
decoupled decay p(1 - 0.1 lr) - lr * lmo); Sign(normalized=False) with scale
0.2 / weight_decay, constrained for decayed tensors, unconstrained otherwise.
Mapping: spectral LMO for the default recipe's matrix group; sign LMO for the
rest -- decayed (Levanter's default mask decays Linear weights incl. the
untied head): the output head, router and attention gate; not decayed: the
token embedding and the norm gains.  The spectral rate is tuned (LR_MULT;
the sign rate is tied to it by the 0.2 ratio, as in the tuned config); peaks
transfer between levels by the ratio of the default recipe's Adam rate.
"""
import torch
import torch.distributed as dist

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

SCION_LR = 0.016
LR_MULT = 1.0              # tuned
SIGN_RATIO = 0.2           # scion_to_signum_lr
SCION_WD = 0.1
MOMENTUM = 0.95
DECAY_FRAC = 0.8
SIGN_MAX_GRAD_NORM = 1.0


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


# ---- LIONS-EPFL/scion@756fa8b scion.py ----
def _zeropower_via_newtonschulz5(G, steps=5):
    """
    From: https://github.com/KellerJordan/modded-nanogpt/blob/master/records/101724_DistributedMuon/22d24867-eb5a-4fcc-ae2c-263d0277dfd1.txt
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.
    (Batched over leading dims.)
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A  # adapted from suggestion, and
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


_COMPILED = {}


def zeropower_via_newtonschulz5(G, steps=5):
    if not G.is_cuda:
        return _zeropower_via_newtonschulz5(G, steps)
    if "f" not in _COMPILED:
        _COMPILED["f"] = torch.compile(_zeropower_via_newtonschulz5)
    return _COMPILED["f"](G, steps)


class Norm:
    def lmo(self, g):
        raise NotImplementedError


class Spectral(Norm):
    def __init__(self, max=False, normalized=True, steps=5):
        self.max = max
        self.steps = steps
        self.normalized = normalized

    def lmo(self, g):
        g = zeropower_via_newtonschulz5(g, steps=self.steps).to(g.dtype)
        d_in, d_out = g.shape[-2], g.shape[-1]          # [in, out] storage
        if self.normalized:
            scale = (d_out / d_in)**0.5
        else:
            scale = d_out**0.5
        if self.max:
            scale = max(1, scale)
        g *= scale
        return g


class Sign(Norm):
    def __init__(self, zero_init=False, normalized=True):
        self.zero_init = zero_init
        self.normalized = normalized

    def lmo(self, g):
        if self.normalized:
            d_out, d_in = g.shape
            return (1/d_in)*torch.sign(g)
        else:
            return torch.sign(g)


norm_dict = {
    'Spectral': Spectral,
    'Sign': Sign,
}
# ---- end of the ported code ----


def wsd(peak, n):
    decay_steps = int(DECAY_FRAC * n)
    stable = n - decay_steps

    def lr(step):
        return peak * (1.0 if step < stable else max(0.0, 1.0 - (step - stable) / decay_steps))
    return lr


class ScionPlugin(PluginOptimizer):
    """Scion.step over the hook's groups (group dicts as in the official class)."""

    def __init__(self, groups, ctx):
        self.ctx = ctx
        spectral = list(groups["muonh"])
        rest = list(groups["adamh"]) + list(groups["adam"])
        # Levanter's create_mask: every Linear except embedding / lm_head is spectral; the MoE router and the
        # attention gate are Linears, so they join the spectral group (decayed); lm_head is the decayed sign group
        to_spectral = [pi for pi in rest if pi.kind in ("router", "attn_gate")]
        spectral = spectral + to_spectral
        rest = [pi for pi in rest if pi.kind not in ("router", "attn_gate")]
        decayed = [pi for pi in rest if pi.kind == "lm_head"]
        dnames = {pi.name for pi in decayed}
        undecayed = [pi for pi in rest if pi.name not in dnames]
        tr = _transfer(ctx)
        lr_c = SCION_WD * SCION_LR * LR_MULT * tr            # constrained rate = weight decay * lr
        self.sched = wsd(lr_c, ctx.num_steps)
        self.param_groups = [
            # lr_mult scales both the step and the decay of a group (Levanter: signum_lr = ratio x lr, then
            # add_decayed_weights(wd) and scale(-signum_lr)), so the sign path decays by 1 - ratio*wd*lr
            dict(params=spectral, norm='Spectral', norm_kwargs=dict(max=True, steps=10), scale=1.0 / SCION_WD,
                 momentum=1 - MOMENTUM, unconstrained=False, lr_mult=1.0),
            dict(params=decayed, norm='Sign', norm_kwargs=dict(normalized=False), scale=1.0 / SCION_WD,
                 momentum=1 - MOMENTUM, unconstrained=False, lr_mult=SIGN_RATIO),
            dict(params=undecayed, norm='Sign', norm_kwargs=dict(normalized=False), scale=1.0 / SCION_WD,
                 momentum=1 - MOMENTUM, unconstrained=True, lr_mult=SIGN_RATIO),
        ]
        self.sign_params = [pi.param for pi in decayed + undecayed]
        self.state = {}
        self.count = 0

    def params(self):
        return [pi.param for g in self.param_groups for pi in g["params"]]

    def _clip_sign(self):
        grads = [p.grad for p in self.sign_params if p.grad is not None]
        dev = grads[0].device if grads else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sq = torch.zeros((), dtype=torch.float32, device=dev)
        for g in grads:
            sq += g.float().pow(2).sum()
        if self.ctx.extra.get("sharded") and dist.is_initialized():
            dist.all_reduce(sq, group=self.ctx.process_group)
        coef = SIGN_MAX_GRAD_NORM / torch.maximum(sq.sqrt(), torch.tensor(SIGN_MAX_GRAD_NORM, device=dev))
        for g in grads:
            g.mul_(coef.to(g.dtype))

    @torch.no_grad()
    def step(self, step):
        lr = self.sched(self.count)
        if SIGN_MAX_GRAD_NORM:
            self._clip_sign()
        for group in self.param_groups:
            momentum = group['momentum']
            scale = group['scale']
            unconstrained = group['unconstrained']
            norm_backend = norm_dict[group['norm']](**group['norm_kwargs'])
            for pi in group['params']:
                p = pi.param
                g = p.grad
                if g is None:
                    continue
                state = self.state.setdefault(pi.name, {})
                if momentum != 1:
                    if 'momentum_buffer' not in state.keys():
                        state['momentum_buffer'] = torch.zeros_like(g)
                    buf = state['momentum_buffer']
                    buf.mul_(1-momentum).add_(g, alpha=momentum)
                    g = buf
                update = scale * norm_backend.lmo(g)
                lr_g = lr * group['lr_mult']
                if not unconstrained:
                    p.mul_(1-lr_g)
                p.add_(update, alpha=-lr_g)
        self.count += 1
        return {"lr": lr}

    def state_dict(self):
        return {"count": self.count, "state": self.state}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        self.state = sd["state"]


def build_optimizer(groups, ctx):
    return ScionPlugin(groups, ctx)
