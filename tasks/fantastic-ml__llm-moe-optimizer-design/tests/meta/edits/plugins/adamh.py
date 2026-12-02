"""AdamH baseline (HyperBall on Adam): Adam directions applied as fixed-norm
(hyperball) steps on every matrix.

Each matrix keeps its Frobenius norm: a step moves it by lr * ||W|| along the
normalised bias-corrected Adam direction m / (sqrt(v) + eps) and projects it
back onto the sphere of its own radius (per expert for the stacked [E, in, out]
tensors); there is no weight decay.  Plain Adam for the token embedding, the
router, the attention gate and the norm gains.

Reference (ported verbatim): the AdamH recipe released with the codebase the
starter recipe comes from, for this model family -- its AdamH optimizer config
(groups: adamh = attention and the other >= 2-D matrices, incl. the output
head and the GatedNorm matrices; adamh_expert = routed and shared expert
matrices, at the same rate by default; adam = token embedding, router,
attention gate, 1-D gains; each group is clip_by_global_norm(1.0) followed by
its transform INSIDE a multi-transform, so each group is clipped by its own
global norm), its scale_by_adamh (Adam moments with bias correction, then the
scale-invariant step, per leading index of > 2-D tensors), and the
AdamH-tuned compute-scaling heuristic that went with it (a 186-run sweep):
adam_lr = 0.025469 * tokens^-0.2813 * d^-0.3678 * sqrt(tokens per batch)
(cap 0.05), AdamH lr = 13/3 * adam_lr, epsilon = 9.676e-18 * sqrt(tokens /
tokens per batch), beta1 0.9062, beta2 = clip(0.999^(tpb / 131072), 0.95,
0.9999), max_grad_norm 1.0, linear schedule with warmup 0.1 and min_lr_ratio
0.0.
Paper: Wen, Dang, Lyu, Ma, Liang, "Fantastic Pretraining Optimizers II:
Hyperball", arXiv:2606.16899.

Deviations: the heuristic's z_loss_weight 1e-4 is a loss term, which the
optimizer cannot change (the training loss is fixed by the task); the
heuristic was fitted on a 64-expert variant at a shorter context (it is written in tokens per
batch, so it applies to this model's batches unchanged).  LR_MULT scales
both AdamH and Adam rates (tuned; 1.0 = the heuristic).
"""

import math

import torch
import torch.distributed as dist

from moe_lm.optim import PluginOptimizer, hyperball_

PER_PARAMETER = True

LR_MULT = 1.0                     # tuned; 1.0 = the AdamH heuristic

# MoeAdamHHeuristic @ 8586719b524b
LR_COEFF = 0.025469
LR_TOKENS_EXP = -0.2813
LR_DIM_EXP = -0.3678
ADAMH_RATIO = 13 / 3
EPSILON_COEFF = 9.676e-18
BETA1 = 0.9062
BETA2_BASE = 0.999
BETA2_REF_TPB = 131_072
MAX_GRAD_NORM = 1.0
MIN_LR_RATIO = 0.0
WARMUP = 0.1
MAX_LR = 0.05
MIN_BETA2, MAX_BETA2 = 0.95, 0.9999

ADAMH_KINDS = {"attn_matrix", "gated_norm", "lm_head"}
EXPERT_KINDS = {"expert_matrix", "shared_matrix"}


def heuristic(ctx):
    tpb = ctx.batch_size * ctx.seq_len
    tokens = float(ctx.tokens)
    d = ctx.hidden_dim
    adam_lr = min(MAX_LR, LR_COEFF * tokens ** LR_TOKENS_EXP * d ** LR_DIM_EXP * math.sqrt(tpb))
    lr = min(MAX_LR, ADAMH_RATIO * adam_lr)
    eps = EPSILON_COEFF * math.sqrt(tokens / tpb)
    beta2 = max(MIN_BETA2, min(MAX_BETA2, BETA2_BASE ** (tpb / BETA2_REF_TPB)))
    return lr, adam_lr, eps, beta2


def _group_of(pi):
    if pi.kind in EXPERT_KINDS:
        return "adamh_expert"
    if pi.kind in ADAMH_KINDS or (pi.kind not in {"embedding", "router", "attn_gate", "norm_gain"}
                                  and pi.param.ndim >= 2):
        return "adamh"
    return "adam"


def clip_group_(params, max_norm, ctx):
    """optax.clip_by_global_norm over one group (across ranks when sharded)."""
    grads = [p.grad for p in params if p.grad is not None]
    dev = next((p.device for p in params), torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    sq = torch.zeros((), dtype=torch.float32, device=dev)
    for g in grads:
        sq += g.float().pow(2).sum()
    if ctx.extra.get("sharded") and dist.is_initialized():
        dist.all_reduce(sq, group=ctx.process_group)
    norm = sq.sqrt()
    # optax: updates * max_norm / max(norm, max_norm)
    coef = max_norm / torch.maximum(norm, torch.tensor(max_norm, device=norm.device))
    for g in grads:
        g.mul_(coef.to(g.dtype))
    return norm


class AdamHPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        self.ctx = ctx
        self.g = {"adamh": [], "adamh_expert": [], "adam": []}
        for lst in groups.values():
            for pi in lst:
                self.g[_group_of(pi)].append(pi)
        lr, adam_lr, self.eps, self.beta2 = heuristic(ctx)
        self.lr = ctx.lr_schedule(lr * LR_MULT, min_lr_ratio=MIN_LR_RATIO, warmup=WARMUP)
        self.adam_lr = ctx.lr_schedule(adam_lr * LR_MULT, min_lr_ratio=MIN_LR_RATIO, warmup=WARMUP)
        self.state = {}
        self.count = 0

    def params(self):
        return [pi.param for lst in self.g.values() for pi in lst]

    def _moments(self, pi, t):
        p, g = pi.param, pi.param.grad
        st = self.state.setdefault(pi.name, {"mu": torch.zeros_like(p), "nu": torch.zeros_like(p)})
        st["mu"].mul_(BETA1).add_(g, alpha=1 - BETA1)
        st["nu"].mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
        return (st["mu"] / (1 - BETA1 ** t)) / ((st["nu"] / (1 - self.beta2 ** t)).sqrt() + self.eps)

    @torch.no_grad()
    def step(self, step):
        lr, alr = self.lr(self.count), self.adam_lr(self.count)
        t = self.count + 1
        for name in ("adamh", "adamh_expert", "adam"):
            pis = [pi for pi in self.g[name] if pi.param.grad is not None]
            if MAX_GRAD_NORM:
                clip_group_([pi.param for pi in self.g[name]], MAX_GRAD_NORM, self.ctx)
            for pi in pis:
                u = self._moments(pi, t)
                if name == "adam":
                    pi.param.add_(u, alpha=-alr)
                else:
                    hyperball_(pi.param, u, lr, per_leading=pi.param.ndim > 2, clamp_new=False)
        self.count += 1
        return {"lr": lr, "adam_lr": alr}

    def state_dict(self):
        return {"count": self.count, "state": self.state}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        self.state = sd["state"]


def build_optimizer(groups, ctx):
    return AdamHPlugin(groups, ctx)
