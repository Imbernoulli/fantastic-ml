"""AdamW baseline (decoupled weight decay, global-norm clipping).

Reference: Loshchilov & Hutter, "Decoupled Weight Decay Regularization",
ICLR 2019, arXiv:1711.05101; the update is torch.optim.AdamW (fused), with the
recipe of nanoGPT (karpathy/nanoGPT@93a43d9
train.py + model.py configure_optimizers): betas (0.9, 0.95), eps 1e-8,
weight decay 0.1 on every >= 2-D tensor and none on 1-D tensors, global
gradient-norm clip 1.0.

Mapping onto this model: every parameter tensor is optimised by AdamW. The
>= 2-D tensors (attention / expert / shared matrices, GatedNorm matrices, the
output head, the token embedding, the router and the attention gate) are
decayed; the 1-D norm gains are not. The global gradient norm is the norm over
EVERY parameter (summed across ranks when the optimizer is sharded).

Schedule: the framework default ctx.lr_schedule(peak) (linear warmup, linear
decay), identical to the default arm's.
Peak rate: PEAK_LR at the smallest level, transferred to the other levels by
the ratio of the default recipe's Adam rate (ctx.defaults.adam_lr) between levels.
LR_MULT is the tuning knob (per model size).
"""

import math

import torch
import torch.distributed as dist

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

PEAK_LR = 2.262484662398392e-3   # = the default recipe's Adam rate at the smallest level
LR_MULT = 1.0                    # tuned
BETAS = (0.9, 0.95)
EPS = 1e-8
WEIGHT_DECAY = 0.1
MAX_GRAD_NORM = 1.0


# ---- batch / schedule recipe options (defaults reproduce the base arm) ----
# BATCH_SEQS: constant sequences per step (None = the run's default batch);
# BATCH_PLAN: [(token fraction, sequences), ...] switch points (batch warmup / switch);
# COOLDOWN: None = the default schedule over the run's own steps; else stable, then
#   linear decay to 0 over the last COOLDOWN fraction of the tokens, no warmup;
# SQRT_BATCH_LR: every rate x sqrt(this step's batch / the run's default batch)
#   (square-root rule) whenever the batch differs from the default.
BATCH_SEQS = None
BATCH_PLAN = None
COOLDOWN = None
SQRT_BATCH_LR = True


def _plan(ctx):
    if not BATCH_SEQS and not BATCH_PLAN:
        return None
    total = ctx.tokens // ctx.seq_len
    plan = BATCH_PLAN or [(0.0, BATCH_SEQS)]
    out, done = [], 0
    while done < total:
        b = [s for t, s in plan if done / total >= t][-1]
        b = min(b, total - done)
        out.append(b)
        done += b
    return out


if BATCH_SEQS or BATCH_PLAN:
    def batch_sizes(ctx):
        return _plan(ctx)


def recipe_schedule(ctx, peak, sqrt_rule=None):
    """Per-step rate for this arm's batch plan and schedule (k = updates applied)."""
    sizes = _plan(ctx) or [ctx.batch_size] * ctx.num_steps
    n = len(sizes)
    total = sum(sizes)
    cum = [0]
    for b in sizes[:-1]:
        cum.append(cum[-1] + b)
    base = ctx.lr_schedule(peak) if COOLDOWN is None else None

    def lr(k):
        k = min(k, n - 1)
        use_sqrt = SQRT_BATCH_LR if sqrt_rule is None else sqrt_rule
        mult = math.sqrt(sizes[k] / ctx.batch_size) if use_sqrt else 1.0
        if COOLDOWN is None:
            return base(k) * mult
        prog = cum[k] / total
        eta = 1.0 if prog < 1 - COOLDOWN else (1 - prog) / COOLDOWN
        return peak * eta * mult
    return lr
# ---- end of the recipe options ----


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


def clip_global_(params, max_norm, ctx):
    """torch.nn.utils.clip_grad_norm_ over all parameters, across ranks when sharded."""
    grads = [p.grad for p in params if p.grad is not None]
    dev = grads[0].device if grads else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sq = torch.zeros((), dtype=torch.float32, device=dev)
    for g in grads:
        sq += g.float().pow(2).sum()
    if ctx.extra.get("sharded") and dist.is_initialized():
        dist.all_reduce(sq, group=ctx.process_group)
    norm = sq.sqrt()
    coef = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
    for g in grads:
        g.mul_(coef.to(g.dtype))
    return norm


class AdamWPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        self.ctx = ctx
        self.all = [pi for g in groups.values() for pi in g]
        decay = [pi.param for pi in self.all if pi.param.ndim >= 2]
        nodecay = [pi.param for pi in self.all if pi.param.ndim < 2]
        self.peak = PEAK_LR * LR_MULT * _transfer(ctx)
        self.sched = recipe_schedule(ctx, self.peak)
        pg = []
        if decay:
            pg.append({"params": decay, "weight_decay": WEIGHT_DECAY})
        if nodecay:
            pg.append({"params": nodecay, "weight_decay": 0.0})
        cuda = any(p.is_cuda for p in decay + nodecay)
        self.opt = torch.optim.AdamW(pg, lr=self.peak, betas=BETAS, eps=EPS, fused=cuda) if pg else None
        self.count = 0

    def params(self):
        return [pi.param for pi in self.all]

    @torch.no_grad()
    def step(self, step):
        lr = self.sched(self.count)
        norm = clip_global_(self.params(), MAX_GRAD_NORM, self.ctx) if MAX_GRAD_NORM else None
        if self.opt is not None:
            for g in self.opt.param_groups:
                g["lr"] = lr
            self.opt.step()
        self.count += 1
        out = {"lr": lr}
        if norm is not None:
            out["grad_norm"] = float(norm)
        return out

    def state_dict(self):
        return {"count": self.count, "opt": self.opt.state_dict() if self.opt else None}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        if self.opt is not None and sd["opt"] is not None:
            self.opt.load_state_dict(sd["opt"])


def build_optimizer(groups, ctx):
    return AdamWPlugin(groups, ctx)
