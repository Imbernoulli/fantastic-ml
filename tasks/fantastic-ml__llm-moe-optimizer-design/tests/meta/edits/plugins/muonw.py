"""MuonW baseline (Muon with decoupled weight decay: Hyperball's weight-decay baseline).

Muon with decoupled weight decay on every matrix of the default recipe's matrix
group (per routed expert for the stacked [E, in, out] tensors); the same code's
auxiliary AdamW, with its separate rates, for the rest.  It is the
weight-decay counterpart of the default MuonH (same momentum; weight decay
where MuonH keeps each matrix on a sphere).  Its polar map is the Track-3
record's 12-step (2, -1.5, 0.5) iteration; the framework's MuonH uses a
5-step quintic.

Reference: KellerJordan/modded-nanogpt@4ea6b93 records/track_3_optimization/
train_gpt_simple.py, the track's tuned baseline (its README: "tuned Muon with
aux AdamW = result #36"; "Adam embed/proj/1D lr=.7/.004/.015 wd=0.001, Muon
lr=.025 wd=.05"), the MuonW that the Hyperball paper compares MuonH against.
Ported verbatim: zeropower_via_newtonschulz5 (12 steps of the (2, -1.5, 0.5)
quintic, bfloat16, X / (||X||_F + 1e-7)), muon_update (EMA momentum 0.95,
Nesterov via lerp, update scaled by max(1, rows / cols) ** 0.5 of the [out, in]
weight, torch.compile) and Muon.step (p *= 1 - lr * weight_decay, then
p -= lr * update).  Hyperparameters: Muon lr 0.025, weight_decay 0.05, mu
0.95; auxiliary AdamW betas (0.8, 0.95), eps 1e-10, weight_decay 0.001, rates
embed 0.7 / proj (head) 0.004 / 1-D 0.015.
Mapping onto this model (stated deviations):
  * weights are stored [in, out]: rows / cols of the reference is
    shape[-1] / shape[-2];
  * the record's embedding has RMS-1 rows that are RMS-normalised after the
    lookup, so only their direction matters; this model's embedding rows have
    std = the init std (0.5 / sqrt(d)) and are also RMS-normalised after the
    lookup, so the embed rate is transferred as 0.7 x init_std (the same
    per-step relative row change); the
    auxiliary weight decay 0.001 is kept as is (relative to the smaller rows
    it is weaker per step than in the record);
  * the router and the attention gate (2-D, not in the default recipe's matrix
    group) take the proj (head) rate; the norm gains the 1-D rate;
  * Muon rate (LR_MULT) and all auxiliary rates together (AUX_LR_MULT) are
    tuned (per model size), on the framework default schedule (shared with the
    Muon port; COOLDOWN=0.7 is the record's own stable-then-decay schedule, the
    muonw_wsd baseline); peaks transfer
    between levels by the ratio of the default recipe's Adam rate.
Paper: Wen, Dang, Lyu, Ma, Liang, "Fantastic Pretraining Optimizers II:
Hyperball", arXiv:2606.16899 (MuonW); Jordan et al., "Muon" (2024).
"""
import math

import torch

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

MUON_LR = 0.025
LR_MULT = 1.0          # tuned
MUON_WD = 0.05
MU = 0.95
AUX_LR_MULT = 1.0      # tuned
EMBED_LR_REF = 0.7     # record's rate for an RMS-normalised std-1 embedding
HEAD_LR = 0.004
SCALAR_LR = 0.015
AUX_BETAS = (0.8, 0.95)
AUX_EPS = 1e-10
AUX_WD = 0.001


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


# ---- modded-nanogpt@4ea6b93 records/track_3_optimization/train_gpt_simple.py ----
def zeropower_via_newtonschulz5(G):
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def _muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, update.size(-1) / update.size(-2))**0.5     # max(1, out / in) on [in, out]
    return update


_COMPILED = {}


def muon_update(grad, momentum, mu=0.95):
    if not grad.is_cuda:
        return _muon_update(grad, momentum, mu)
    if "f" not in _COMPILED:
        _COMPILED["f"] = torch.compile(_muon_update)
    return _COMPILED["f"](grad, momentum, mu)


class MuonWPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        self.muon = list(groups["muonh"])
        aux = list(groups["adamh"]) + list(groups["adam"])
        tr = _transfer(ctx)
        self.lr = recipe_schedule(ctx, MUON_LR * LR_MULT * tr)
        init_std = 0.5 / math.sqrt(ctx.hidden_dim)          # the model's embedding init std
        rate = {"embedding": EMBED_LR_REF * init_std, "lm_head": HEAD_LR, "router": HEAD_LR,
                "attn_gate": HEAD_LR, "norm_gain": SCALAR_LR}
        by_rate = {}
        for pi in aux:
            r = rate.get(pi.kind, SCALAR_LR if pi.param.ndim < 2 else HEAD_LR)
            by_rate.setdefault(r, []).append(pi.param)
        pg = [{"params": ps, "peak": r * AUX_LR_MULT * tr} for r, ps in sorted(by_rate.items())]
        cuda = any(p.is_cuda for g in pg for p in g["params"])
        self.adamw = torch.optim.AdamW([{"params": g["params"], "lr": g["peak"]} for g in pg], betas=AUX_BETAS,
                                       eps=AUX_EPS, weight_decay=AUX_WD, fused=cuda) if pg else None
        self.aux_sched = [recipe_schedule(ctx, g["peak"]) for g in pg]
        self.state = {}
        self.count = 0
        self.params_ = [pi.param for pi in self.muon + aux]

    def params(self):
        return self.params_

    @torch.no_grad()
    def step(self, step):
        lr = self.lr(self.count)
        for pi in self.muon:
            p = pi.param
            if p.grad is None:
                continue
            st = self.state.setdefault(pi.name, {})
            if "momentum" not in st:
                st["momentum"] = torch.zeros_like(p)
            update = muon_update(p.grad, st["momentum"], mu=MU)
            p.mul_(1 - lr * MUON_WD)
            p.add_(update.to(p.dtype), alpha=-lr)
        if self.adamw is not None:
            for grp, sch in zip(self.adamw.param_groups, self.aux_sched):
                grp["lr"] = sch(self.count)
            self.adamw.step()
        self.count += 1
        return {"lr": lr}

    def state_dict(self):
        return {"count": self.count, "state": self.state, "adamw": self.adamw.state_dict() if self.adamw else None}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        self.state = sd["state"]
        if self.adamw is not None and sd["adamw"] is not None:
            self.adamw.load_state_dict(sd["adamw"])


def build_optimizer(groups, ctx):
    return MuonWPlugin(groups, ctx)
