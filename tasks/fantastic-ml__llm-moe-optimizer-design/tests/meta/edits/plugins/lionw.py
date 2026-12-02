"""LionW-AdamW baseline (Dang et al.'s Lion with weight decay on the matrices, MuonW shell).

Dang, Wen & Malladi, "The Best Optimizer Depends on Batch Size",
arXiv:2610.08975 (no code released; Appendix F gives the algorithms and tuned
values): Algorithm 2 (Lion: U = sign(b1 M + (1 - b1) G), M <- b2 M +
(1 - b2) G; Chen et al., arXiv:2302.06675) in the Algorithm 1 weight-decay
wrapper W <- (1 - lr wd) W - lr U, on every matrix of the default recipe's
matrix group; the MuonW shell's auxiliary AdamW for the rest (the muonw port's
mapping, at Dang et al.'s 128K MuonW aux scale x 0.707 and aux beta2 0.994).
Hyperparameters: Table 11, LionW at 128K tokens per step: eta_M 5e-5, betas
(0.9, 0.99), lambda_M 8.6, cooldown 0.6 (stable, then linear decay to 0 over
the last 60% of the tokens, no warmup); 131,072 tokens (16 sequences) per step
at every model size (BATCH_SEQS), rates x sqrt(batch / default batch) where
the default batch differs.  LR_MULT / AUX_LR_MULT are tuned.
"""
import math

import torch

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

LION_LR = 5e-5
LR_MULT = 1.0          # tuned
LION_WD = 8.6
LION_BETAS = (0.9, 0.99)
AUX_LR_MULT = 0.707    # Dang et al.'s 128K MuonW aux / 512K MuonW aux
EMBED_LR_REF = 0.7     # record's rate for an RMS-normalised std-1 embedding
HEAD_LR = 0.004
SCALAR_LR = 0.015
AUX_BETAS = (0.8, 0.994)
AUX_EPS = 1e-10
AUX_WD = 0.001


# ---- batch / schedule recipe options (defaults reproduce the base arm) ----
# BATCH_SEQS: constant sequences per step (None = the run's default batch);
# BATCH_PLAN: [(token fraction, sequences), ...] switch points (batch warmup / switch);
# COOLDOWN: None = the default schedule over the run's own steps; else stable, then
#   linear decay to 0 over the last COOLDOWN fraction of the tokens, no warmup;
# SQRT_BATCH_LR: every rate x sqrt(this step's batch / the run's default batch)
#   (square-root rule) whenever the batch differs from the default.
BATCH_SEQS = 16
BATCH_PLAN = None
COOLDOWN = 0.6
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


class LionWPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        self.muon = list(groups["muonh"])
        aux = list(groups["adamh"]) + list(groups["adam"])
        tr = _transfer(ctx)
        self.lr = recipe_schedule(ctx, LION_LR * LR_MULT * tr)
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
        b1, b2 = LION_BETAS
        for pi in self.muon:
            p, g = pi.param, pi.param.grad
            if g is None:
                continue
            st = self.state.setdefault(pi.name, {})
            if "m" not in st:
                st["m"] = torch.zeros_like(p)
            m = st["m"]
            u = torch.sign(m * b1 + g * (1 - b1))
            m.mul_(b2).add_(g, alpha=1 - b2)
            p.mul_(1 - lr * LION_WD)
            p.add_(u, alpha=-lr)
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
    return LionWPlugin(groups, ctx)
