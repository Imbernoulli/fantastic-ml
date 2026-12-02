"""The starter recipe (MuonH + AdamH + Adam) with a batch / schedule recipe.

The default arm's optimizer (MuonHRecipe, unchanged update) run with a
different batch-size plan or learning-rate schedule:
  * muonh_b128k -- 131,072 tokens (16 sequences) per step at every model size
    (Dang, Wen & Malladi, "The Best Optimizer Depends on Batch Size",
    arXiv:2610.08975: MuonH's tuned recipe at 128K); at a constant batch the
    starter's own compute-scaling rule gives every hyperparameter for that
    batch (lr and Adam lr ~ sqrt(tokens per batch), beta2, epsilon), on the
    default schedule over the run's own steps;
  * muonh_wsd -- the default batch with Dang et al.'s stable-then-decay
    schedule for MuonH (cooldown 0.4, Table 14; the modded-nanogpt Track-3
    shape: no warmup, linear decay to 0 over the last 40% of the tokens).
With every option at its default this is exactly the default arm.
"""
import dataclasses
import math

from moe_lm.config import MoeHeuristic
from moe_lm.optim import MuonHRecipe

PER_PARAMETER = True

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
MOMENTUM = None        # MuonH momentum (None = the default recipe's 0.95)
LR_MULT = 1.0          # both peaks (MuonH rate and Adam rate) x LR_MULT; 1.0 = the starter's own rates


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


def build_optimizer(groups, ctx):
    cfg = ctx.defaults
    sqrt_rule = None
    if BATCH_SEQS and not BATCH_PLAN:
        # the starter's own rule for this batch (rates, beta2, epsilon); no extra sqrt factor
        cfg = MoeHeuristic().build_optimizer_config(BATCH_SEQS, float(ctx.tokens), ctx.hidden_dim, seq_len=ctx.seq_len)
        sqrt_rule = False
    if MOMENTUM is not None:
        cfg = dataclasses.replace(cfg, momentum=MOMENTUM)
    opt = MuonHRecipe(groups, ctx, cfg)
    opt.lr = recipe_schedule(ctx, cfg.learning_rate * LR_MULT, sqrt_rule)
    opt.adam_lr = recipe_schedule(ctx, cfg.adam_lr * LR_MULT, sqrt_rule)
    return opt
