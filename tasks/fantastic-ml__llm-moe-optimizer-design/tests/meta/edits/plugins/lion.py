"""Lion baseline (sign of the interpolated momentum, decoupled weight decay).

Reference: google/automl@6a54c87 lion/lion_pytorch.py::Lion, ported verbatim
(step weight decay p *= 1 - lr*wd; update = sign(beta1*m + (1-beta1)*g);
m <- beta2*m + (1-beta2)*g).  Chen et al., "Symbolic Discovery of
Optimization Algorithms", NeurIPS 2023, arXiv:2302.06675.

Hyperparameters follow the reference README (lion/README.md @6a54c87):
betas (0.95, 0.98) (its language-modelling setting) and its AdamW -> Lion
rule ("lr 3-10x smaller, lambda 3-10x larger"): from the AdamW arm's recipe
(weight decay 0.1) Lion takes a peak rate a third of AdamW's, then the rate is
tuned (LR_MULT, per model size).  Betas (0.9, 0.95) and weight decay 0.7 are Wen et
al.'s tuned Lion (arXiv:2509.02046); the token embedding is not decayed (Levanter's mask).  Same grouping and
clipping as the AdamW arm: every tensor is optimised by Lion, >= 2-D tensors
decayed, 1-D gains not, global gradient-norm clip 1.0.

Schedule: the framework default ctx.lr_schedule(peak); the peak transfers
between levels by the ratio of the default recipe's Adam rate.
"""

import torch
import torch.distributed as dist

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

PEAK_LR = 2.262484662398392e-3 / 3   # AdamW reference rate / 3 (README rule)
LR_MULT = 1.0                        # tuned
BETAS = (0.9, 0.95)      # Wen et al.'s tuned Lion (130M/300M/520M; automl's LM setting was (0.95, 0.98))
WEIGHT_DECAY = 0.7       # Wen et al.'s tuned Lion (0.7 / 0.6 / 0.7)
WARMUP = None            # warmup (fraction, or steps if > 1; None = framework default 1%); Wen et al.: 2,000 steps
MIN_LR_RATIO = None      # None = framework default (5%); Wen et al.: 0
MAX_GRAD_NORM = 1.0


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


def clip_global_(params, max_norm, ctx):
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


class Lion(torch.optim.Optimizer):
    r"""Implements Lion algorithm (google/automl@6a54c87 lion/lion_pytorch.py)."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        if not 0.0 <= lr:
            raise ValueError('Invalid learning rate: {}'.format(lr))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError('Invalid beta parameter at index 0: {}'.format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError('Invalid beta parameter at index 1: {}'.format(betas[1]))
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                # Perform stepweight decay
                p.data.mul_(1 - group['lr'] * group['weight_decay'])

                grad = p.grad
                state = self.state[p]
                # State initialization
                if len(state) == 0:
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p)

                exp_avg = state['exp_avg']
                beta1, beta2 = group['betas']

                # Weight update
                update = exp_avg * beta1 + grad * (1 - beta1)
                p.add_(torch.sign(update), alpha=-group['lr'])
                # Decay the momentum running average coefficient
                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)

        return loss


class LionPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        self.ctx = ctx
        self.all = [pi for g in groups.values() for pi in g]
        # Levanter's default mask: every >= 2-D weight except the token embedding
        decay = [pi.param for pi in self.all if pi.param.ndim >= 2 and pi.kind != "embedding"]
        nodecay = [pi.param for pi in self.all if not (pi.param.ndim >= 2 and pi.kind != "embedding")]
        self.peak = PEAK_LR * LR_MULT * _transfer(ctx)
        self.sched = ctx.lr_schedule(self.peak, min_lr_ratio=MIN_LR_RATIO, warmup=WARMUP)
        pg = []
        if decay:
            pg.append({"params": decay, "weight_decay": WEIGHT_DECAY})
        if nodecay:
            pg.append({"params": nodecay, "weight_decay": 0.0})
        self.opt = Lion(pg, lr=self.peak, betas=BETAS) if pg else None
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
    return LionPlugin(groups, ctx)
