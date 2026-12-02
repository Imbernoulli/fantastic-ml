"""MARS baseline (MARS-AdamW: variance-reduced, gradient-corrected AdamW).

AdamW on a corrected gradient c_t = g_t + gamma * beta1 / (1 - beta1) *
(g_t - g_{t-1}) (the "approximate" MARS: the previous step's gradient stands in
for the gradient at the previous point on the current batch), each tensor's
c_t clipped to unit norm, then Adam moments of c_t with bias correction and
decoupled weight decay.  Every tensor is optimised by MARS.

Paper: Yuan, Liu, Wu, Zhou, Gu, "MARS: Unleashing the Power of Variance
Reduction for Training Large Models", ICML 2025, arXiv:2411.10438.
Code ported: AGI-Arena/MARS@4831e28 MARS/optimizers/mars.py (exists,
update_fn, class MARS, NewtonSchulz), verbatim (__setstate__ dropped).
Grouping: the official GPT-2 recipe's (MARS/model.py configure_optimizers):
Linear weights decayed; norms and embeddings not.  Here: every matrix of the
default recipe's matrix group, the output head, the router and the attention
gate decayed; the token embedding and the norm gains not.  Global gradient
clip 1.0 (config/train_gpt2_small_mars.py grad_clip).
Hyperparameters: Wen, Hall, Ma, Liang, arXiv:2509.02046, tuned MARS (130M, 1x
Chinchilla; Wen et al.'s released sweep results, .../mars/130m/1/result.json best_config):
betas (0.9, 0.95), eps 1e-25, gamma 0.025, weight decay 0.1, mars-adamw,
is_approx True, optimize_1d True.  The peak rate is tuned (PEAK_LR x LR_MULT;
reference 0.016) on the framework default schedule; peaks transfer between
levels by the ratio of the default recipe's Adam rate.
A stacked routed-expert tensor [E, in, out] is one parameter, so the per-tensor
c_t clip acts on the whole stack, as the official code does for any tensor.
"""
import math

import torch
import torch.distributed as dist

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

PEAK_LR = 0.016
LR_MULT = 1.0          # tuned
WEIGHT_DECAY = 0.1
MAX_GRAD_NORM = 1.0
BETAS = (0.9, 0.95)    # Wen et al. 130M-1x; their tuned beta1 rises with scale (0.95 at 520M, 0.98 at 300M)
GAMMA = 0.025
WARMUP = None          # LR warmup fraction (None = the framework default, 1%); Wen et al.'s tuned MARS warms up 9-39% of the run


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
    coef = torch.clamp(max_norm / (sq.sqrt() + 1e-6), max=1.0)
    for g in grads:
        g.mul_(coef.to(g.dtype))


# ---- AGI-Arena/MARS@4831e28 MARS/optimizers/mars.py ----
def exists(val):
    return val is not None

def update_fn(p, grad, exp_avg, exp_avg_sq, lr, wd, beta1, beta2, last_grad, eps, amsgrad, max_exp_avg_sq, step, gamma,
              mars_type, is_grad_2d, optimize_1d, lr_1d_factor, betas_1d, weight_decay_1d):
    # optimize_1d: use MARS for 1d para, not: use AdamW for 1d para
    if optimize_1d or is_grad_2d:
        c_t = (grad - last_grad).mul(gamma * (beta1 / (1. - beta1))).add(grad)
        c_t_norm = torch.norm(c_t)
        if c_t_norm > 1.:
            c_t = c_t / c_t_norm
        exp_avg.mul_(beta1).add_(c_t, alpha=1. - beta1)
        if (mars_type == "mars-adamw") or (mars_type == "mars-shampoo" and not is_grad_2d):
            exp_avg_sq.mul_(beta2).addcmul_(c_t, c_t, value=1. - beta2)
            bias_correction1 = 1.0 - beta1 ** step
            bias_correction2 = 1.0 - beta2 ** step
            if amsgrad:
                torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                denom = max_exp_avg_sq.sqrt().mul(1/math.sqrt(bias_correction2)).add(eps).mul(bias_correction1)
            else:
                denom = exp_avg_sq.sqrt().mul(1/math.sqrt(bias_correction2)).add(eps).mul(bias_correction1)
            real_update_tmp = -lr * torch.mul(p.data, wd).add(exp_avg.div(denom))
        elif mars_type == "mars-lion":
            real_update_tmp = -lr * torch.mul(p.data, wd).add(exp_avg.sign())
        elif mars_type == "mars-shampoo" and is_grad_2d:
            factor = max(1, grad.size(0)/grad.size(1))**0.5
            real_update_tmp = NewtonSchulz(exp_avg.mul(1./(1.-beta1)), eps=eps).mul(factor).add(wd, p.data).mul(-lr)
        p.data.add_(real_update_tmp)
    else:
        beta1_1d, beta2_1d = betas_1d
        exp_avg.mul_(beta1_1d).add_(grad, alpha=1. - beta1_1d)
        exp_avg_sq.mul_(beta2_1d).addcmul_(grad, grad, value=1. - beta2_1d)
        bias_correction1 = 1.0 - beta1_1d ** step
        bias_correction2 = 1.0 - beta2_1d ** step
        if amsgrad:
            torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
            denom = max_exp_avg_sq.sqrt().mul(1/math.sqrt(bias_correction2)).add(eps).mul(bias_correction1)
        else:
            denom = exp_avg_sq.sqrt().mul(1/math.sqrt(bias_correction2)).add(eps).mul(bias_correction1)
        real_update_tmp = -lr * lr_1d_factor * torch.mul(p.data, weight_decay_1d).add(exp_avg.div(denom))
        p.data.add_(real_update_tmp)
    return exp_avg, exp_avg_sq

class MARS(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-3, betas=(0.95, 0.99), eps=1e-8, weight_decay=0., amsgrad=False, gamma=0.025,
                 is_approx=True, mars_type="mars-adamw", optimize_1d=False, lr_1d=3e-3, betas_1d=(0.9, 0.95), weight_decay_1d=0.1):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        assert mars_type in ["mars-adamw", "mars-lion", "mars-shampoo"], "MARS type not supported"
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay, amsgrad=amsgrad,
                        mars_type=mars_type, gamma=gamma,
                        optimize_1d=optimize_1d, weight_decay_1d=weight_decay_1d)
        super(MARS, self).__init__(params, defaults)
        self.eps = eps
        self.update_fn = update_fn
        self.lr = lr
        self.weight_decay=weight_decay
        self.amsgrad = amsgrad
        self.step_num = 0
        self.is_approx = is_approx
        self.gamma = gamma
        self.mars_type = mars_type
        self.optimize_1d = optimize_1d
        self.lr_1d_factor = lr_1d / lr
        self.weight_decay_1d = weight_decay_1d
        self.betas_1d = betas_1d

    @torch.no_grad()
    def update_last_grad(self):
        if not self.is_approx:
            for group in self.param_groups:
                for p in group['params']:
                    state = self.state[p]
                    if "last_grad" not in state:
                        state["last_grad"] = torch.zeros_like(p)
                    state["last_grad"].zero_().add_(state["previous_grad"], alpha=1.0)
    @torch.no_grad()
    def update_previous_grad(self):
        if not self.is_approx:
            for group in self.param_groups:
                for p in group['params']:
                    if p.grad is None:
                        print (p, "grad is none")
                        continue
                    state = self.state[p]
                    if "previous_grad" not in state:
                        state['previous_grad'] = torch.zeros_like(p)
                    state['previous_grad'].zero_().add_(p.grad, alpha=1.0)

    @torch.no_grad()
    def step(self, closure=None, grads=None, output_params=None, scale=None, grad_norms=None, grad_scaler=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        if any(p is not None for p in [grads, output_params, scale, grad_norms]):
            raise RuntimeError('FusedAdam has been updated.  Simply initialize it identically to torch.optim.Adam, and call step() with no arguments.')

        loss = None
        if exists(closure):
            with torch.enable_grad():
                loss = closure()
        real_update = 0
        real_update_wo_lr = 0
        gamma = self.gamma
        for group in self.param_groups:
            for p in filter(lambda p: exists(p.grad), group['params']):
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError('Adam does not support sparse gradients, please consider SparseAdam instead')
                amsgrad = group['amsgrad']

                state = self.state[p]
                # State initialization
                if len(state) <= 1:
                    state['step'] = 0
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p.data)
                    # Last Gradient
                    state['last_grad'] = torch.zeros_like(p)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p.data)
                    if amsgrad:
                        # Maintains max of all exp. moving avg. of sq. grad. values
                        state['max_exp_avg_sq'] = torch.zeros_like(p.data)
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                last_grad = state['last_grad']
                lr, wd, beta1, beta2 = group['lr'], group['weight_decay'], *group['betas']
                if amsgrad:
                    max_exp_avg_sq = state['max_exp_avg_sq']
                else:
                    max_exp_avg_sq = 0

                if 'step' in state:
                    state['step'] += 1
                else:
                    state['step'] = 1
                step = state['step']
                is_grad_2d = (len(grad.shape) == 2)
                exp_avg, exp_avg_sq = self.update_fn(
                    p,
                    grad,
                    exp_avg,
                    exp_avg_sq,
                    lr,
                    wd,
                    beta1,
                    beta2,
                    last_grad,
                    self.eps,
                    amsgrad,
                    max_exp_avg_sq,
                    step,
                    gamma,
                    mars_type=self.mars_type,
                    is_grad_2d=is_grad_2d,
                    optimize_1d=self.optimize_1d,
                    lr_1d_factor=self.lr_1d_factor,
                    betas_1d=self.betas_1d,
                    weight_decay_1d=self.weight_decay if self.optimize_1d else self.weight_decay_1d
                )
                if self.is_approx:
                    state['last_grad'] = grad
        self.step_num = step

        return loss

def NewtonSchulz(M, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750,  2.0315)
    X = M.bfloat16() / (M.norm() + eps)
    if M.size(0) > M.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = A @ X
        X = a * X + b * B + c * A @ B
    if M.size(0) > M.size(1):
        X = X.T
    return X.to(M.dtype)


# ---- end of the ported code ----


class MARSPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        self.ctx = ctx
        allp = [pi for g in groups.values() for pi in g]
        decay = [pi.param for pi in allp if pi.kind not in ("embedding", "norm_gain") and pi.param.ndim >= 2]
        no_decay = [pi.param for pi in allp if not (pi.kind not in ("embedding", "norm_gain") and pi.param.ndim >= 2)]
        self.peak = PEAK_LR * LR_MULT * _transfer(ctx)
        self.sched = ctx.lr_schedule(self.peak, warmup=WARMUP)
        pg = [g for g in ({"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0})
              if g["params"]]
        self.opt = MARS(pg, lr=self.peak, betas=BETAS, eps=1e-25, gamma=GAMMA,
                        is_approx=True, mars_type="mars-adamw", optimize_1d=True) if pg else None
        self.params_ = decay + no_decay
        self.count = 0

    def params(self):
        return self.params_

    @torch.no_grad()
    def step(self, step):
        lr = self.sched(self.count)
        if MAX_GRAD_NORM:
            clip_global_(self.params_, MAX_GRAD_NORM, self.ctx)
        if self.opt is not None:
            for g in self.opt.param_groups:
                g["lr"] = lr
            self.opt.step()
        self.count += 1
        return {"lr": lr}

    def state_dict(self):
        return {"count": self.count, "opt": self.opt.state_dict() if self.opt else None}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        if self.opt is not None and sd["opt"] is not None:
            self.opt.load_state_dict(sd["opt"])


def build_optimizer(groups, ctx):
    return MARSPlugin(groups, ctx)
