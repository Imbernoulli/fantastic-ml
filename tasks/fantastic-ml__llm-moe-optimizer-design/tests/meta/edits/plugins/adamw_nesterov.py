"""AdamW with Nesterov momentum (NAdamW) baseline.

AdamW whose first-moment update gets Nesterov's lookahead (constant beta1, no
momentum schedule) and decoupled weight decay.
Code: mlcommons/algorithmic-efficiency@58491177
algorithms/archived_paper_baselines/nadamw/pytorch/submission.py, class NAdamW
and function nadamw, the NAdamW baseline of the AlgoPerf benchmark (NAdam as in
Table 1 of Choi et al., arXiv:1910.05446, with AdamW's decoupled weight decay),
ported verbatim (type annotations and the class docstring dropped).
Hyperparameters: Wen et al., arXiv:2509.02046, Table 59 (tuned NAdamW, 130M,
1x Chinchilla): beta1 0.95, beta2 0.98, eps 1e-25, weight decay 0.1, gradient
clip 1.  The peak rate is tuned (LR_MULT; per model size).  Same grouping as
the AdamW arm (>= 2-D tensors decayed, 1-D gains not), global clipping over
every parameter (across ranks when sharded).
Schedule: the framework default ctx.lr_schedule(peak); peaks transfer
between levels by the ratio of the default recipe's Adam rate.
torch.optim.NAdam is a different algorithm (Dozat's warming momentum schedule).
"""

import math

import torch
import torch.distributed as dist

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

PEAK_LR = 2.262484662398392e-3   # = the default recipe's Adam rate at the smallest level
LR_MULT = 1.0                    # tuned
BETAS = (0.95, 0.98)
EPS = 1e-25
WEIGHT_DECAY = 0.1
MAX_GRAD_NORM = 1.0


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


# ---- algorithmic-efficiency@58491177 archived_paper_baselines/nadamw/pytorch/submission.py ----
class NAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        if not 0.0 <= lr:
            raise ValueError(f'Invalid learning rate: {lr}')
        if not 0.0 <= eps:
            raise ValueError(f'Invalid epsilon value: {eps}')
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f'Invalid beta parameter at index 0: {betas[0]}')
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f'Invalid beta parameter at index 1: {betas[1]}')
        if not 0.0 <= weight_decay:
            raise ValueError(f'Invalid weight_decay value: {weight_decay}')
        defaults = {'lr': lr, 'betas': betas, 'eps': eps, 'weight_decay': weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        self._cuda_graph_capture_health_check()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params_with_grad = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            state_steps = []
            beta1, beta2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                params_with_grad.append(p)
                if p.grad.is_sparse:
                    raise RuntimeError('NAdamW does not support sparse gradients')
                grads.append(p.grad)
                state = self.state[p]
                # State initialization
                if len(state) == 0:
                    state['step'] = torch.tensor(0.0)
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                exp_avgs.append(state['exp_avg'])
                exp_avg_sqs.append(state['exp_avg_sq'])
                state_steps.append(state['step'])
            nadamw(params_with_grad, grads, exp_avgs, exp_avg_sqs, state_steps,
                   beta1=beta1, beta2=beta2, lr=group['lr'],
                   weight_decay=group['weight_decay'], eps=group['eps'])
        return loss


def nadamw(params, grads, exp_avgs, exp_avg_sqs, state_steps, beta1, beta2, lr,
           weight_decay, eps):
    if not all(isinstance(t, torch.Tensor) for t in state_steps):
        raise RuntimeError('API has changed, `state_steps` argument must contain a list of'
                           + ' singleton tensors')
    for i, param in enumerate(params):
        grad = grads[i]
        exp_avg = exp_avgs[i]
        exp_avg_sq = exp_avg_sqs[i]
        step_t = state_steps[i]
        # Update step.
        step_t += 1
        # Perform stepweight decay.
        param.mul_(1 - lr * weight_decay)
        # Decay the first and second moment running average coefficient.
        exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        # Only difference between NAdamW and AdamW in this implementation.
        # The official PyTorch implementation of NAdam uses a different algorithm.
        # We undo these ops later on, which could cause numerical issues but saves
        # us from having to make an extra copy of the gradients.
        exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        step = step_t.item()
        bias_correction1 = 1 - beta1**step
        bias_correction2 = 1 - beta2**step
        step_size = lr / bias_correction1
        bias_correction2_sqrt = math.sqrt(bias_correction2)
        denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)
        param.addcdiv_(exp_avg, denom, value=-step_size)
        exp_avg.sub_(grad, alpha=1 - beta1).div_(beta1)
# ---- end of the ported code ----


class NAdamWPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        self.ctx = ctx
        self.all = [pi for g in groups.values() for pi in g]
        decay = [pi.param for pi in self.all if pi.param.ndim >= 2]
        nodecay = [pi.param for pi in self.all if pi.param.ndim < 2]
        self.peak = PEAK_LR * LR_MULT * _transfer(ctx)
        self.sched = ctx.lr_schedule(self.peak)
        pg = []
        if decay:
            pg.append({"params": decay, "weight_decay": WEIGHT_DECAY})
        if nodecay:
            pg.append({"params": nodecay, "weight_decay": 0.0})
        self.opt = NAdamW(pg, lr=self.peak, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY) if pg else None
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
    return NAdamWPlugin(groups, ctx)
