"""Schedule-Free AdamW baseline.

No learning-rate decay: a constant rate (after linear warmup) on an SGD-like z
sequence with Adam's second-moment normalisation, gradients taken at the
interpolation y = (1 - beta1) z + beta1 x, and x a running (warmup-lr^2
weighted) average of the z iterates; the trained weights are x.  During
training the model's parameters hold y; finalize() (called by the trainer
after the last step, before the weights are saved) loads x into them (the
official .eval()).

Paper: Defazio, Yang, Mehta, Mishchenko, Khaled, Cutkosky, "The Road Less
Scheduled", NeurIPS 2024, arXiv:2405.15682.
Code ported: facebookresearch/schedule_free@70785b5
schedulefree/adamw_schedulefree.py, class AdamWScheduleFree (__init__, eval,
train, step: foreach and per-tensor paths), verbatim (type annotations
dropped).  .train() once at construction.
Hyperparameters: the paper's GPT-2-small recipe (Appendix G.7 "NanoGPT"):
Schedule-Free beta 0.98, decay 0.05, warmup 2,000 steps, no gradient clipping
("Disabling gradient norm clipping is crucial for the Schedule-Free runs"),
beta2 0.95 (nanoGPT's, the codebase the run follows), eps 1e-8, r 0,
weight_lr_power 2; nanoGPT's grouping (>= 2-D tensors decayed, 1-D not).  The
rate is tuned (PEAK_LR x LR_MULT; paper 0.005); it transfers between levels by
the ratio of the default
recipe's Adam rate.  The method owns its schedule (constant after warmup).
"""
import math

import torch

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

PEAK_LR = 0.005
LR_MULT = 1.0          # tuned
BETAS = (0.98, 0.95)
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 2000
WARMUP_FRAC = None     # if set, warmup = WARMUP_FRAC x the run's steps (the paper's 2,000 steps were 0.33% of 600k)


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


# ---- facebookresearch/schedule_free@70785b5 schedulefree/adamw_schedulefree.py ----
class AdamWScheduleFree(torch.optim.Optimizer):
    r"""
    Schedule-Free AdamW
    As the name suggests, no scheduler is needed with this optimizer.
    To add warmup, rather than using a learning rate schedule you can just
    set the warmup_steps parameter.

    This optimizer requires that .train() and .eval() be called before the
    beginning of training and evaluation respectively. The optimizer should
    also be placed in eval mode when saving checkpoints.
    """
    def __init__(self,
                 params,
                 lr = 0.0025,
                 betas = (0.9, 0.999),
                 eps = 1e-8,
                 weight_decay = 0,
                 warmup_steps = 0,
                 r = 0.0,
                 weight_lr_power = 2.0,
                 inner_momentum = 0.0,
                 foreach = hasattr(torch, "_foreach_mul_")
                 ):

        defaults = dict(lr=lr,
                        betas=betas,
                        eps=eps,
                        r=r,
                        k=0,
                        warmup_steps=warmup_steps,
                        train_mode=False,
                        weight_sum=0.0,
                        lr_max=-1.0,
                        scheduled_lr=0.0,
                        weight_lr_power=weight_lr_power,
                        weight_decay=weight_decay,
                        inner_momentum=inner_momentum,
                        foreach=foreach)
        super().__init__(params, defaults)

    @torch.no_grad()
    def eval(self):
        for group in self.param_groups:
            train_mode = group['train_mode']
            beta1, _ = group['betas']
            if train_mode:
                for p in group['params']:
                    state = self.state[p]
                    if 'z' in state:
                        # Set p to x
                        p.lerp_(end=state['z'].to(p.device), weight=1-1/beta1)
                group['train_mode'] = False

    @torch.no_grad()
    def train(self):
        for group in self.param_groups:
            train_mode = group['train_mode']
            beta1, _ = group['betas']
            if not train_mode:
                for p in group['params']:
                    state = self.state[p]
                    if 'z' in state:
                        # Set p to y
                        p.lerp_(end=state['z'].to(p.device), weight=1-beta1)
                group['train_mode'] = True

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        if not self.param_groups[0]['train_mode']:
            raise Exception("Optimizer was not in train mode when step is called. "
                            "Please insert .train() and .eval() calls on the "
                            "optimizer. See documentation for details.")

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            eps = group['eps']
            beta1, beta2 = group['betas']
            decay = group['weight_decay']
            k = group['k']
            r = group['r']
            warmup_steps = group['warmup_steps']
            weight_lr_power = group['weight_lr_power']
            inner_momentum = group['inner_momentum']

            if k < warmup_steps:
              sched = (k+1) / warmup_steps
            else:
              sched = 1.0

            bias_correction2 = 1 - beta2 ** (k+1)
            if inner_momentum != 0:
                bias_correction1 = 1 - inner_momentum ** (k+1)
            lr = group['lr']*sched
            group['scheduled_lr'] = lr # For logging purposes

            lr_max = group['lr_max'] = max(lr, group['lr_max'])

            weight = ((k+1)**r) * (lr_max**weight_lr_power)
            weight_sum = group['weight_sum'] = group['weight_sum'] + weight

            try:
                ckp1 = weight/weight_sum
            except ZeroDivisionError:
                ckp1 = 0

            active_p = [p for p in group['params'] if p.grad is not None]

            for p in active_p:
                if 'z' not in self.state[p]:
                    self.state[p]['z'] = torch.clone(p, memory_format=torch.preserve_format)
                    self.state[p]['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if inner_momentum != 0:
                        self.state[p]['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)

            if group['foreach'] and len(active_p) > 0:
                y, grad, exp_avg_sq, z = zip(*[(p,
                                                p.grad,
                                                self.state[p]['exp_avg_sq'],
                                                self.state[p]['z'])
                                                for p in active_p])

                # Decay the first and second moment running average coefficient
                torch._foreach_mul_(exp_avg_sq, beta2)
                torch._foreach_addcmul_(exp_avg_sq, grad, grad, value=1-beta2)
                denom = torch._foreach_div(exp_avg_sq, bias_correction2)
                torch._foreach_sqrt_(denom)
                torch._foreach_add_(denom, eps)

                if inner_momentum != 0:
                    exp_avg = tuple(self.state[p]['exp_avg'] for p in active_p)
                    # exp_avg = inner_momentum*exp_avg + (1-inner_momentum)*grad
                    torch._foreach_mul_(exp_avg, inner_momentum)
                    torch._foreach_add_(exp_avg, grad, alpha=1-inner_momentum)
                    # grad_normalized = (exp_avg / bias_correction1) / denom
                    grad_normalized = torch._foreach_div(exp_avg, bias_correction1)
                    torch._foreach_div_(grad_normalized, denom)
                else:
                    # Normalize grad in-place for memory efficiency
                    torch._foreach_div_(grad, denom)
                    grad_normalized = grad

                # Weight decay calculated at y
                if decay != 0:
                    torch._foreach_add_(grad_normalized, y, alpha=decay)

                # These operations update y in-place,
                # without computing x explicitly.
                torch._foreach_lerp_(y, z, weight=ckp1)
                torch._foreach_add_(y, grad_normalized, alpha=lr*(beta1*(1-ckp1)-1))

                # z step
                torch._foreach_sub_(z, grad_normalized, alpha=lr)
            else:
                for p in active_p:
                    y = p # Notation to match theory
                    grad = p.grad

                    state = self.state[p]

                    z = state['z']
                    exp_avg_sq = state['exp_avg_sq']

                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1-beta2)
                    denom = exp_avg_sq.div(bias_correction2).sqrt_().add_(eps)

                    if inner_momentum != 0:
                        exp_avg = state['exp_avg']
                        exp_avg.mul_(inner_momentum).add_(grad, alpha=1-inner_momentum)
                        grad_normalized = exp_avg.div(bias_correction1).div_(denom)
                    else:
                        # Reuse grad buffer for memory efficiency
                        grad_normalized = grad.div_(denom)

                    # Weight decay calculated at y
                    if decay != 0:
                        grad_normalized.add_(y, alpha=decay)

                    # These operations update y in-place,
                    # without computing x explicitly.
                    y.lerp_(end=z, weight=ckp1)
                    y.add_(grad_normalized, alpha=lr*(beta1*(1-ckp1)-1))

                    # z step
                    z.sub_(grad_normalized, alpha=lr)

            group['k'] = k+1
        return loss

# ---- end of the ported code ----


class SFPlugin(PluginOptimizer):
    FINALIZE_PER_PARAMETER = True     # finalize() acts per tensor: owners broadcast x afterwards

    def __init__(self, groups, ctx):
        allp = [pi.param for g in groups.values() for pi in g]
        decay = [p for p in allp if p.ndim >= 2]
        nodecay = [p for p in allp if p.ndim < 2]
        self.params_ = allp
        lr = PEAK_LR * LR_MULT * _transfer(ctx)
        pg = [g for g in ({"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": nodecay, "weight_decay": 0.0})
              if g["params"]]
        wu = max(1, int(WARMUP_FRAC * ctx.num_steps)) if WARMUP_FRAC else WARMUP_STEPS
        self.opt = AdamWScheduleFree(pg, lr=lr, betas=BETAS, warmup_steps=wu) if pg else None
        if self.opt is not None:
            self.opt.train()
        self.count = 0

    def params(self):
        return self.params_

    @torch.no_grad()
    def step(self, step):
        if self.opt is not None:
            self.opt.step()
        self.count += 1
        return {"lr": self.opt.param_groups[0]["scheduled_lr"] if self.opt is not None else 0.0}

    def finalize(self):
        if self.opt is not None:
            self.opt.eval()

    def state_dict(self):
        return {"count": self.count, "opt": self.opt.state_dict() if self.opt else None}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        if self.opt is not None and sd["opt"] is not None:
            self.opt.load_state_dict(sd["opt"])


def build_optimizer(groups, ctx):
    return SFPlugin(groups, ctx)
