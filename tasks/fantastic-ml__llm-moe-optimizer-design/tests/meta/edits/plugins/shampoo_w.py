"""ShampooW baseline (Distributed Shampoo with decoupled weight decay).

Dang, Wen & Malladi, "The Best Optimizer Depends on Batch Size" (arXiv:2610.08975), Algorithm 5: the Shampoo
direction is Meta's distributed_shampoo library (facebookresearch/optimizers, pinned in the image at d24a149):
M = b1 M + (1 - b1) G;  C_L = b2 C_L + (1 - b2) G G^T / n,  C_R = b2 C_R + (1 - b2) G^T G / m;
S = C_L^{-1/4} M C_R^{-1/4} (eigen-based pseudo-inverse fourth roots), grafted to the norm of the library's
Adam direction; decoupled weight decay.  Fixed library settings (their App.): precondition_frequency 1,
epsilon_factor 0 (pseudo-inverse), start_preconditioning_step -1, epsilon_graft 1e-15,
max_preconditioner_dim 8192.  Hyperparameters, ShampooW at 128K tokens per step (Table "Final WD
hidden-matrix hyperparameters" and the auxiliary table): eta_M 0.005, beta1_M 0.9, beta2_M 0.9, lambda_M
0.05; auxiliary AdamW embed / head / 1-D rates 1.2 / 0.0125 / 0.04 with betas (0.52, 0.995), weight decay
0; cooldown 0.6 (stable, then linear decay to 0 over the last 60% of the run, no warmup).
Shell: as the MuonW / KL-SOAP-W ports (embed rate x the embedding's init std: this model's embedding rows are
RMS-normalised after the lookup, as the record's; router / attention gate at the head rate; norm gains at the 1-D rate); rates transfer
between model sizes by the ratio of the starter's Adam rate.  LR_MULT (matrices) and AUX_LR_MULT are tuned.
Mapping onto the MoE model: Shampoo on every matrix of the matrix group.  The library preconditions a
stacked routed-expert tensor [E, in, out] with one Kronecker factor per dimension; the expert dimension gets
exponent 0 (not preconditioned) and the in / out dimensions the 2-D exponent 1/4, so the in / out factors
are shared across the experts of a layer (the library has no per-slice factors); every stack dim is <= 8192, so
the stack is ONE block and the Adam-graft normalisation (||A||/||S||) is taken over the whole stack.  This is a
shared-preconditioner approximation; PER_EXPERT = True is the
independent-per-expert comparison: each routed expert is a separate parameter for the library (proxy copies), so
factors AND the graft normalisation are per expert.  The graft's second-moment coefficient is beta2_M (0.9), tied
to the matrix-statistics beta2 as in the paper's source; the auxiliary AdamW beta2 is separate.
"""
import math

import torch

from distributed_shampoo import (
    AdamPreconditionerConfig,
    DistributedShampoo,
    EigendecomposedShampooPreconditionerConfig,
    EighEigendecompositionConfig,
    PseudoInverseConfig,
)
from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

ETA_M = 0.005          # Dang et al., ShampooW at 128K
LR_MULT = 1.0          # tuned
WD_M = 0.05
BETA1_M = 0.9
BETA2_M = 0.9
GRAFT_EPS = 1e-15
MAX_PRECONDITIONER_DIM = 8192
PRECONDITION_FREQUENCY = 1
AUX_LR_MULT = 1.0      # tuned
EMBED_LR_REF = 1.2     # for an RMS-normalised std-1 embedding; x init std here
HEAD_LR = 0.0125
SCALAR_LR = 0.04
AUX_BETAS = (0.52, 0.995)
AUX_EPS = 1e-10
COOLDOWN = 0.6
PER_EXPERT = False     # True: each routed expert its own parameter (own factors and graft norm)


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


def stable_decay(peak, n):
    def lr(step):
        progress = step / n
        return peak * (1.0 if progress < 1 - COOLDOWN else (1 - progress) / COOLDOWN)
    return lr


class ShampooWPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        mats = [pi.param for pi in groups["muonh"]]
        self.stacks = []   # (stack param, [per-expert proxy params]) when PER_EXPERT
        if PER_EXPERT:
            flat = []
            for p in mats:
                if p.ndim == 3:
                    proxies = [torch.nn.Parameter(p.data[e].clone()) for e in range(p.shape[0])]
                    self.stacks.append((p, proxies))
                    flat.extend(proxies)
                else:
                    flat.append(p)
            shampoo_params = flat
        else:
            shampoo_params = mats
        aux = list(groups["adamh"]) + list(groups["adam"])
        tr = _transfer(ctx)
        n = ctx.num_steps
        self.lr = stable_decay(ETA_M * LR_MULT * tr, n)
        self.shampoo = None
        if mats:
            self.shampoo = DistributedShampoo(
                shampoo_params, lr=self.lr(0), betas=(BETA1_M, BETA2_M), epsilon=0.0, weight_decay=WD_M,
                max_preconditioner_dim=MAX_PRECONDITIONER_DIM, precondition_frequency=PRECONDITION_FREQUENCY,
                start_preconditioning_step=-1, use_bias_correction=True,
                grafting_config=AdamPreconditionerConfig(beta2=BETA2_M, epsilon=GRAFT_EPS),
                preconditioner_config=EigendecomposedShampooPreconditionerConfig(
                    amortized_computation_config=EighEigendecompositionConfig(
                        rank_deficient_stability_config=PseudoInverseConfig()),
                    use_dimension_normalization=True,
                    inverse_exponent_override={3: {0: 0.0, 1: 0.25, 2: 0.25}},
                ),
            )
        init_std = 0.5 / math.sqrt(ctx.hidden_dim)            # the model's embedding init std
        rate = {"embedding": EMBED_LR_REF * init_std, "lm_head": HEAD_LR, "router": HEAD_LR,
                "attn_gate": HEAD_LR, "norm_gain": SCALAR_LR}
        by_rate = {}
        for pi in aux:
            r = rate.get(pi.kind, SCALAR_LR if pi.param.ndim < 2 else HEAD_LR)
            by_rate.setdefault(r, []).append(pi.param)
        pg = [{"params": ps, "lr": r * AUX_LR_MULT * tr} for r, ps in sorted(by_rate.items())]
        cuda = any(p.is_cuda for g in pg for p in g["params"])
        self.adamw = torch.optim.AdamW(pg, betas=AUX_BETAS, eps=AUX_EPS, weight_decay=0.0, fused=cuda) if pg else None
        self.aux_sched = [stable_decay(g["lr"], n) for g in pg]
        self.params_ = mats + [pi.param for pi in aux]
        self.count = 0

    def params(self):
        return self.params_

    @torch.no_grad()
    def step(self, step):
        lr = self.lr(self.count)
        if self.shampoo is not None:
            for grp in self.shampoo.param_groups:
                grp["lr"] = lr
            for p, proxies in self.stacks:
                for e, q in enumerate(proxies):
                    q.grad = None if p.grad is None else p.grad[e]
            self.shampoo.step()
            for p, proxies in self.stacks:
                for e, q in enumerate(proxies):
                    p.data[e].copy_(q.data)
        if self.adamw is not None:
            for grp, sch in zip(self.adamw.param_groups, self.aux_sched):
                grp["lr"] = sch(self.count)
            self.adamw.step()
        self.count += 1
        return {"lr": lr}

    def state_dict(self):
        # the library checkpoints through distributed_state_dict(key_to_param); runs here never resume, so only
        # the step count and the auxiliary AdamW state are kept
        return {"count": self.count, "adamw": self.adamw.state_dict() if self.adamw else None}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        if self.adamw is not None and sd["adamw"] is not None:
            self.adamw.load_state_dict(sd["adamw"])


def build_optimizer(groups, ctx):
    return ShampooWPlugin(groups, ctx)
