"""SOAP baseline (ShampoO with Adam in the Preconditioner's eigenbasis).

Adam run in the eigenbasis of Shampoo's two Kronecker factors: each block of a
weight matrix keeps L = EMA(G G^T) and R = EMA(G^T G), their eigenbases Q_L,
Q_R (one power-iteration + QR refresh every `precondition_frequency` steps),
and Adam's moments of the rotated gradient Q_L^T G Q_R; the Adam direction is
rotated back, Q_L (m / (sqrt(v) + eps)) Q_R^T, and applied with decoupled
weight decay.  Every parameter tensor is optimised by SOAP (no auxiliary
optimizer), 1-D gains full-matrix preconditioned, as in the tuned reference.

Paper: Vyas, Morwani, Zhao, Kwun, Shapira, Brandfonbrener, Janson, Kakade,
"SOAP: Improving and Stabilizing Shampoo using Adam", ICLR 2025,
arXiv:2409.11321.
Code ported: the official implementation, nikhilvyas/SOAP@a1e5535 soap.py,
class SOAP: step, init_preconditioner, project, update_preconditioner,
project_back, get_orthogonal_matrix, get_orthogonal_matrix_QR.  Same
operations in the same order; the only change of form is that the official
per-tensor code is applied to a STACK of equally-shaped blocks at once (a
leading batch dimension; tensordot over the leading data dim -> batched
matmul, index_select / o[:, sort_idx] -> gather, eigh / qr batched), which
makes block-wise preconditioning affordable on GPU.


Hyperparameters: Wen, Hall, Ma, Liang, "Fantastic Pretraining Optimizers and
Where to Find Them", arXiv:2509.02046, tuned SOAP (their released
sweep results, soape/130m/1/result.json best_config): beta1 0.95, beta2 0.98, shampoo_beta 0.95, epsilon 1e-15,
weight_decay 0.1, precondition_frequency 1, partition_grads_into_blocks with
block_size 256, max_grad_norm 1 (global), Levanter's max_precond_dim 10000.
Blocking (Levanter / Anil et al. 2021): a dim d is cut into 256-blocks iff
256 < d <= max_precond_dim (a remainder block when 256 does not divide d,
as Levanter's partitioning does); dims > max_precond_dim (the vocabulary side
of the embedding and the head) are not preconditioned.
Weight decay: Levanter's default mask, which the tuning runs used: every
>= 2-D weight except the token embedding; no decay on 1-D gains.
Mapping: each routed expert of the stacked [E, in, out] tensors is its own
matrix (its own blocks, preconditioners and moments).
Peak rate: tuned (PEAK_LR x LR_MULT at the smallest level; the reference's
0.016 was tuned at 4x this model's tokens per batch), on the framework
default schedule ctx.lr_schedule; peaks transfer between levels by the ratio
of the default recipe's Adam rate.
Refresh frequency 10.  Deviation (cost): precondition_frequency 10 (the SOAP paper's default and
the official class default) instead of the tuned 1.  On this model the
eigenbasis refresh (batched QR of every 256-block, 18k blocks at the smallest
level, routed experts included) is expensive at frequency 1, so the
baseline refreshes every 10 steps.
Vyas et al. report little loss between frequency 1 and 10 at this
scale.
Implementation details in which Levanter's SOAP differs from the official
code ported here are NOT carried (as before): Levanter refreshes Q from the
previous step's L / R, counts the skipped first step in the bias correction,
adds eps * I before the initial eigh, and decays the pre-update weights.
"""

import torch
import torch.distributed as dist

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

PEAK_LR = 0.016
LR_MULT = 1.0               # tuned
BETAS = (0.95, 0.98)
SHAMPOO_BETA = 0.95
EPS = 1e-15
WEIGHT_DECAY = 0.1
PRECONDITION_FREQUENCY = 10     # the baseline's setting
BLOCK_SIZE = 256
MAX_PRECOND_DIM = 10000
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


def _splits(d):
    if 0 < BLOCK_SIZE < d <= MAX_PRECOND_DIM:
        return [BLOCK_SIZE] * (d // BLOCK_SIZE) + ([d % BLOCK_SIZE] if d % BLOCK_SIZE else [])
    return [d]


def _pieces(shape):
    """Blocks of a parameter: list of (block shape, index tuple of slices).
    Leading expert axis of a 3-D tensor is a batch of matrices."""
    if len(shape) == 1:
        out, o = [], 0
        for s in _splits(shape[0]):
            out.append(((s,), (slice(o, o + s),)))
            o += s
        return out
    R, C = shape[-2], shape[-1]
    out, r0 = [], 0
    for r in _splits(R):
        c0 = 0
        for c in _splits(C):
            out.append(((r, c), (slice(r0, r0 + r), slice(c0, c0 + c))))
            c0 += c
        r0 += r
    return out


def _get(t, sl, ndim):
    """[N, *bshape] view-copy of one piece of a tensor (N = experts or 1)."""
    if ndim == 3:
        return t[:, sl[0], sl[1]]
    return t[sl].unsqueeze(0)


class SOAPPlugin(PluginOptimizer):
    """nikhilvyas/SOAP@a1e5535 on stacks of equally-shaped blocks."""

    def __init__(self, groups, ctx):
        self.ctx = ctx
        self.all = [pi for g in groups.values() for pi in g]
        self.peak = PEAK_LR * LR_MULT * _transfer(ctx)
        self.sched = ctx.lr_schedule(self.peak)
        # stacks: (block shape, decayed) -> members [(pi, slices, n)]
        st = {}
        for pi in self.all:
            p = pi.param
            decay = p.ndim >= 2 and pi.kind != "embedding"
            n = p.shape[0] if p.ndim == 3 else 1
            for bshape, sl in _pieces(tuple(p.shape)):
                st.setdefault((bshape, decay), []).append((pi, sl, n))
        self.stacks = [{"key": k, "members": m, "state": {}} for k, m in sorted(st.items(), key=lambda kv: str(kv[0]))]
        self.count = 0

    def params(self):
        return [pi.param for pi in self.all]

    @torch.no_grad()
    def step(self, step):
        lr = self.sched(self.count)
        if MAX_GRAD_NORM:
            clip_global_(self.params(), MAX_GRAD_NORM, self.ctx)
        for stack in self.stacks:
            members = [m for m in stack["members"] if m[0].param.grad is not None]
            if not members:
                continue
            grad = torch.cat([_get(pi.param.grad, sl, pi.param.ndim).float() for pi, sl, _ in members])
            state = stack["state"]
            if "step" not in state:
                state["step"] = 0
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(grad)
                state["exp_avg_sq"] = torch.zeros_like(grad)
            if "Q" not in state:
                self.init_preconditioner(grad, state)
                self.update_preconditioner(grad, state)
                continue  # first step is skipped so that we never use the current gradients in the projection.

            grad_projected = self.project(grad, state)
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            beta1, beta2 = BETAS
            state["step"] += 1
            exp_avg.mul_(beta1).add_(grad_projected, alpha=(1.0 - beta1))
            exp_avg_sq.mul_(beta2).add_(grad_projected.square(), alpha=(1.0 - beta2))
            denom = exp_avg_sq.sqrt().add_(EPS)
            step_size = lr
            bias_correction1 = 1.0 - beta1 ** (state["step"])
            bias_correction2 = 1.0 - beta2 ** (state["step"])
            step_size = step_size * (bias_correction2 ** .5) / bias_correction1
            norm_grad = self.project_back(exp_avg / denom, state)

            decay = stack["key"][1]
            i = 0
            for pi, sl, n in members:
                p = pi.param
                u = norm_grad[i:i + n]
                i += n
                if p.ndim == 3:
                    tgt = p[:, sl[0], sl[1]]
                    tgt.add_(u.to(p.dtype), alpha=-step_size)
                    if decay and WEIGHT_DECAY > 0.0:
                        tgt.add_(tgt, alpha=(-lr * WEIGHT_DECAY))   # "fixed version": after the step
                else:
                    tgt = p[sl]
                    tgt.add_(u[0].to(p.dtype), alpha=-step_size)
                    if decay and WEIGHT_DECAY > 0.0:
                        tgt.add_(tgt, alpha=(-lr * WEIGHT_DECAY))
            self.update_preconditioner(grad, state)
        self.count += 1
        return {"lr": lr}

    # ---- official methods, batched over the stack (leading dim) ----
    def init_preconditioner(self, grad, state):
        state['GG'] = []
        nb = grad.shape[0]
        if grad.dim() == 2:   # stack of 1-D blocks; precondition_1d=True
            if grad.shape[1] > MAX_PRECOND_DIM:
                state['GG'].append(None)
            else:
                state['GG'].append(torch.zeros(nb, grad.shape[1], grad.shape[1], device=grad.device))
        else:
            for sh in grad.shape[1:]:
                if sh > MAX_PRECOND_DIM:
                    state['GG'].append(None)
                else:
                    state['GG'].append(torch.zeros(nb, sh, sh, device=grad.device))
        state['Q'] = None
        state['precondition_frequency'] = PRECONDITION_FREQUENCY
        state['shampoo_beta'] = SHAMPOO_BETA

    def project(self, grad, state):
        for mat in state['Q']:
            grad = grad.movedim(1, -1)
            if mat is not None:
                shp = grad.shape
                grad = (grad.reshape(shp[0], -1, shp[-1]) @ mat).reshape(shp)
        return grad

    def update_preconditioner(self, grad, state):
        if state["Q"] is not None:
            state["exp_avg"] = self.project_back(state["exp_avg"], state)
        for idx, gg in enumerate(state['GG']):
            if gg is not None:
                x = grad.movedim(1 + idx, 1)
                x = x.reshape(x.shape[0], x.shape[1], -1)
                outer_product = x @ x.mT
                gg.lerp_(outer_product, 1 - state['shampoo_beta'])
        if state['Q'] is None:
            state['Q'] = self.get_orthogonal_matrix(state['GG'])
        if state['step'] > 0 and state['step'] % state['precondition_frequency'] == 0:
            state['Q'] = self.get_orthogonal_matrix_QR(state)
        if state["step"] > 0:
            state["exp_avg"] = self.project(state["exp_avg"], state)

    def project_back(self, grad, state):
        for mat in state['Q']:
            grad = grad.movedim(1, -1)
            if mat is not None:
                shp = grad.shape
                grad = (grad.reshape(shp[0], -1, shp[-1]) @ mat.mT).reshape(shp)
        return grad

    def get_orthogonal_matrix(self, mat):
        final = []
        for m in mat:
            if m is None:
                final.append(None)
                continue
            original_type = m.dtype
            m = m.float()
            eye = torch.eye(m.shape[-1], device=m.device)
            # eigh is per matrix, so a chunked call over the stack equals the batched one;
            # chunks bound the workspace (the fp64 fallback of the whole stack ran out of
            # memory on the largest model)
            try:
                Q = torch.cat([torch.linalg.eigh(c + 1e-30 * eye)[1] for c in m.split(512)])
            except Exception:
                Q = torch.cat([torch.linalg.eigh(c.to(torch.float64) + 1e-30 * eye)[1].to(m.dtype)
                               for c in m.split(512)])
            Q = torch.flip(Q, [-1])
            final.append(Q.to(original_type))
        return final

    def get_orthogonal_matrix_QR(self, state):
        exp_avg_sq = state['exp_avg_sq']
        final = []
        for ind, (m, o) in enumerate(zip(state['GG'], state['Q'])):
            if m is None:
                final.append(None)
                continue
            original_type = m.dtype
            m = m.float()
            o = o.float()
            est_eig = torch.diagonal(o.mT @ m @ o, dim1=-2, dim2=-1)
            sort_idx = torch.argsort(est_eig, dim=-1, descending=True)
            view = [sort_idx.shape[0]] + [1] * (exp_avg_sq.dim() - 1)
            view[ind + 1] = sort_idx.shape[1]
            exp_avg_sq = torch.gather(exp_avg_sq, ind + 1, sort_idx.reshape(view).expand_as(exp_avg_sq))
            o = torch.gather(o, 2, sort_idx.unsqueeze(1).expand_as(o))
            power_iter = m @ o
            Q, _ = torch.linalg.qr(power_iter)
            final.append(Q.to(original_type))
        state['exp_avg_sq'] = exp_avg_sq
        return final

    def state_dict(self):
        return {"count": self.count, "stacks": [s["state"] for s in self.stacks]}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        for s, v in zip(self.stacks, sd["stacks"]):
            s["state"] = v


def build_optimizer(groups, ctx):
    return SOAPPlugin(groups, ctx)
