"""KL-SOAP-H, Track-3 record #19 recipe, batched per routed expert.

Source: KellerJordan/modded-nanogpt@4ea6b93, records/track_3_optimization/
results/20260508_klsoap_h_clean_tuple_sweep/b1095_sh090/
klsoap-h-b1095_sh090-K3125-seed-1.full.txt, lines 269-301 and 392-424.
Hidden: eta 0.018, betas 0.95/0.9, shampoo beta 0.9, epsilon 1e-8,
init factor 0.1, full-run linear decay to zero. Basis refresh uses the
frequency-10 cost deviation (the record uses frequency 1).
Auxiliary: Adam (including output head), betas 0.8/0.95, epsilon 1e-10,
no weight decay, peaks embed 0.3 / head 1/320 / scalar 0.01; cooldown 0.4.

Model mapping: equally-shaped routed experts are updated in a leading batch
axis; the hidden Hyperball update is the framework's per-matrix map. Peaks
transfer by the task's existing default-Adam-rate ratio. The embedding rate
is multiplied by this model's embedding init std (0.5/sqrt(d)); the record's
embedding has unit-RMS rows and both models normalize after lookup. Router
and attention gates use the head rate. Remaining vectors use the scalar rate.
LR_MULT is selected for the MoE model; auxiliary peaks are fixed.
"""
import math

import torch

from moe_lm.optim import PluginOptimizer, hyperball_

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

ETA_M = 0.018          # Track-3 release record #19
LR_MULT = 1.0          # tuned
BETA1 = 0.95
BETA2 = 0.9
SHAMPOO_BETA = 0.9
EPS = 1e-8
INIT_FACTOR = 0.1
# per-expert QR refresh every 10 updates
PRECONDITION_FREQUENCY = 10
HIDDEN_COOLDOWN = 1.0
AUX_COOLDOWN = 0.4
AUX_BETAS = (0.8, 0.95)
AUX_EPS = 1e-10
EMBED_LR = 0.3
HEAD_LR = 1 / 320
SCALAR_LR = 0.01
BATCH_SEQS = None      # None: the run's default batch


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


def stable_decay(peak, n, cooldown):
    def lr(step):
        progress = step / n
        return peak * (1.0 if progress < 1 - cooldown else (1 - progress) / cooldown)
    return lr


if BATCH_SEQS:
    def batch_sizes(ctx):
        total = ctx.batch_size * ctx.num_steps
        assert total % BATCH_SEQS == 0
        return [BATCH_SEQS] * (total // BATCH_SEQS)


# ---- KL-SOAP: record #19 code, batched over a leading dim of equally-shaped matrices ----
def _symmetrize(matrix):
    return 0.5 * (matrix + matrix.mT)


def _initial_orthogonal_matrix(matrix):
    matrix = _symmetrize(matrix.float())
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=torch.float32)
    # eigh is per matrix: a stack is decomposed in chunks of 512 (equal to the batched call),
    # which bounds the workspace of the fp64 fallback on the largest model
    chunks = matrix.split(512) if matrix.dim() == 3 else [matrix]
    try:
        q = torch.cat([torch.linalg.eigh(c + 1e-30 * eye)[1] for c in chunks])
    except RuntimeError:
        q = torch.cat([torch.linalg.eigh((c + 1e-30 * eye).double())[1].float() for c in chunks])
    return torch.flip(q, dims=[-1]).contiguous()


def project_to_klsoap_basis(grad, state):
    q_left, q_right = state["Q"]
    return q_left.mT @ grad.float() @ q_right


def project_from_klsoap_basis(grad, state):
    q_left, q_right = state["Q"]
    return q_left @ grad.float() @ q_right.mT


def init_2d_klsoap_state_(state, grad, shampoo_beta, init_factor):
    grad = grad.detach().float()
    nb, rows, cols = grad.shape
    state["step"] = 0
    state["GG"] = [
        (grad @ grad.mT / cols).contiguous(),
        (grad.mT @ grad / rows).contiguous(),
    ]
    state["Q"] = [
        _initial_orthogonal_matrix(state["GG"][0]),
        _initial_orthogonal_matrix(state["GG"][1]),
    ]
    inv = init_factor ** -0.5
    state["eigen_sqrt_inv"] = [
        torch.full((nb, rows), inv, device=grad.device, dtype=torch.float32),
        torch.full((nb, cols), inv, device=grad.device, dtype=torch.float32),
    ]
    state["exp_avg"] = torch.zeros_like(grad, dtype=torch.float32)
    state["exp_avg_sq"] = torch.zeros_like(grad, dtype=torch.float32)
    state["shampoo_beta"] = shampoo_beta


def _update_eigen_sqrt_inv_(state, diag, idx, beta):
    old_eigen = state["eigen_sqrt_inv"][idx].float().square().reciprocal()
    old_eigen = old_eigen.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    eigen = beta * old_eigen + (1.0 - beta) * diag.detach().float()
    inv_sqrt = eigen.clamp_min(1e-30).rsqrt().clamp(max=4000.0)
    state["eigen_sqrt_inv"][idx] = inv_sqrt.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).contiguous()


def update_2d_klsoap_preconditioner_(grad, state):
    grad = grad.detach().float()
    q_left, q_right = state["Q"]
    inv_left, inv_right = state["eigen_sqrt_inv"]
    beta = state["shampoo_beta"]
    rows, cols = grad.shape[-2], grad.shape[-1]
    right_whitened = (q_right.mT @ grad.mT) * inv_right.unsqueeze(-1)
    left_target = right_whitened.mT @ right_whitened / cols
    left_whitened = (q_left.mT @ grad) * inv_left.unsqueeze(-1)
    right_target = left_whitened.mT @ left_whitened / rows
    state["GG"][0].mul_(beta).add_(left_target, alpha=1.0 - beta)
    state["GG"][1].mul_(beta).add_(right_target, alpha=1.0 - beta)
    state["GG"][0] = _symmetrize(state["GG"][0]).contiguous()
    state["GG"][1] = _symmetrize(state["GG"][1]).contiguous()
    projected = q_left.mT @ grad @ q_right
    left_diag = (projected * inv_right.unsqueeze(-2)).square().mean(dim=-1)
    right_diag = (projected * inv_left.unsqueeze(-1)).square().mean(dim=-2)
    _update_eigen_sqrt_inv_(state, left_diag, 0, beta)
    _update_eigen_sqrt_inv_(state, right_diag, 1, beta)


def refresh_klsoap_basis_(state):
    exp_avg_original = project_from_klsoap_basis(state["exp_avg"], state)
    refreshed = []
    for gg, q in zip(state["GG"], state["Q"]):
        new_q, _ = torch.linalg.qr(gg.float() @ q.float())
        refreshed.append(new_q.contiguous())
    state["Q"] = refreshed
    state["exp_avg"] = project_to_klsoap_basis(exp_avg_original, state).contiguous()


def klsoap_direction(state, grad, beta1, beta2, eps):
    grad_projected = project_to_klsoap_basis(grad.detach().float(), state)
    state["exp_avg"].mul_(beta1).add_(grad_projected, alpha=1.0 - beta1)
    state["exp_avg_sq"].mul_(beta2).addcmul_(grad_projected, grad_projected, value=1.0 - beta2)
    preconditioned = state["exp_avg"] / (state["exp_avg_sq"].sqrt() + eps)
    return project_from_klsoap_basis(preconditioned, state)
# ---- end of the ported code ----


class KLSOAPHPlugin(PluginOptimizer):
    """KL-SOAP-H on hidden matrices, release auxiliary Adam on the rest."""

    def __init__(self, groups, ctx):
        self.mats = list(groups["muonh"])
        aux = list(groups["adamh"]) + list(groups["adam"])
        tr = _transfer(ctx)
        self.lr = stable_decay(ETA_M * LR_MULT * tr, ctx.num_steps, HIDDEN_COOLDOWN)
        init_std = 0.5 / math.sqrt(ctx.hidden_dim)
        rate = {"embedding": EMBED_LR * init_std, "lm_head": HEAD_LR,
                "router": HEAD_LR, "attn_gate": HEAD_LR, "norm_gain": SCALAR_LR}
        by_rate = {}
        for pi in aux:
            peak = rate.get(pi.kind, SCALAR_LR if pi.param.ndim < 2 else HEAD_LR) * tr
            by_rate.setdefault(peak, []).append(pi.param)
        pg = [{"params": ps, "lr": peak} for peak, ps in sorted(by_rate.items())]
        cuda = any(p.is_cuda for g in pg for p in g["params"])
        self.adam = torch.optim.AdamW(pg, betas=AUX_BETAS, eps=AUX_EPS,
                                     weight_decay=0.0, fused=cuda) if pg else None
        self.aux_sched = [stable_decay(g["lr"], ctx.num_steps, AUX_COOLDOWN) for g in pg]
        self.aux_params = [pi.param for pi in aux]
        self.state = {}
        self.count = 0

    def params(self):
        return [pi.param for pi in self.mats] + self.aux_params

    @torch.no_grad()
    def step(self, step):
        lr = self.lr(self.count)
        for pi in self.mats:
            p = pi.param
            if p.grad is None:
                continue
            g = p.grad if p.ndim == 3 else p.grad.unsqueeze(0)
            state = self.state.setdefault(pi.name, {})
            if len(state) == 0:
                init_2d_klsoap_state_(state, g, SHAMPOO_BETA, init_factor=INIT_FACTOR)
                continue
            state["step"] += 1
            update = klsoap_direction(state, g, BETA1, BETA2, EPS)
            update_2d_klsoap_preconditioner_(g, state)
            if state["step"] % PRECONDITION_FREQUENCY == 0:
                refresh_klsoap_basis_(state)
            u = update if p.ndim == 3 else update[0]
            hyperball_(p, u.to(p.dtype), lr, per_leading=p.ndim > 2, clamp_new=True)
        if self.adam is not None:
            for group, schedule in zip(self.adam.param_groups, self.aux_sched):
                group["lr"] = schedule(self.count)
            self.adam.step()
        self.count += 1
        return {"lr": lr}

    def state_dict(self):
        return {"count": self.count, "state": self.state, "adam": self.adam.state_dict() if self.adam else None}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        self.state = sd["state"]
        if self.adam is not None and sd["adam"] is not None:
            self.adam.load_state_dict(sd["adam"])


def build_optimizer(groups, ctx):
    return KLSOAPHPlugin(groups, ctx)
