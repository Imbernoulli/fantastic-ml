"""KL-SOAP-W baseline (KL-SOAP direction with decoupled weight decay).

The KL-SOAP direction of klsoap_h (Track-3 record #19 code, batched over the
routed experts; see klsoap_h.py for the provenance) in Dang, Wen & Malladi's
("The Best Optimizer Depends on Batch Size", arXiv:2610.08975) Algorithm 1
weight-decay wrapper W <- (1 - lr wd) W - lr U (Algorithm 4: no bias
correction), inside their MuonW shell.
Hyperparameters: Tables 11-12, KL-SOAP-W at 128K tokens per step: eta_M
0.0045, beta1 0.965, beta2 0.974, shampoo_beta 0.948, lambda_M 0.1; auxiliary
AdamW embed / head / 1-D rates 0.15 / 0.00156 / 0.005 with betas
(0.434, 0.995), weight decay 0; cooldown 0.4 (stable, then linear decay to 0
over the last 40% of the run, no warmup).
Shell: the muonw port's auxiliary mapping (embed rate x the embedding's init
std; the embedding rows are RMS-normalised after the lookup, router / attention gate at
the head rate, norm gains at the 1-D rate).  KL-SOAP on every matrix of the
matrix group (per routed expert).  Rates transfer between levels by the ratio
of the starter's Adam rate; LR_MULT (matrices) and AUX_LR_MULT are tuned.
BATCH_SEQS (None = the run's default batch) can pin the sequences per step.
Refresh frequency 10.  Deviation (cost): precondition_frequency 10 instead of
the record's 1.  The basis refresh is a batched QR of every factor (per routed
expert: 18 tensors x 256 experts at the smallest size); at frequency 1 it is
far more expensive per step than the other arms.
"""
import math

import torch

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

ETA_M = 0.0045         # Dang et al. Table 11, KL-SOAP-W at 128K
LR_MULT = 1.0          # tuned
WD_M = 0.1
BETA1 = 0.965
BETA2 = 0.974
SHAMPOO_BETA = 0.948
EPS = 1e-8
INIT_FACTOR = 0.1
PRECONDITION_FREQUENCY = 10     # the baseline's setting
AUX_LR_MULT = 1.0      # tuned
EMBED_LR_REF = 0.15    # for an RMS-normalised std-1 embedding; x init std here
HEAD_LR = 0.00156
SCALAR_LR = 0.005
AUX_BETAS = (0.434, 0.995)
AUX_EPS = 1e-10
COOLDOWN = 0.4
BATCH_SEQS = None


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


def stable_decay(peak, n):
    def lr(step):
        progress = step / n
        return peak * (1.0 if progress < 1 - COOLDOWN else (1 - progress) / COOLDOWN)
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


class KLSOAPWPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        self.mats = list(groups["muonh"])
        aux = list(groups["adamh"]) + list(groups["adam"])
        tr = _transfer(ctx)
        n = ctx.num_steps
        self.lr = stable_decay(ETA_M * LR_MULT * tr, n)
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
        self.params_ = [pi.param for pi in self.mats + aux]
        self.state = {}
        self.count = 0

    def params(self):
        return self.params_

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
            p.mul_(1 - lr * WD_M)
            p.add_(u.to(p.dtype), alpha=-lr)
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
    return KLSOAPWPlugin(groups, ctx)
