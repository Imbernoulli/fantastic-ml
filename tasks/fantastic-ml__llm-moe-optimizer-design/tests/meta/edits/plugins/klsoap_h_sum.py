"""KL-SOAP-H (KL-SOAP direction with Hyperball norm control), batch-matched port.

KL-SOAP (Lin et al., 2026): SOAP's Adam in the eigenbasis of Kronecker factors
refreshed from the right- / left-WHITENED gradient covariances, with per-side
eigenvalue estimates; "-H": the direction is applied as a fixed-norm
(hyperball) step, as MuonH applies Muon's.

Code: modded-nanogpt@4ea6b93 records/track_3_optimization/results/
20260508_klsoap_h_clean_tuple_sweep/b1095_sh090/klsoap-h-b1095_sh090-K3125-
seed-1.full.txt (Track-3 record #19; the log carries the source), ported as
functions and run on a STACK of equally-shaped matrices (a leading batch dim:
the routed experts of one tensor, or a single matrix) -- the same per-matrix
arithmetic.

Gradient scale (GRAD_SUM).  The record's loss is the token SUM over the batch
(F.cross_entropy(..., reduction="sum")); this trainer hands the optimizer the
token MEAN.  The direction code has three constants that are absolute in the
gradient's scale: epsilon 1e-8 in the eigenbasis Adam, the initial eigenvalue
0.1 and the 4000 cap of the inverse-root eigenvalue estimates.  With
GRAD_SUM the ported code receives the gradient of the token-summed loss
(mean gradient x tokens per step), so those constants keep the meaning they
have in the record; the hyperball step is invariant to the update's scale, so
nothing else changes.

Hyperparameters: the record is a 512K-token-batch run.  Dang, Wen & Malladi,
"The Best Optimizer Depends on Batch Size", arXiv:2610.08975, tune the tuple
per batch size; Tables 13-14, KL-SOAP-H at 128K tokens per step (this model's
batch at the two smaller sizes): eta_M 0.009, beta1 0.929, beta2 0.974,
shampoo_beta 0.948.  Hidden matrices decay linearly over the whole run
(record: cooldown 1.0 for the KL-SOAP groups).

Shell (SHELL):
  "starter" -- Dang et al. build KL-SOAP-H inside their MuonH shell and compare
    the two on one schedule and one matrix rate.  Here that shell is the
    starter's MuonH (this model's own tuned MuonH): its AdamH output head and
    Adam embeddings / router / gates / gains with the starter's per-size
    hyperparameters and schedule (warmup, then linear decay over the whole
    run), KL-SOAP replacing the Newton-Schulz direction on every matrix of the
    matrix group (per routed expert).  The method then differs from the starter
    only in the matrix direction.
  "paper" -- the paper's own auxiliary Adam at 128K (Table 14: embed 0.3,
    output 0.00313, scalars 0.01, betas 0.434 / 0.994, no weight decay,
    cooldown 0.4: stable, then linear decay to 0 over the last 40%), hidden
    matrices on a linear decay to 0 over the whole run without warmup.  Model
    mapping as in the muonw port: the embedding rate is multiplied by this
    model's embedding init std (the record's embedding has unit-RMS rows; both
    models normalise after the lookup), router and attention gates use the
    output rate, remaining vectors the scalar rate; the auxiliary Adam epsilon
    is divided by the tokens per step under GRAD_SUM (the same statement as
    feeding it the token-sum gradient).
Rates transfer between model sizes by the ratio of the starter's Adam rate;
LR_MULT is tuned.
Refresh frequency 10.  Deviation (cost): precondition_frequency 10 instead of
the record's 1.  The basis refresh is a batched QR of every factor (per routed
expert); at frequency 1 it is far more expensive per step than the other arms.
"""
import math

import torch

from moe_lm.optim import PluginOptimizer, hyperball_

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

ETA_M = 0.009          # Dang et al. Table 13, KL-SOAP-H at 128K
LR_MULT = 1.0          # tuned
BETA1 = 0.929
BETA2 = 0.974
SHAMPOO_BETA = 0.948
EPS = 1e-8
INIT_FACTOR = 0.1
PRECONDITION_FREQUENCY = 10     # the baseline's setting
GRAD_SUM = True        # feed the ported code the token-sum gradient (the record's loss reduction)
SHELL = "starter"      # "starter": the starter's AdamH / Adam shell and schedule; "paper": Dang et al.'s auxiliary Adam
# ---- used by SHELL = "paper" only ----
AUX_BETAS = (0.434, 0.994)
AUX_EPS = 1e-10
EMBED_LR = 0.3
HEAD_LR = 0.00313
SCALAR_LR = 0.01
AUX_COOLDOWN = 0.4
HIDDEN_COOLDOWN = 1.0


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


def stable_decay(peak, n, cooldown):
    def lr(step):
        progress = step / n
        return peak * (1.0 if progress < 1 - cooldown else (1 - progress) / cooldown)
    return lr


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
    """KLSOAPH.step on the matrix group; the selected shell for the rest."""

    def __init__(self, groups, ctx):
        self.mats = list(groups["muonh"])
        tr = _transfer(ctx)
        # tokens that carry loss in one step (the last position of each sequence has no target)
        self.grad_scale = float(ctx.batch_size * (ctx.seq_len - 1)) if GRAD_SUM else 1.0
        self.shell = None
        self.adam = None
        if SHELL == "starter":
            from moe_lm.optim import MuonHRecipe
            self.lr = ctx.lr_schedule(ETA_M * LR_MULT * tr)
            # the starter shell (its own rates and schedule) for everything that is not a matrix of the matrix group
            self.shell = MuonHRecipe({"muonh": [], "adamh": list(groups["adamh"]), "adam": list(groups["adam"])}, ctx)
            self.aux_params = self.shell.params()
        else:
            assert SHELL == "paper", SHELL
            self.lr = stable_decay(ETA_M * LR_MULT * tr, ctx.num_steps, HIDDEN_COOLDOWN)
            aux = list(groups["adamh"]) + list(groups["adam"])
            init_std = 0.5 / math.sqrt(ctx.hidden_dim)
            rate = {"embedding": EMBED_LR * init_std, "lm_head": HEAD_LR,
                    "router": HEAD_LR, "attn_gate": HEAD_LR, "norm_gain": SCALAR_LR}
            by_rate = {}
            for pi in aux:
                peak = rate.get(pi.kind, SCALAR_LR if pi.param.ndim < 2 else HEAD_LR) * tr
                by_rate.setdefault(peak, []).append(pi.param)
            pg = [{"params": ps, "lr": peak} for peak, ps in sorted(by_rate.items())]
            cuda = any(p.is_cuda for g in pg for p in g["params"])
            self.adam = torch.optim.AdamW(pg, betas=AUX_BETAS, eps=AUX_EPS / self.grad_scale,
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
            if self.grad_scale != 1.0:
                g = g.float() * self.grad_scale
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
        info = {}
        if self.shell is not None:
            info = {"shell_" + k: v for k, v in self.shell.step(step).items()}
        elif self.adam is not None:
            for group, schedule in zip(self.adam.param_groups, self.aux_sched):
                group["lr"] = schedule(self.count)
            self.adam.step()
        self.count += 1
        return {"lr": lr, **info}

    def state_dict(self):
        return {"count": self.count, "state": self.state,
                "shell": self.shell.state_dict() if self.shell is not None else None,
                "adam": self.adam.state_dict() if self.adam is not None else None}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        self.state = sd["state"]
        if self.shell is not None and sd.get("shell") is not None:
            self.shell.load_state_dict(sd["shell"])
        if self.adam is not None and sd.get("adam") is not None:
            self.adam.load_state_dict(sd["adam"])


def build_optimizer(groups, ctx):
    return KLSOAPHPlugin(groups, ctx)
