"""KL-SOAP-H baseline (KL-SOAP direction with Hyperball norm control).

KL-SOAP (Lin et al., 2026): SOAP's Adam in the eigenbasis of Kronecker factors
that are refreshed from the right- / left-WHITENED gradient covariances, with
per-side eigenvalue estimates; "-H": the direction is applied as a fixed-norm
(hyperball) step, as MuonH applies Muon's.

Code: modded-nanogpt@4ea6b93 records/track_3_optimization/results/
20260508_klsoap_h_clean_tuple_sweep/b1095_sh090/klsoap-h-b1095_sh090-K3125-
seed-1.full.txt (Track-3 record #19; the log carries the source), ported as
functions: scale_invariant_update_, init_2d_klsoap_state_,
_update_eigen_sqrt_inv_, update_2d_klsoap_preconditioner_,
refresh_klsoap_basis_, klsoap_direction and KLSOAPH.step (incl. the skipped
first step, eps 1e-8, init_factor 0.1, precondition_frequency 1).  Change of
form: every function runs on a STACK of equally-shaped matrices (a leading
batch dim: the routed experts of one tensor, or a single matrix), with the
transposes / reductions written on the last two dims -- the same per-matrix
arithmetic, batched so the 256 experts per tensor do not run one by one.
Hyperparameters: Dang, Wen & Malladi, "The Best Optimizer Depends on Batch
Size", arXiv:2610.08975 (no code released; Appendix F gives the algorithms and
tuned values), Tables 13-14, KL-SOAP-H at 128K tokens per step: eta_M 0.009,
beta1 0.929, beta2 0.974, shampoo_beta 0.948.
Shell: Dang et al. build KL-SOAP-H inside their MuonH shell (MuonH's auxiliary
optimizer, its rates for that batch).  Here the shell is the starter's MuonH
(this model's own tuned MuonH): its AdamH output head and Adam embeddings /
router / gates / gains with the starter's per-level hyperparameters, and
KL-SOAP replacing the Newton-Schulz direction on every matrix of the matrix
group (per routed expert), applied as the starter's hyperball step.  The
matrix rate transfers between levels by the ratio of the starter's matrix
rate (eta_M x transfer is 0.92 x the starter's own matrix rate at every
level); LR_MULT is tuned.  BATCH_SEQS (None = the run's default batch) can pin
the sequences per step, e.g. 16 = 131,072 tokens, Dang et al.'s 128K.
Schedule: the starter's own (warmup, then linear decay to its minimum ratio),
for the matrices and for the shell, so the method differs from the starter
only in the matrix direction; Dang et al. likewise run KL-SOAP-H and MuonH at
128K on one schedule and one matrix rate (Tables 13-14: cooldown 0.4, eta_M
0.009 for both).  COOLDOWN = f selects their shape instead (stable, then a
linear decay to 0 over the last fraction f of the run, no warmup).
Paper: Wen, Dang, Lyu, Ma, Liang, arXiv:2606.16899 (Hyperball).
Refresh frequency 10.  Deviation (cost): precondition_frequency 10 instead of
the record's 1.  The basis refresh is a batched QR of every factor (per routed
expert: 18 tensors x 256 experts at the smallest size); at frequency 1 it is
far more expensive per step than the other arms.
"""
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
COOLDOWN = None        # None: the starter's schedule; f: stable, then linear decay to 0 over the last f of the run
BATCH_SEQS = None      # None: the run's default batch


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


def stable_decay(peak, n):
    def lr(step):
        progress = step / n
        return peak * (1.0 if progress < 1 - COOLDOWN else (1 - progress) / COOLDOWN)
    return lr


def schedule(ctx, peak):
    """Per-step rate (step = updates applied): the starter's schedule, or stable-then-decay when COOLDOWN is set."""
    return ctx.lr_schedule(peak) if COOLDOWN is None else stable_decay(peak, ctx.num_steps)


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
    """KLSOAPH.step on the matrix group; the starter's AdamH / Adam for the rest."""

    def __init__(self, groups, ctx):
        from moe_lm.optim import MuonHRecipe
        self.mats = list(groups["muonh"])
        # the starter shell for everything that is not a matrix of the matrix group
        self.shell = MuonHRecipe({"muonh": [], "adamh": list(groups["adamh"]), "adam": list(groups["adam"])}, ctx)
        tr = _transfer(ctx)
        self.lr = schedule(ctx, ETA_M * LR_MULT * tr)
        c = ctx.defaults
        self.shell.lr = schedule(ctx, c.learning_rate)       # AdamH head at the starter's rate
        self.shell.adam_lr = schedule(ctx, c.adam_lr)
        self.state = {}
        self.count = 0

    def params(self):
        return [pi.param for pi in self.mats] + self.shell.params()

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
        info = self.shell.step(step)
        self.count += 1
        return {"lr": lr, **{"shell_" + k: v for k, v in info.items()}}

    def state_dict(self):
        return {"count": self.count, "state": self.state, "shell": self.shell.state_dict()}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        self.state = sd["state"]
        self.shell.load_state_dict(sd["shell"])


def build_optimizer(groups, ctx):
    return KLSOAPHPlugin(groups, ctx)
