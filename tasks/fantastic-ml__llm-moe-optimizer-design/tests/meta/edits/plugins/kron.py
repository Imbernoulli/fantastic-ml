"""PSGD-Kron baseline (preconditioned SGD with Kronecker-factored preconditioners).

Momentum of the layer-normalised gradient, preconditioned by P = Q^T Q with one
Kronecker factor Q_i per tensor dim (upper-triangular for dims <= 25,000,
diagonal otherwise and for 1-D tensors); every Q update is one step of Li's
whitening-criterion fit on the (damped) momentum with a Gaussian probe, on a
deterministic schedule (every step for 2,000 steps, then with an exponentially
decaying frequency down to 0.05).  Gradients are cut into 256-blocks with their
own factors (after Levanter's merge_small_dims).  The update is RMS-clipped per
tensor (1.1), then decoupled weight decay.  Every tensor is optimised by Kron.

Method: Li, "Preconditioned Stochastic Gradient Descent", IEEE TNNLS 2018;
Li, "Black Box Lie Group Preconditioners for SGD", arXiv:2211.04422.
Code ported: the implementation Wen et al. tuned, Levanter's PSGD Kron
(levanter 1.2.dev1437 levanter/optim/kron.py: KronConfig.build,
precond_update_prob_schedule, scale_by_kron, the Q-expression / triangular-
solve / norm-bound helpers, BlockPartitioner, _merge_small_dims), in PyTorch
(checked against Levanter's JAX code at
real shapes, max parameter difference 3.4e-7).  Change for this model: a dim
that 256 does not divide gets Levanter's remainder block, zero-padded to 256
(as _pad_and_stack_matrices does).
A stacked routed-expert tensor [E, in, out] is handled as Levanter handles a
stacked (scanned) leading axis: each expert is its own [in, out] matrix with its
own blocks and factors (the expert axis is excluded from typing, merging and
partitioning), as every other matrix arm here treats experts; gradient
normalisation, the RMS clip and the damping mean stay over the whole tensor.
An expert matrix keeps its two dims (no small-dim merging): the merge heuristic
would fuse a [384, 192] expert into one 73,728-long dim, i.e. 288 dense 256 x 256
factors per expert (~230 GB of factors at the smallest size), and it fuses no
expert matrix at the larger sizes, so they are unchanged.
Hyperparameters: Wen, Hall, Ma, Liang, arXiv:2509.02046, tuned Kron (130M, 1x
Chinchilla; Wen et al.'s released sweep results, .../kron/130m/1/result.json best_config):
beta1 0.95, weight decay 0.7, normalize_grads, block size 256,
preconditioner_init_scale 1.0, preconditioner_lr 0.2, update probability
0.05 after a flat start of 2,000 steps; KronConfig defaults otherwise; no
global clipping (Levanter skips it with normalize_grads).  Weight decay on
Levanter's default mask (every >= 2-D weight except the token embedding).
The peak rate is tuned (PEAK_LR x LR_MULT; reference 0.002) on the framework
default schedule; peaks transfer between levels by the ratio of the default
recipe's Adam rate.
"""
import math

import torch

from moe_lm.optim import PluginOptimizer

PER_PARAMETER = True
REF_ADAM_LR = 0.002262484662398392   # the default recipe's Adam rate at the smallest model size

PEAK_LR = 0.002
LR_MULT = 1.0          # tuned
KRON_B1 = 0.95
WEIGHT_DECAY = 0.7
PRECOND_LR = 0.2
PRECOND_INIT_SCALE = 1.0
UPDATE_PROB_MIN = 0.05
UPDATE_PROB_FLAT_START = 2000
BLOCK_SIZE = 256


def _transfer(ctx) -> float:
    """Rate transfer between model sizes: the ratio of the default recipe's Adam rate
    to its value at the smallest size (where the rates here were tuned)."""
    return ctx.defaults.adam_lr / REF_ADAM_LR


# ---- levanter 1.2.dev1437 levanter/optim/kron.py (PSGD Kron by E. Walters), in PyTorch ----
letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
f32 = torch.float32
tiny = torch.finfo(f32).tiny

def precond_update_prob_schedule(n, max_prob=1.0, min_prob=0.03, decay=0.001, flat_start=500):
    """Exponential anneal with flat start (float32, as jnp)."""
    x = torch.tensor(-decay, dtype=f32) * torch.tensor(float(n - flat_start), dtype=f32)
    return torch.clamp(max_prob * torch.exp(x), min_prob, max_prob)

def get_preconditioner_types(shape, max_size, min_ndim, mem_save_mode):
    if len(shape) == 0:
        return [True]
    if mem_save_mode is None:
        dim_diag = [False for _ in shape]
    elif mem_save_mode == "all_diag":
        dim_diag = [True for _ in shape]
    else:
        raise ValueError("mem_save_mode must be None or 'all_diag' here")
    for i, size in enumerate(shape):
        if size == 1 or size > max_size or len(shape) < min_ndim:
            dim_diag[i] = True
    return dim_diag

def partitions(lst):
    """All partitions of a list into contiguous groups."""
    if not lst:
        return [[[]]]
    out = []
    for i in range(len(lst)):
        for part in partitions(lst[i + 1:]):
            out.append([lst[: i + 1]] + part)
    return out

def merge_small_dims(shape_to_merge, max_dim, dim_diag):
    if not shape_to_merge:
        return [], [True]
    if all(s == 1 for s in shape_to_merge):
        return [1], [True]

    def dim2loss(d, dim0=max_dim):
        """A heuristic map from dim to loss with the least loss occurs at dim0."""
        loss = 0
        if d < dim0:
            loss += math.log2(dim0 / d)
            too_small = dim0 / 8
            if d < too_small:
                loss += 100 * math.log2(too_small / d)
        else:
            loss += 10 * math.log2(d / dim0)
            too_large = 8 * dim0
            if d > too_large:
                loss += 1000 * math.log2(d / too_large)
        return loss

    best_loss = float("inf")
    best_partition = []
    for p in partitions(list(range(len(shape_to_merge)))):
        loss = 0
        merged = []
        for group in p:
            if not group:
                continue
            d = math.prod([shape_to_merge[i] for i in group])
            loss += dim2loss(d)
            merged.append(group)
        if loss < best_loss:
            best_loss = loss
            best_partition = merged
    merged_shape = [math.prod([shape_to_merge[i] for i in group]) for group in best_partition]
    merged_diag = [all(dim_diag[i] for i in group) for group in best_partition]
    return merged_shape, merged_diag

def init_Q_exprs(t_shape, scale, dim_diag, nb, device):
    """Q (identity * scale^(1/ndim), one copy per block) and einsum expressions, batched with '...'."""
    if len(t_shape) > 13:
        raise ValueError("Einstein runs out of letters!")
    scale = scale ** (1 / len(t_shape))
    Q = []
    piece1A, piece2A, piece3A = ([], "", "")
    exprGs = []
    piece1P, piece2P, piece3P, piece4P = ([], [], "", "")
    for i, (size, dim_d) in enumerate(zip(t_shape, dim_diag)):
        if dim_d:
            # use diagonal matrix as preconditioner for this dim
            Q.append(scale * torch.ones(nb, size, dtype=f32, device=device))
            piece1A.append(letters[i])
            piece2A = piece2A + letters[i]
            piece3A = piece3A + letters[i]
            piece1 = "".join([(letters[i + 13] if j == i else letters[j]) for j in range(len(t_shape))])
            exprGs.append(piece1 + "," + piece1 + "->" + letters[i + 13])
            piece1P.append(letters[i + 13])
            piece2P.append(letters[i + 13])
            piece3P = piece3P + letters[i + 13]
            piece4P = piece4P + letters[i + 13]
        else:
            # use triangular matrix as preconditioner for this dim
            Q.append(scale * torch.eye(size, dtype=f32, device=device).repeat(nb, 1, 1))
            piece1A.append(letters[i] + letters[i + 13])
            piece2A = piece2A + letters[i + 13]
            piece3A = piece3A + letters[i]
            piece1 = "".join([(letters[i + 13] if j == i else letters[j]) for j in range(len(t_shape))])
            piece2 = "".join([(letters[i + 26] if j == i else letters[j]) for j in range(len(t_shape))])
            exprGs.append(piece1 + "," + piece2 + "->" + letters[i + 13] + letters[i + 26])
            a, b, c = (letters[i], letters[i + 13], letters[i + 26])
            piece1P.append(a + b)
            piece2P.append(a + c)
            piece3P = piece3P + c
            piece4P = piece4P + b
    exprA = ",".join(piece1A) + "," + piece2A + "->" + piece3A
    exprP = ",".join(piece1P) + "," + ",".join(piece2P) + "," + piece3P + "->" + piece4P

    def batched(e):
        ins, out = e.split("->")
        return ",".join("..." + x for x in ins.split(",")) + "->..." + out

    return Q, (batched(exprA), tuple(batched(e) for e in exprGs), batched(exprP))

def norm_lower_bound(A):
    """Cheap lower bound for the spectral norm of each (hermitian) block A[k]."""
    max_abs = A.abs().amax(dim=(-2, -1))
    safe = torch.where(max_abs > 0, max_abs, torch.ones_like(max_abs))
    A = A / safe[:, None, None]
    aa = A * A
    aa_sum0 = aa.sum(dim=-2)
    i = aa_sum0.argmax(dim=-1)
    x = torch.gather(A, 2, i[:, None, None].expand(A.shape[0], A.shape[1], 1)).squeeze(-1)
    x = (x.unsqueeze(-2) @ A).squeeze(-2)
    x = x / torch.linalg.norm(x, dim=-1, keepdim=True)
    res = max_abs * torch.linalg.norm((x.unsqueeze(-2) @ A.mT).squeeze(-2), dim=-1)
    return torch.where(max_abs > 0, res, max_abs)

def conjB_fn(Q, G, V, dim_diag):
    """Compute conjB (per block: V with every factor's inverse applied, Q_i^-T on dim i)."""
    order = G.dim() - 1
    p = list(range(order))
    conjB = V.permute([0] + [1 + x for x in p[1:] + p[:1]])
    for i, q in enumerate(Q):
        if dim_diag[i]:
            conjB = conjB / q.reshape([q.shape[0]] + [1] * (order - 1) + [q.shape[-1]])
        else:
            # X @ inv(q), q upper triangular (jax.lax.linalg.triangular_solve, left_side=False, lower=False)
            if order < 2:
                # a 1-D block: solve with X as a row vector (as _solve_triangular_right)
                conjB = torch.linalg.solve_triangular(q, conjB.unsqueeze(-2), upper=True,
                                                      left=False).squeeze(-2)
            else:
                qq = q.reshape([q.shape[0]] + [1] * (order - 2) + [q.shape[-2], q.shape[-1]])
                conjB = torch.linalg.solve_triangular(qq, conjB, upper=True, left=False)
        if i < order - 1:
            conjB = conjB.transpose(1 + i, order)
    return conjB

# The einsum expressions of init_Q_exprs, evaluated as one contraction per tensor dim (torch.einsum
# without opt_einsum contracts left to right and would materialise a dense
# (blocks x 50304 x 256 x 256) intermediate on the tied embedding):
#   exprA  = Q_1 . Q_2 . G             (each factor applied along its own dim)
#   exprGs = per-dim Gram of A / conjB over all other dims (diagonal: sum of squares)
#   exprP  = (Q_1^T Q_1) . (Q_2^T Q_2) . G
def apply_q(X, q, i, diag, transpose=False):
    """X[..., n (dim i), ...] -> sum_n q[a, n] X[..., n, ...]  (q^T if transpose); diag: q[n] X[..n..]."""
    if diag:
        return X * q.reshape([q.shape[0]] + [q.shape[-1] if j == i else 1 for j in range(X.dim() - 1)])
    qt = q if transpose else q.mT
    if X.dim() == 2:
        # 1-D blocks: a row vector per block
        return (X.unsqueeze(-2) @ qt).squeeze(-2)
    Xm = X.movedim(i + 1, -1)
    Xm = Xm @ qt.reshape([q.shape[0]] + [1] * (X.dim() - 3) + list(q.shape[1:]))
    return Xm.movedim(-1, i + 1)

def gram(X, i, diag):
    """exprGs[i](X, X): contraction of X with itself over every dim but i."""
    Xi = X.movedim(i + 1, 1)
    Xi = Xi.reshape(Xi.shape[0], Xi.shape[1], -1)
    if diag:
        return (Xi * Xi).sum(dim=-1)
    return Xi @ Xi.mT

def update_precond(Q, G, conjB, exprs, precond_lr, dim_diag):
    """Compute A and update Q."""
    A = G
    for i, q in enumerate(Q):
        A = apply_q(A, q, i, dim_diag[i])
    new_Q = []
    for i, q in enumerate(Q):
        term1 = gram(A, i, dim_diag[i])
        term2 = gram(conjB, i, dim_diag[i])
        if dim_diag[i]:
            q = q - precond_lr / ((term1 + term2).abs().amax(dim=-1, keepdim=True) + tiny) * (term1 - term2) * q
        else:
            step = precond_lr / (norm_lower_bound(term1 + term2) + tiny)
            q = q - step[:, None, None] * torch.triu(term1 - term2) @ q
        new_Q.append(q)
    return new_Q

def precond_grad(Q, G, exprs):
    """Precondition gradient G with preconditioner Q (P = Q^T Q per dim)."""
    for i, q in enumerate(Q):
        d = q.dim() == 2
        G = apply_q(apply_q(G, q, i, d), q, i, d, transpose=True)
    return G

def to_blocks(t, bshape, counts, lead=None):
    if lead is not None:   # scanned leading axis (one slice per routed expert)
        k = len(bshape)
        inter = [lead]
        for c, b in zip(counts, bshape):
            inter += [c, b]
        t = t.reshape(inter).permute([0] + [1 + 2 * i for i in range(k)] + [2 + 2 * i for i in range(k)])
        return t.reshape([-1] + list(bshape))
    k = len(bshape)
    inter = []
    for c, b in zip(counts, bshape):
        inter += [c, b]
    t = t.reshape(inter).permute([2 * i for i in range(k)] + [2 * i + 1 for i in range(k)])
    return t.reshape([-1] + list(bshape))

def from_blocks(t, bshape, counts, lead=None):
    if lead is not None:
        k = len(bshape)
        t = t.reshape([lead] + list(counts) + list(bshape))
        perm = [0]
        for i in range(k):
            perm += [1 + i, 1 + k + i]
        return t.permute(perm).reshape([lead] + [c * s for c, s in zip(counts, bshape)])
    k = len(bshape)
    t = t.reshape(list(counts) + list(bshape))
    perm = []
    for i in range(k):
        perm += [i, k + i]
    return t.permute(perm).reshape([c * s for c, s in zip(counts, bshape)])

class Kron(torch.optim.Optimizer):
    """
    PSGD Kron (levanter.optim.kron.KronConfig + scale_by_kron): b1 momentum of the (optionally
    layer-normalised) gradient, Kronecker-factored preconditioner Q per 256-block, updated on a
    deterministic schedule; then clip_by_block_rms(1.1), decoupled weight decay, -lr.
    """
    def __init__(self, params, lr=0.001, b1=0.9, weight_decay=0.1, normalize_grads=False,
                 preconditioner_update_probability=0.05, update_prob_flat_start=500,
                 max_size_triangular=25000, min_ndim_triangular=2, memory_save_mode=None,
                 preconditioner_lr=0.1, preconditioner_init_scale=1.0, merge_small_dims=True,
                 target_merged_dim_size=8192, partition_grads_into_blocks=True, block_size=256,
                 block_rms_threshold=1.1, scanned=None):
        defaults = dict(lr=lr, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.hp = dict(b1=b1, normalize_grads=normalize_grads,
                       min_prob=preconditioner_update_probability, flat_start=update_prob_flat_start,
                       max_size_triangular=max_size_triangular, min_ndim_triangular=min_ndim_triangular,
                       memory_save_mode=memory_save_mode, precond_lr=preconditioner_lr,
                       init_scale=preconditioner_init_scale, merge_small_dims=merge_small_dims,
                       target_merged_dim_size=target_merged_dim_size,
                       partition=partition_grads_into_blocks, block_size=block_size,
                       block_rms=block_rms_threshold)
        self.scanned = set(scanned or ())
        self.count = 0
        self.update_counter = 0
        self.balance_counter = 0
        self.gen = None

    def rand_like(self, t):
        # the Gaussian probe (fixed seed: identical on every DDP rank)
        if self.gen is None:
            self.gen = torch.Generator(device=t.device)
            self.gen.manual_seed(0)
        return torch.randn(t.shape, generator=self.gen, device=t.device, dtype=t.dtype)

    def layout(self, p):
        hp = self.hp
        lead = p.shape[0] if id(p) in self.scanned else None
        shape = list(p.shape[1:]) if lead is not None else list(p.shape)
        dim_diag = get_preconditioner_types(shape, hp['max_size_triangular'],
                                            hp['min_ndim_triangular'], hp['memory_save_mode'])
        merged = shape
        if hp['merge_small_dims'] and lead is None:
            merged, dim_diag = merge_small_dims(shape, hp['target_merged_dim_size'], dim_diag)
        bshape, counts = [], []
        for d, dd in zip(merged, dim_diag):
            if hp['partition'] and 0 < hp['block_size'] < d and not dd:
                # BlockPartitioner: 256-blocks plus a remainder block, which
                # _pad_and_stack_matrices zero-pads to 256 (= padding the dim)
                bshape.append(hp['block_size'])
                counts.append(-(-d // hp['block_size']))
            else:
                bshape.append(d)
                counts.append(1)
        return merged, dim_diag, bshape, counts, lead

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        hp = self.hp
        self.count += 1
        count_inc = self.count
        update_prob_in = precond_update_prob_schedule(count_inc, min_prob=hp['min_prob'],
                                                      flat_start=hp['flat_start'])

        items = []
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                # normalize grads
                if hp['normalize_grads']:
                    g = g / (torch.linalg.norm(g) + 1e-16)
                state = self.state[p]
                if 'mu' not in state:
                    merged, dim_diag, bshape, counts, lead = self.layout(p)
                    nb = (lead or 1) * math.prod(counts)
                    # _pad_and_stack_matrices pads every block dim to a multiple of block_size
                    pshape = ([-(-b // hp['block_size']) * hp['block_size'] for b in bshape]
                              if hp['partition'] else list(bshape))
                    Q, exprs = init_Q_exprs(pshape, hp['init_scale'], dim_diag, nb, p.device)
                    state['mu'] = torch.zeros_like(p)
                    state['Q'] = Q
                    state['layout'] = (merged, dim_diag, bshape, counts, exprs, pshape, lead)
                # momentum (bias-corrected)
                mu = state['mu']
                mu.mul_(hp['b1']).add_(g, alpha=1 - hp['b1'])
                momentum_update = mu / (1 - hp['b1'] ** count_inc)
                merged, dim_diag, bshape, counts, exprs, pshape, lead = state['layout']
                pre = [] if lead is None else [lead]
                lsl = () if lead is None else (slice(None),)
                mm = momentum_update.reshape(pre + list(merged))
                full = [c * b for c, b in zip(counts, bshape)]
                if full != list(merged):
                    mp = mm.new_zeros(pre + full)
                    mp[lsl + tuple(slice(0, d) for d in merged)] = mm
                    mm = mp
                blocked = to_blocks(mm, bshape, counts, lead)
                if list(pshape) != list(bshape):
                    padded = blocked.new_zeros([blocked.shape[0]] + list(pshape))
                    padded[tuple([slice(None)] + [slice(0, b) for b in bshape])] = blocked
                    blocked = padded
                items.append((p, group, state, blocked))

        # update preconditioner deterministically
        update_counter_inc = self.update_counter + 1
        do_update = update_counter_inc >= (1 / update_prob_in).item()
        self.update_counter = 0 if do_update else update_counter_inc
        if do_update:
            # balance preconditioners about every 100 updates
            balance_counter_inc = self.balance_counter + 1
            do_balances = balance_counter_inc >= 100
            self.balance_counter = 0 if do_balances else balance_counter_inc
            damp_eps = torch.sqrt(torch.tensor(torch.finfo(f32).eps, dtype=f32))
            for p, group, state, blocked in items:
                merged, dim_diag, bshape, counts, exprs, pshape, lead = state['layout']
                Q = state['Q']
                if do_balances:
                    norms = torch.stack([q.abs().reshape(q.shape[0], -1).amax(dim=-1) for q in Q], dim=-1)
                    gmean = torch.exp(torch.mean(torch.log(norms), dim=-1, keepdim=True))
                    to_mul = gmean / norms
                    Q = [q * to_mul[:, i].reshape([q.shape[0]] + [1] * (q.dim() - 1))
                         for i, q in enumerate(Q)]
                V = self.rand_like(blocked)
                # damp based on machine precision
                grads_in = blocked + damp_eps.to(blocked.device) * torch.mean(torch.abs(blocked)) * V
                conjB = conjB_fn(Q, grads_in, V, dim_diag)
                state['Q'] = update_precond(Q, grads_in, conjB, exprs, hp['precond_lr'], dim_diag)

        # precondition gradients, un-partition, un-merge; clip_by_block_rms; weight decay; -lr
        for p, group, state, blocked in items:
            merged, dim_diag, bshape, counts, exprs, pshape, lead = state['layout']
            u = precond_grad(state['Q'], blocked, exprs)
            u = u[tuple([slice(None)] + [slice(0, b) for b in bshape])]   # _unstack_and_unpad_matrices
            u = from_blocks(u, bshape, counts, lead)
            lsl = () if lead is None else (slice(None),)
            u = u[lsl + tuple(slice(0, d) for d in merged)].reshape(p.shape)
            clip_denom = torch.clamp(torch.sqrt(torch.mean(u * u)) / hp['block_rms'], min=1.0)
            u = u / clip_denom
            if group['weight_decay'] > 0:
                u = u + group['weight_decay'] * p
            p.add_(u, alpha=-group['lr'])
        return loss


# ---- end of the ported code ----


class KronPlugin(PluginOptimizer):
    def __init__(self, groups, ctx):
        allp = [pi for g in groups.values() for pi in g]
        decay = [pi.param for pi in allp if pi.param.ndim >= 2 and pi.kind != "embedding"]
        nodecay = [pi.param for pi in allp if not (pi.param.ndim >= 2 and pi.kind != "embedding")]
        self.params_ = decay + nodecay
        self.sched = ctx.lr_schedule(PEAK_LR * LR_MULT * _transfer(ctx))
        pg = [g for g in ({"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": nodecay, "weight_decay": 0.0})
              if g["params"]]
        self.opt = Kron(pg, lr=PEAK_LR, b1=KRON_B1, weight_decay=WEIGHT_DECAY, normalize_grads=True,
                        preconditioner_update_probability=UPDATE_PROB_MIN,
                        update_prob_flat_start=UPDATE_PROB_FLAT_START, preconditioner_lr=PRECOND_LR,
                        preconditioner_init_scale=PRECOND_INIT_SCALE, block_size=BLOCK_SIZE,
                        scanned={id(pi.param) for pi in allp
                                 if pi.kind == "expert_matrix" and pi.param.ndim == 3}) if pg else None
        self.count = 0

    def params(self):
        return self.params_

    @torch.no_grad()
    def step(self, step):
        lr = self.sched(self.count)
        if self.opt is not None:
            for g in self.opt.param_groups:
                g["lr"] = lr
            self.opt.step()
        self.count += 1
        return {"lr": lr}

    def state_dict(self):
        if self.opt is None:
            return {"count": self.count, "opt": None}
        return {"count": self.count, "opt": self.opt.state_dict(),
                "counters": (self.opt.count, self.opt.update_counter, self.opt.balance_counter)}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        if self.opt is not None and sd["opt"] is not None:
            self.opt.load_state_dict(sd["opt"])
            self.opt.count, self.opt.update_counter, self.opt.balance_counter = sd["counters"]


def build_optimizer(groups, ctx):
    return KronPlugin(groups, ctx)
