"""DIF-Large baseline for ai4bio-protein-inverse-folding.

Reference: github.com/flagshippioneering/pi-rldif @ c01099f488e4ef17dbc25969d3e3111aeff81507 (MIT)
           model/mod_pifold.py (InverseFoldingDiffusionPiFoldModel + GeneralGNN/
           StructureEncoder/MLPDecoder), model/categorical_diffuser.py, model/diffuser.py,
           configs/config.yaml.
Paper: Ektefaie, Viessmann, Narayanan, Dresser, Kim & Mkrtchyan, "Reinforcement learning
       on structure-conditioned categorical diffusion for protein inverse folding",
       arXiv:2410.17173 (2024).

DIF-Large = the SUPERVISED categorical-diffusion denoiser (the "DIF_Large"/RLDIF model)
WITHOUT the RL stage (the RL fine-tuning is a separate documented stage in the paper and
repo; only the supervised D3PM training is ported). The denoiser is PiFold (this task's
faithful featurizer + GeneralGNN stack) in diffusion_mode: the noisy one-hot sequence and
the timestep t/T (21 dims) are embedded and combined with the geometric node embedding, and
concatenated to the decoder input (MLPDecoder(hidden+21)); the last encoder layer does no
edge update. Diffusion = D3PM multinomial (Austin et al., arXiv:2102.05379) over amino-acid
identity with a cosine schedule shifted so alphabar_T = 0 (diffuser.py set_schedule), T=150,
K=20. Training uses the scaffold's training_loss hook (sample t, noise the native sequence,
predict x0, variational loss); inference runs the full reverse chain from a uniform
categorical prior inside forward(X, mask) and returns the final x0 log-probabilities
(structure only, no native sequence). No pretrain hook (single-stage).

Faithful-port notes: (1) the reference feeds the decoder's x0 PROBABILITIES through a second
log-softmax in p_pred (mod_pifold.py sets features_pred = exp(log_probs); diffuser.p_pred
does LogSoftmax(eps_pred)); this double-softmax is reproduced exactly. (2) norm_diffusion_features
is applied twice (mod_pifold.py:358-360), reproduced. (3) virtual atoms randomly initialised
(mod_pifold.py:55). The repo is MIT-licensed.
"""

_FILE = "ProteinInvBench/custom_invfold.py"

_CONTENT = r"""\
# =====================================================================
# EDITABLE SECTION START — DIF-Large baseline (supervised categorical diffusion)
# =====================================================================
# DIF-Large (Ektefaie et al., "Reinforcement learning on structure-conditioned
# categorical diffusion for protein inverse folding", arXiv:2410.17173), ported from
# github.com/flagshippioneering/pi-rldif @ c01099f4 (MIT). This is the SUPERVISED
# discrete-diffusion model (the "DIF_Large"/RLDIF denoiser) WITHOUT the RL stage
# (the RL fine-tuning is a documented separate stage in the paper; only the supervised
# categorical-diffusion training is ported here).
#   diffusion  model/diffuser.py (BaseDiffuser.set_schedule cosine shifted so
#              alphabar_T=0; CategoricalBaseDiffuser q_pred/q_posterior/noise_features/
#              p_pred/log_sample_categorical/compute_losses/kl_prior) and
#              model/categorical_diffuser.py (noise_batch/denoise_batch/sample/init_sample_batch)
#   denoiser   model/mod_pifold.py InverseFoldingDiffusionPiFoldModel (PiFold featurizer +
#              GeneralGNN/StructureEncoder/MLPDecoder) with diffusion_mode: the noisy
#              one-hot + t/T (21) are embedded (diffusion_features -> W_v_diff), combined
#              with the geometric node embedding (combine_features), and concatenated to
#              the decoder input (MLPDecoder(hidden+21)); the last encoder layer does no
#              edge update (StructureEncoder edge_net='None' on the final layer).
#   config     configs/config.yaml: T=150, num_categories=20, 10 layers, hidden 128,
#              virtual_num 3, diffusion_mode True, lr 1e-3.
# The PiFold feature / GNN scaffolding is the same faithful port used by this task's
# `pifold` arm. Training uses the scaffold's training_loss hook (sample t, noise the
# native sequence, predict x0, D3PM variational loss); inference runs the full reverse
# chain (T=150) from a uniform categorical prior inside forward(X, mask) and returns the
# final step's x0 log-probabilities (structure only; no native sequence in the process).

import numpy as np


def _pf_normalize(t, dim=-1):
    t = torch.div(t, torch.norm(t, dim=dim, keepdim=True))
    return torch.nan_to_num(t, nan=0.0)


def _pf_gather_nodes(nodes, idx):
    B, L, K = idx.shape
    flat = idx.reshape(B, -1).unsqueeze(-1).expand(-1, -1, nodes.size(2))
    return torch.gather(nodes, 1, flat).view(B, L, K, -1)


def _pf_gather_edges(edges, idx):
    return torch.gather(edges, 2, idx.unsqueeze(-1).expand(-1, -1, -1, edges.size(-1)))


def _pf_cal_dihedral(X, eps=1e-7):
    dX = X[:, 1:, :] - X[:, :-1, :]
    U = _pf_normalize(dX, dim=-1)
    u_0, u_1, u_2 = U[:, :-2, :], U[:, 1:-1, :], U[:, 2:, :]
    n_0 = _pf_normalize(torch.cross(u_0, u_1, dim=-1), dim=-1)
    n_1 = _pf_normalize(torch.cross(u_1, u_2, dim=-1), dim=-1)
    cosD = torch.clamp((n_0 * n_1).sum(-1), -1 + eps, 1 - eps)
    v = _pf_normalize(torch.cross(n_0, n_1, dim=-1), dim=-1)
    return torch.sign((-v * u_1).sum(-1)) * torch.acos(cosD)


def _pf_dihedrals(X, eps=1e-7):
    X = X[:, :, :3, :].reshape(X.shape[0], 3 * X.shape[1], 3)
    D = F.pad(_pf_cal_dihedral(X), (1, 2), 'constant', 0)
    D = D.view(D.size(0), D.size(1) // 3, 3)
    dih = torch.cat((torch.cos(D), torch.sin(D)), 2)
    dX = X[:, 1:, :] - X[:, :-1, :]
    U = _pf_normalize(dX, dim=-1)
    cosA = torch.clamp((U[:, :-2, :] * U[:, 1:-1, :]).sum(-1), -1 + eps, 1 - eps)
    A = F.pad(torch.acos(cosA), (1, 2), 'constant', 0)
    A = A.view(A.size(0), A.size(1) // 3, 3)
    return torch.cat((dih, torch.cos(A), torch.sin(A)), 2)


def _pf_rbf(D, num_rbf=16):
    mu = torch.linspace(0., 20., num_rbf, device=D.device).view(1, 1, 1, -1)
    sigma = 20. / num_rbf
    return torch.exp(-((D.unsqueeze(-1) - mu) / sigma) ** 2)


def _pf_get_rbf(A, B, E_idx=None, num_rbf=16):
    if E_idx is not None:
        D = torch.sqrt(torch.sum((A[:, :, None, :] - B[:, None, :, :]) ** 2, -1) + 1e-6)
        D = _pf_gather_edges(D[:, :, :, None], E_idx)[:, :, :, 0]
    else:
        D = torch.sqrt(torch.sum((A[:, :, None, :] - B[:, :, None, :]) ** 2, -1) + 1e-6)
    return _pf_rbf(D, num_rbf)


def _pf_quaternions(R):
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    Rxx, Ryy, Rzz = diag.unbind(-1)
    magnitudes = torch.abs(1 + torch.stack([Rxx - Ryy - Rzz, -Rxx + Ryy - Rzz, -Rxx - Ryy + Rzz], -1))
    magnitudes = torch.where(magnitudes == 0.0, torch.full_like(magnitudes, 1e-12), magnitudes)
    magnitudes = 0.5 * torch.sqrt(magnitudes)
    _R = lambda i, j: R[..., i, j]
    signs = torch.sign(torch.stack([_R(2, 1) - _R(1, 2), _R(0, 2) - _R(2, 0), _R(1, 0) - _R(0, 1)], -1))
    w = torch.sqrt(F.relu(1 + diag.sum(-1, keepdim=True))) / 2.
    return _pf_normalize(torch.cat((signs * magnitudes, w), -1), dim=-1)


def _pf_orientations(X, E_idx):
    V = X.clone()
    X = X[:, :, :3, :].reshape(X.shape[0], 3 * X.shape[1], 3)
    dX = X[:, 1:, :] - X[:, :-1, :]
    U = _pf_normalize(dX, dim=-1)
    u_0, u_1 = U[:, :-2, :], U[:, 1:-1, :]
    n_0 = _pf_normalize(torch.cross(u_0, u_1, dim=-1), dim=-1)[:, ::3, :]
    b_1 = _pf_normalize(u_0 - u_1, dim=-1)[:, ::3, :]
    X = X[:, ::3, :]
    Q = torch.stack((b_1, n_0, torch.cross(b_1, n_0, dim=-1)), 2)
    Q = Q.view(list(Q.shape[:2]) + [9])
    Q = F.pad(Q, (0, 0, 0, 1), 'constant', 0)
    Q_nb = _pf_gather_nodes(Q, E_idx)
    nbrs = [_pf_gather_nodes(V[:, :, a, :], E_idx) for a in (1, 0, 2, 3)]
    Q = Q.view(list(Q.shape[:2]) + [3, 3]).unsqueeze(2)
    Q_nb = Q_nb.view(list(Q_nb.shape[:3]) + [3, 3])
    dX = torch.stack(nbrs, dim=3) - X[:, :, None, None, :]
    dU = torch.matmul(Q[:, :, :, None, :, :], dX[..., None]).squeeze(-1)
    B, N, K = dU.shape[:3]
    E_direct = _pf_normalize(dU, dim=-1).reshape(B, N, K, -1)
    q = _pf_quaternions(torch.matmul(Q.transpose(-1, -2), Q_nb))
    dX_in = V[:, :, [0, 2, 3], :] - X.unsqueeze(-2)
    dU_in = _pf_normalize(torch.matmul(Q, dX_in.unsqueeze(-1)).squeeze(-1), dim=-1)
    return dU_in.reshape(B, N, -1), E_direct, q


def _pf_sin_embed(d, num=16):
    freq = torch.exp(torch.arange(0, num, 2, dtype=torch.float32, device=d.device) * -(np.log(10000.0) / num))
    ang = d.float()[:, None] * freq[None, :]
    return torch.cat((torch.cos(ang), torch.sin(ang)), -1)


def _pf_scatter_sum(src, index, n):
    out = torch.zeros((n,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


def _pf_scatter_softmax(logits, index, n):
    mx = torch.full((n,) + tuple(logits.shape[1:]), -1e30, dtype=logits.dtype, device=logits.device)
    mx = mx.scatter_reduce(0, index.view(-1, *([1] * (logits.dim() - 1))).expand_as(logits), logits,
                           reduce='amax', include_self=True)
    e = torch.exp(logits - mx[index])
    return e / _pf_scatter_sum(e, index, n)[index]


def _pf_scatter_mean(src, index, n):
    s = _pf_scatter_sum(src, index, n)
    c = _pf_scatter_sum(torch.ones_like(src[:, :1]), index, n).clamp(min=1)
    return s / c



class PiFoldNeighborAttention(nn.Module):
    def __init__(self, num_hidden, num_in, num_heads=4):
        super().__init__()
        self.num_heads, self.num_hidden = num_heads, num_hidden
        self.W_V = nn.Sequential(nn.Linear(num_in, num_hidden), nn.GELU(),
                                 nn.Linear(num_hidden, num_hidden), nn.GELU(),
                                 nn.Linear(num_hidden, num_hidden))
        self.Bias = nn.Sequential(nn.Linear(num_hidden * 3, num_hidden), nn.ReLU(),
                                  nn.Linear(num_hidden, num_hidden), nn.ReLU(),
                                  nn.Linear(num_hidden, num_heads))
        self.W_O = nn.Linear(num_hidden, num_hidden, bias=False)

    def forward(self, h_V, h_E, center_id):
        E, H = h_E.shape[0], self.num_heads
        d = self.num_hidden // H
        w = self.Bias(torch.cat([h_V[center_id], h_E], dim=-1)).view(E, H, 1)
        attend = _pf_scatter_softmax(w / np.sqrt(d), center_id, h_V.shape[0])
        Vv = self.W_V(h_E).view(-1, H, d)
        out = _pf_scatter_sum(attend * Vv, center_id, h_V.shape[0]).view(-1, self.num_hidden)
        return self.W_O(out)


class PiFoldEdgeMLP(nn.Module):
    def __init__(self, num_hidden, num_in, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(num_hidden)
        self.W11 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W12 = nn.Linear(num_hidden, num_hidden)
        self.W13 = nn.Linear(num_hidden, num_hidden)
        self.act = nn.GELU()

    def forward(self, h_V, h_E, src_idx, dst_idx):
        h_EV = torch.cat([h_V[src_idx], h_E, h_V[dst_idx]], dim=-1)
        msg = self.W13(self.act(self.W12(self.act(self.W11(h_EV)))))
        return self.norm(h_E + self.dropout(msg))


class PiFoldGNNLayer(nn.Module):
    # GeneralGNN(node_net='AttMLP', edge_net='EdgeMLP'|'None', node_context=1)
    # model/mod_pifold.py:835-901. edge_update=False on the final encoder layer.
    def __init__(self, num_hidden, num_in, dropout=0.1, edge_update=True):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.ModuleList([nn.BatchNorm1d(num_hidden) for _ in range(2)])
        self.attention = PiFoldNeighborAttention(num_hidden, num_in, num_heads=4)
        self.edge_update = PiFoldEdgeMLP(num_hidden, num_in, dropout=0.1) if edge_update else None
        self.dense = nn.Sequential(nn.Linear(num_hidden, num_hidden * 4), nn.ReLU(),
                                   nn.Linear(num_hidden * 4, num_hidden))
        self.V_MLP_g = nn.Sequential(nn.Linear(num_hidden, num_hidden), nn.ReLU(),
                                     nn.Linear(num_hidden, num_hidden), nn.ReLU(),
                                     nn.Linear(num_hidden, num_hidden), nn.Sigmoid())

    def forward(self, h_V, h_E, src_idx, dst_idx, batch_id, n_graphs):
        dh = self.attention(h_V, torch.cat([h_E, h_V[dst_idx]], dim=-1), src_idx)
        h_V = self.norm[0](h_V + self.dropout(dh))
        h_V = self.norm[1](h_V + self.dropout(self.dense(h_V)))
        if self.edge_update is not None:
            h_E = self.edge_update(h_V, h_E, src_idx, dst_idx)
        c_V = _pf_scatter_mean(h_V, batch_id, n_graphs)
        h_V = h_V * self.V_MLP_g(c_V[batch_id])
        return h_V, h_E


_PF_NODE_PAIRS = ['Ca-N', 'Ca-C', 'Ca-O', 'N-C', 'N-O', 'O-C']
_PF_EDGE_PAIRS = ['Ca-Ca', 'Ca-C', 'C-Ca', 'Ca-N', 'N-Ca', 'Ca-O', 'O-Ca', 'C-C',
                  'C-N', 'N-C', 'C-O', 'O-C', 'N-N', 'N-O', 'O-N', 'O-O']


class StructureEncoder(nn.Module):
    # PiFold geometric encoder (features + embedding + GeneralGNN). Diffusion-specific
    # node injection and the decoder live in InverseFoldingModel, matching
    # mod_pifold.py mod_forward (diffusion features are combined after W_v, before the
    # GNN; the decoder concatenates h_diff).
    def __init__(self, hidden_dim=128, num_layers=10, k_neighbors=30, dropout=0.1, num_rbf=16):
        super().__init__()
        self.top_k, self.num_rbf = k_neighbors, num_rbf
        nv = 3
        self.virtual_atoms = nn.Parameter(torch.rand(nv, 3))   # mod_pifold.py:55
        node_in = (len(_PF_NODE_PAIRS) + nv * (nv - 1)) * num_rbf + 12 + 9          # 213
        edge_in = (len(_PF_EDGE_PAIRS) + nv + nv * (nv - 1)) * num_rbf + 4 + 12 + 16 + 16   # 448
        self.node_embedding = nn.Linear(node_in, hidden_dim, bias=True)
        self.edge_embedding = nn.Linear(edge_in, hidden_dim, bias=True)
        self.norm_nodes = nn.BatchNorm1d(hidden_dim)
        self.norm_edges = nn.BatchNorm1d(hidden_dim)
        self.W_v = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=True), nn.LeakyReLU(), nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim, bias=True), nn.LeakyReLU(), nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim, bias=True))
        self.W_e = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.layers = nn.ModuleList([
            PiFoldGNNLayer(hidden_dim, hidden_dim * 2, dropout, edge_update=(i != num_layers - 1))
            for i in range(num_layers)])

    def _features(self, X, mask):
        B, N = X.shape[0], X.shape[1]
        mask_bool = mask == 1
        X_ca = X[:, :, 1, :]
        mask_2D = mask.unsqueeze(1) * mask.unsqueeze(2)
        dX = X_ca.unsqueeze(1) - X_ca.unsqueeze(2)
        D = (1. - mask_2D) * 10000 + mask_2D * torch.sqrt((dX ** 2).sum(3) + 1e-6)
        D_max, _ = D.max(-1, keepdim=True)
        D_adjust = D + (1. - mask_2D) * (D_max + 1)
        _, E_idx = torch.topk(D_adjust, min(self.top_k, N), dim=-1, largest=False)
        mask_attend = (mask.unsqueeze(-1) * _pf_gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)) == 1
        esel = lambda x: torch.masked_select(x, mask_attend.unsqueeze(-1)).reshape(-1, x.shape[-1])
        nsel = lambda x: torch.masked_select(x, mask_bool.unsqueeze(-1)).reshape(-1, x.shape[-1])

        V_angles = nsel(_pf_dihedrals(X))
        V_direct, E_direct, E_angles = _pf_orientations(X, E_idx)
        V_direct, E_direct, E_angles = nsel(V_direct), esel(E_direct), esel(E_angles)

        atoms = {'N': X[:, :, 0, :], 'Ca': X[:, :, 1, :], 'C': X[:, :, 2, :], 'O': X[:, :, 3, :]}
        b = atoms['Ca'] - atoms['N']
        c = atoms['C'] - atoms['Ca']
        a = torch.cross(b, c, dim=-1)
        va = self.virtual_atoms / torch.norm(self.virtual_atoms, dim=1, keepdim=True)
        for i in range(va.shape[0]):
            atoms['v%d' % i] = va[i][0] * a + va[i][1] * b + va[i][2] * c + atoms['Ca']

        node_dist = [nsel(_pf_get_rbf(atoms[p.split('-')[0]], atoms[p.split('-')[1]], None, self.num_rbf).squeeze(2))
                     for p in _PF_NODE_PAIRS]
        for i in range(va.shape[0]):
            for j in range(i):
                node_dist.append(nsel(_pf_get_rbf(atoms['v%d' % i], atoms['v%d' % j], None, self.num_rbf).squeeze(2)))
                node_dist.append(nsel(_pf_get_rbf(atoms['v%d' % j], atoms['v%d' % i], None, self.num_rbf).squeeze(2)))
        edge_dist = [esel(_pf_get_rbf(atoms[p.split('-')[0]], atoms[p.split('-')[1]], E_idx, self.num_rbf))
                     for p in _PF_EDGE_PAIRS]
        for i in range(va.shape[0]):
            edge_dist.append(esel(_pf_get_rbf(atoms['v%d' % i], atoms['v%d' % i], E_idx, self.num_rbf)))
            for j in range(i):
                edge_dist.append(esel(_pf_get_rbf(atoms['v%d' % i], atoms['v%d' % j], E_idx, self.num_rbf)))
                edge_dist.append(esel(_pf_get_rbf(atoms['v%d' % j], atoms['v%d' % i], E_idx, self.num_rbf)))
        h_V = torch.cat(node_dist + [V_angles, V_direct], dim=-1)
        h_E = torch.cat(edge_dist + [E_angles, E_direct], dim=-1)

        shift = mask.sum(dim=1).cumsum(dim=0) - mask.sum(dim=1)
        src = torch.masked_select(shift.view(B, 1, 1) + E_idx, mask_attend)
        dst = torch.masked_select(shift.view(B, 1, 1) + torch.arange(0, N, device=X.device).view(1, -1, 1)
                                  .expand_as(mask_attend), mask_attend)
        edge_idx = torch.stack((dst, src), dim=0).long()
        pos = _pf_sin_embed(edge_idx[0] - edge_idx[1], 16)
        chain = _pf_sin_embed(torch.ones_like(edge_idx[0]), 16)
        h_E = torch.cat([h_E, pos, chain], dim=-1)
        batch_id = mask_bool.nonzero()[:, 0]
        return h_V, h_E, edge_idx, batch_id, mask_bool

    def embed(self, X, mask):
        h_V, h_E, edge_idx, batch_id, mask_bool = self._features(X, mask)
        h_V = self.W_v(self.norm_nodes(self.node_embedding(h_V)))
        h_E = self.W_e(self.norm_edges(self.edge_embedding(h_E)))
        return h_V, h_E, edge_idx, batch_id, mask_bool

    def run_gnn(self, h_V, h_E, edge_idx, batch_id, n_graphs):
        src_idx, dst_idx = edge_idx[0], edge_idx[1]
        for layer in self.layers:
            h_V, h_E = layer(h_V, h_E, src_idx, dst_idx, batch_id, n_graphs)
        return h_V

    def forward(self, X, mask):   # contract-compliant geometric readout (unused by the diffusion path)
        h_V, h_E, edge_idx, batch_id, mask_bool = self.embed(X, mask)
        return self.run_gnn(h_V, h_E, edge_idx, batch_id, X.shape[0]), mask_bool


class InverseFoldingModel(nn.Module):
    # D3PM multinomial diffusion (Austin et al., 2102.05379) over amino-acid identity,
    # cosine schedule shifted so alphabar_T = 0 (diffuser.py:set_schedule), T = 150,
    # K = 20 categories. The denoiser predicts x0; training optimises the variational
    # bound; inference runs the reverse chain from a uniform categorical prior.
    T = 150
    K = NUM_AA  # 20
    # Reverse diffusion validation averages four 150-step trajectories.  The reference
    # arm validates checkpoints every ten epochs; the fixed scaffold still validates the
    # final epoch, so checkpoint selection remains recovery-based without paying that
    # full ensemble cost on every epoch.
    validate_every = 10

    def __init__(self, hidden_dim=128, num_encoder_layers=10, k_neighbors=30,
                 dropout=0.1, num_rbf=16):
        super().__init__()
        self.encoder = StructureEncoder(hidden_dim=hidden_dim, num_layers=num_encoder_layers,
                                        k_neighbors=k_neighbors, dropout=dropout, num_rbf=num_rbf)
        # diffusion node pathway (mod_pifold.py:96-110,355-361)
        self.diffusion_features = nn.Linear(self.K + 1, hidden_dim, bias=True)   # [t/T, onehot(20)]
        self.norm_diffusion_features = nn.BatchNorm1d(hidden_dim)
        self.W_v_diff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=True), nn.LeakyReLU(), nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim, bias=True), nn.LeakyReLU(), nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim, bias=True))
        self.combine_features = nn.Linear(hidden_dim * 2, hidden_dim, bias=True)
        self.readout = nn.Linear(hidden_dim + self.K + 1, self.K)                # MLPDecoder(hidden+21)
        self._register_schedule()
        for name, p in self.named_parameters():
            if name.endswith('virtual_atoms'):
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    # ---- D3PM schedule (diffuser.py:set_schedule), stored as buffers ----
    def _register_schedule(self):
        T = self.T
        s = 8e-3
        t = torch.linspace(0, 1, T + 1)
        f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        f = f.clone(); f[T] = 0
        alphabar = f / f[0]
        alpha = alphabar[1:] / alphabar[:-1]
        alpha = torch.cat([alphabar[0:1], alpha])
        beta = 1 - alpha
        self.register_buffer('_alpha', alpha.float())
        self.register_buffer('_alphabar', alphabar.float())

    def _log_add_exp(self, a, b):
        m = torch.max(a, b)
        return m + torch.log(torch.exp(a - m) + torch.exp(b - m))

    def _log_1_min_a(self, a):
        return torch.log(1 - a.exp() + 1e-30)

    def _q_pred(self, log_x0, t_node):               # CategoricalBaseDiffuser.q_pred
        la = self._alphabar[t_node].clamp(min=1e-30).log().unsqueeze(-1)
        l1 = self._log_1_min_a(la)
        return self._log_add_exp(log_x0 + la, l1 - math.log(self.K))

    def _q_pred_one(self, log_x_t, t_node):          # q_pred_one_timestep
        la = self._alpha[t_node].clamp(min=1e-30).log().unsqueeze(-1)
        l1 = self._log_1_min_a(la)
        return self._log_add_exp(log_x_t + la, l1 - math.log(self.K))

    def _q_posterior(self, log_x0, log_x_t, t_node):  # q_posterior
        tm1 = (t_node - 1).clamp(min=0)
        log_xtmin = self._q_pred(log_x0, tm1)
        tb = t_node.view(-1, 1).expand_as(log_x0)
        log_xtmin = torch.where(tb == 0, log_x0, log_xtmin)
        un = log_xtmin + self._q_pred_one(log_x_t, t_node)
        return un - torch.logsumexp(un, dim=1, keepdim=True)

    def _p_pred(self, t_node, f_t, eps_pred):         # p_pred (eps_pred = x0 PROBABILITIES, as upstream)
        log_x_recon = F.log_softmax(eps_pred, dim=1)
        return self._q_posterior(log_x_recon, f_t.clamp(min=1e-30).log(), t_node).exp()

    def _log_sample_categorical(self, logits):        # log_sample_categorical
        u = torch.rand_like(logits)
        g = -torch.log(-torch.log(u + 1e-30) + 1e-30)
        return F.one_hot((g + logits).argmax(dim=1), self.K).float()

    def _noise(self, t_node, f0_onehot):              # noise_features
        return self._log_sample_categorical(self._q_pred(f0_onehot.clamp(min=1e-30).log(), t_node))

    def _denoiser(self, h_V_geo, h_E, edge_idx, batch_id, n_graphs, h_diff):
        hd = self.W_v_diff(self.norm_diffusion_features(self.diffusion_features(h_diff)))
        hd = self.norm_diffusion_features(hd)        # applied twice, as upstream (mod_pifold.py:359-360)
        h_V = self.combine_features(torch.cat([hd, h_V_geo], dim=1))
        h_V = self.encoder.run_gnn(h_V, h_E, edge_idx, batch_id, n_graphs)
        logits = self.readout(torch.cat([h_V, h_diff], dim=1))
        return logits

    def training_loss(self, X, S, mask):
        # Pack valid residues to the front before featurizing, exactly as forward() does before
        # _reverse: the flattened-graph featurizer builds edge indices in PACKED-node space
        # (shift + E_idx), so a protein with missing-coordinate residues (chain breaks, mask=0
        # scattered) otherwise yields edge indices past the node count -> CUDA device-side assert.
        # S is reordered with X/mask so S_flat aligns with the packed nodes; the loss is a sum
        # over nodes, so no un-permute is needed.
        order = torch.sort((1 - mask), dim=1, stable=True).indices
        X = torch.gather(X, 1, order[..., None, None].expand(-1, -1, X.shape[2], X.shape[3]))
        S = torch.gather(S, 1, order)
        mask = torch.gather(mask, 1, order)
        h_V_geo, h_E, edge_idx, batch_id, mask_bool = self.encoder.embed(X, mask)
        N = h_V_geo.shape[0]
        n_graphs = X.shape[0]
        S_flat = S[mask_bool]
        f0 = F.one_hot(S_flat.long(), self.K).float()
        # sample t per graph (1..T), broadcast to nodes (categorical_diffuser.noise_batch)
        t_g = torch.randint(1, self.T + 1, (n_graphs,), device=X.device)
        t_node = t_g[batch_id]
        f_t = self._noise(t_node, f0)
        h_diff = torch.cat([t_node.float().unsqueeze(-1) / self.T, f_t], dim=1)
        logits = self._denoiser(h_V_geo, h_E, edge_idx, batch_id, n_graphs, h_diff)
        features_pred = F.log_softmax(logits, dim=1).exp()        # x0 probabilities (as upstream)
        # ---- variational loss (compute_losses) ----
        log_x0 = f0.clamp(min=1e-30).log()
        log_true = self._q_posterior(log_x0, f_t.clamp(min=1e-30).log(), t_node).exp()
        log_model = self._p_pred(t_node, f_t, features_pred)
        kl = (log_true * (log_true.clamp(min=1e-30).log() - log_model.clamp(min=1e-30).log())).sum(dim=1)
        decoder_nll = -(log_x0.exp() * log_model.clamp(min=1e-30).log()).sum(dim=1)
        is0 = (t_node == 0).float()
        kl = is0 * decoder_nll + (1 - is0) * kl
        # kl_prior (constant in params, kept for faithfulness)
        ones = torch.full_like(t_node, self.T - 1)
        log_qxT = self._q_pred(log_x0, ones)
        log_half = -math.log(self.K) * torch.ones_like(log_qxT)
        kl_prior = (log_qxT.exp() * (log_qxT - log_half)).sum(dim=1)
        pt = torch.ones_like(t_node).float() / self.T
        loss = kl / pt + kl_prior
        loss = loss.sum() / (math.log(2) * loss.numel())
        return loss

    @torch.no_grad()
    def _reverse(self, X, mask):
        h_V_geo, h_E, edge_idx, batch_id, mask_bool = self.encoder.embed(X, mask)
        N = h_V_geo.shape[0]
        n_graphs = X.shape[0]
        # init: uniform categorical (init_sample_batch)
        f_t = self._log_sample_categorical(torch.zeros(N, self.K, device=X.device))
        last_logits = None
        for t in range(self.T, 0, -1):
            t_node = torch.full((N,), t, device=X.device, dtype=torch.long)
            h_diff = torch.cat([t_node.float().unsqueeze(-1) / self.T, f_t], dim=1)
            logits = self._denoiser(h_V_geo, h_E, edge_idx, batch_id, n_graphs, h_diff)
            last_logits = logits
            features_pred = F.log_softmax(logits, dim=1).exp()
            probs = self._p_pred(t_node, f_t, features_pred)      # posterior p(x_{t-1}|x_t)
            f_t = self._log_sample_categorical(probs.clamp(min=1e-30).log())
        # final x0 log-probabilities from the last denoiser call (meaningful as a distribution)
        return F.log_softmax(last_logits, dim=1), mask_bool

    def forward(self, X, mask):
        # one-shot inference: drop residues without coordinates and pack to the front
        # (reference featurizer), run the reverse chain on the structure only, scatter back.
        order = torch.sort((1 - mask), dim=1, stable=True).indices
        Xc = torch.gather(X, 1, order[..., None, None].expand(-1, -1, X.shape[2], X.shape[3]))
        mc = torch.gather(mask, 1, order)
        # RL-DIF samples several sequences per backbone and reports recovery averaged over
        # them (configs/config.yaml num_samples=4; result_file_analysis/process_test.py:47-72
        # means over the 4 samples per `name`). Match that protocol here by averaging the
        # per-residue probabilities over NUM_SAMPLES independent reverse trajectories, so the
        # single scored distribution is the ensemble mean rather than one noisy trajectory.
        NUM_SAMPLES = 4
        prob = None
        for _ in range(NUM_SAMPLES):
            lp_s, mask_bool = self._reverse(Xc, mc)
            prob = lp_s.exp() if prob is None else prob + lp_s.exp()
        lp_flat = (prob / NUM_SAMPLES).clamp(min=1e-30).log()
        outc = torch.full(tuple(mask.shape) + (self.K,), -float(np.log(self.K)),
                          dtype=lp_flat.dtype, device=lp_flat.device)
        outc[mask_bool] = lp_flat
        out = torch.empty_like(outc)
        out.scatter_(1, order[..., None].expand_as(outc), outc)
        return out
"""

_CONFIG_OVERRIDE_CONTENT = """\
    CONFIG_OVERRIDES = {'num_encoder_layers': 10, 'batch_size': 16}
"""

# Ops are applied in order. Perform the late-file CONFIG_OVERRIDES replace
# first so the early editable block [86, 238] keeps its original line numbers.
OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 403,
        "end_line": 403,
        "content": _CONFIG_OVERRIDE_CONTENT,
    },
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 86,
        "end_line": 238,
        "content": _CONTENT,
    },
]
