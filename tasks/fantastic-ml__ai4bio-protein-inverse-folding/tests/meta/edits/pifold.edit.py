"""PiFold baseline for ai4bio-protein-inverse-folding.

Reference:
           (+ modules/pifold_module.py, tools/design_utils.py, models/configs/PiFold.yaml)
Paper: Gao et al., "PiFold: Toward effective and efficient protein inverse folding" (ICLR 2023)

A line-for-line port of ProteinInvBench's PiFold (file:line references in the code):
- node features (213): intra-residue RBF distances of 6 backbone pairs + 6 virtual-atom
  pairs, 12 dihedral/bond-angle cos/sin, 9 local-frame directions;
- edge features (448): RBF distances of 16 backbone atom pairs + 9 virtual-atom pairs
  over the 30 nearest CA neighbours, 4 quaternion angles, 12 local-frame directions,
  16 sinusoidal relative-position and 16 same-chain embeddings;
- 3 learnable virtual atoms initialised at the reference's prior matrix;
- node/edge embedding + BatchNorm, the W_v MLP, then 10 GeneralGNN layers
  (AttMLP neighbour attention with MLP value/bias nets, EdgeMLP edge updates,
  node-context sigmoid gating), hidden 128, dropout 0.1;
- one linear readout (MLPDecoder), non-autoregressive, like the paper.
The flattened-graph layout of the reference is kept (BatchNorm and the per-protein
softmax/context see only valid residues and edges). Batch 8 and 10 layers via
CONFIG_OVERRIDES are the paper's values (Sec. 4.1).
"""

_FILE = "ProteinInvBench/custom_invfold.py"

_CONTENT = """\
# =====================================================================
# EDITABLE SECTION START — PiFold baseline
# =====================================================================
# PiFold (Gao et al., ICLR 2023), ported from the ProteinInvBench implementation: features
# models/pifold_model.py:179-311 (_get_features) + tools/design_utils.py (_dihedrals
# :39-60, _rbf :90-97, _get_rbf :100-109, _orientations_coarse_gl_tuple :149-191), config
# models/configs/PiFold.yaml embedding models/pifold_model.py:95-115 (node/edge embedding,
# BatchNorm, W_v MLP, W_e) encoder modules/pifold_module.py:490-557 GeneralGNN
# (NeighborAttention :235-278, EdgeMLP :386-406, Context node gating :432-488), 10 layers,
# hidden 128 readout modules/pifold_module.py:785-804 MLPDecoder (one linear readout) The
# graph is flattened over valid residues exactly as upstream (masked_select), so BatchNorm
# and the per-protein softmax / context see the same sets of nodes and edges.
#
#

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
    # GeneralGNN(node_net='AttMLP', edge_net='EdgeMLP', node_context=1, edge_context=0)
    def __init__(self, num_hidden, num_in, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.ModuleList([nn.BatchNorm1d(num_hidden) for _ in range(2)])
        self.attention = PiFoldNeighborAttention(num_hidden, num_in, num_heads=4)
        self.edge_update = PiFoldEdgeMLP(num_hidden, num_in, dropout=0.1)
        self.dense = nn.Sequential(nn.Linear(num_hidden, num_hidden * 4), nn.ReLU(),
                                   nn.Linear(num_hidden * 4, num_hidden))
        self.V_MLP_g = nn.Sequential(nn.Linear(num_hidden, num_hidden), nn.ReLU(),
                                     nn.Linear(num_hidden, num_hidden), nn.ReLU(),
                                     nn.Linear(num_hidden, num_hidden), nn.Sigmoid())

    def forward(self, h_V, h_E, src_idx, dst_idx, batch_id, n_graphs):
        dh = self.attention(h_V, torch.cat([h_E, h_V[dst_idx]], dim=-1), src_idx)
        h_V = self.norm[0](h_V + self.dropout(dh))
        h_V = self.norm[1](h_V + self.dropout(self.dense(h_V)))
        h_E = self.edge_update(h_V, h_E, src_idx, dst_idx)
        c_V = _pf_scatter_mean(h_V, batch_id, n_graphs)
        h_V = h_V * self.V_MLP_g(c_V[batch_id])
        return h_V, h_E


_PF_NODE_PAIRS = ['Ca-N', 'Ca-C', 'Ca-O', 'N-C', 'N-O', 'O-C']
_PF_EDGE_PAIRS = ['Ca-Ca', 'Ca-C', 'C-Ca', 'Ca-N', 'N-Ca', 'Ca-O', 'O-Ca', 'C-C',
                  'C-N', 'N-C', 'C-O', 'O-C', 'N-N', 'N-O', 'O-N', 'O-O']


class StructureEncoder(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=10, k_neighbors=30, dropout=0.1, num_rbf=16):
        super().__init__()
        self.top_k, self.num_rbf = k_neighbors, num_rbf
        prior = [[-0.58273431, 0.56802827, -0.54067466],
                 [0.0, 0.83867057, -0.54463904],
                 [0.01984028, -0.78380804, -0.54183614]]
        self.virtual_atoms = nn.Parameter(torch.tensor(prior, dtype=torch.float32))
        nv = 3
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
        self.layers = nn.ModuleList([PiFoldGNNLayer(hidden_dim, hidden_dim * 2, dropout)
                                     for _ in range(num_layers)])
        for name, p in self.named_parameters():
            if name != 'virtual_atoms' and p.dim() > 1:
                nn.init.xavier_uniform_(p)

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
        edge_idx = torch.stack((dst, src), dim=0).long()     # [center, neighbour], as upstream
        pos = _pf_sin_embed(edge_idx[0] - edge_idx[1], 16)
        chain = _pf_sin_embed(torch.ones_like(edge_idx[0]), 16)   # single chain: same-chain flag = 1
        h_E = torch.cat([h_E, pos, chain], dim=-1)
        batch_id = mask_bool.nonzero()[:, 0]
        return h_V, h_E, edge_idx, batch_id, mask_bool

    def forward(self, X, mask):
        h_V, h_E, edge_idx, batch_id, mask_bool = self._features(X, mask)
        h_V = self.W_v(self.norm_nodes(self.node_embedding(h_V)))
        h_E = self.W_e(self.norm_edges(self.edge_embedding(h_E)))
        src_idx, dst_idx = edge_idx[0], edge_idx[1]
        for layer in self.layers:
            h_V, h_E = layer(h_V, h_E, src_idx, dst_idx, batch_id, X.shape[0])
        return h_V, mask_bool


class InverseFoldingModel(nn.Module):
    def __init__(self, hidden_dim=128, num_encoder_layers=10, k_neighbors=30,
                 dropout=0.1, num_rbf=16):
        super().__init__()
        self.encoder = StructureEncoder(hidden_dim=hidden_dim, num_layers=num_encoder_layers,
                                        k_neighbors=k_neighbors, dropout=dropout, num_rbf=num_rbf)
        self.readout = nn.Linear(hidden_dim, NUM_AA)
        nn.init.xavier_uniform_(self.readout.weight)

    def forward(self, X, mask):
        # The reference featurizer drops residues without coordinates and packs the
        # rest to the front (datasets/featurizer.py:139-151); do the same, then put
        # the log-probs back at the original positions (dropped ones: uniform).
        order = torch.sort((1 - mask), dim=1, stable=True).indices
        Xc = torch.gather(X, 1, order[..., None, None].expand(-1, -1, X.shape[2], X.shape[3]))
        mc = torch.gather(mask, 1, order)
        h_flat, mask_bool = self.encoder(Xc, mc)
        lp_flat = F.log_softmax(self.readout(h_flat), dim=-1)
        outc = torch.full(tuple(mask.shape) + (NUM_AA,), -float(np.log(NUM_AA)),
                          dtype=lp_flat.dtype, device=lp_flat.device)
        outc[mask_bool] = lp_flat
        out = torch.empty_like(outc)
        out.scatter_(1, order[..., None].expand_as(outc), outc)
        return out
"""

_CONFIG_OVERRIDE_CONTENT = """\
    CONFIG_OVERRIDES = {'num_encoder_layers': 10, 'batch_size': 8}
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
