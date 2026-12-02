"""GVP baseline for ai4bio-protein-inverse-folding.

Reference:,
           modules/gvp_module.py, datasets/featurizer.py (featurize_GVP)
Paper: Jing et al., "Learning from Protein Structure with Geometric Vector Perceptrons" (ICLR 2021)

Encoder = the reference GVP-GNN (file:line references in the code): node features
(6 dihedral scalars; forward, backward and side-chain unit vectors), edge features
(16 RBF + 16 positional scalars; CA->CA unit vector), 30 nearest neighbours without
self loops, W_v / W_e GVP + vector-RMS LayerNorm, 3 GVPConvLayers with 3 message
GVPs (vector nonlinearity sigmoid(|v|), no vector gate), mean aggregation,
feed-forward hidden (400, 32), vector-channel dropout 0.1; node (100, 16), edge (32, 1).
Head: W_out = GVP(node_h -> (20, 0)) on the encoder embeddings (the reference's
3 autoregressive decoder layers need the native sequence, which the task
interface does not give the model).
"""

_FILE = "ProteinInvBench/custom_invfold.py"

_CONTENT = """\
# =====================================================================
# EDITABLE SECTION START — GVP baseline
# =====================================================================
# GVP-GNN (Jing et al., ICLR 2021) as ProteinInvBench implements it: features
# datasets/featurizer.py:171-275 featurize_GVP (node_s = 6 dihedral cos/sin, node_v =
# [forward, backward CA directions, imputed side-chain direction], edge_s = 16 CA-distance
# RBFs + 16 sinusoidal relative positions, edge_v = unit CA->CA vector; 30 nearest
# neighbours, no self loop) layers modules/gvp_module.py: GVP :19-66 (vector nonlinearity
# sigmoid(|v|), no vector gate), GVPConv :115-176 (3 message GVPs, mean aggregation),
# LayerNorm :240-257 (vectors scaled by their RMS norm), Dropout :210-238 (whole vector
# channels), GVPConvLayer :263-330 (feed-forward hidden (4s, 2v)) model
# models/gvp_model.py:37-67 (node (100, 16), edge (32, 1), 3 encoder layers, W_v / W_e =
# GVP + LayerNorm, W_out = GVP(node_h -> (20, 0))) The reference decodes autoregressively
# (3 more GVPConvLayers fed the native sequence); the task gives the model no sequence, so
# W_out reads the encoder embeddings directly (one-shot), like every arm here.
#
#
#

import math
import numpy as np


def _gvp_norm(x, axis=-1, keepdims=False, eps=1e-8, sqrt=True):
    out = torch.clamp(torch.sum(torch.square(x), axis, keepdims), min=eps)
    return torch.sqrt(out) if sqrt else out


def _gvp_normalize(t, dim=-1):
    return torch.nan_to_num(torch.div(t, torch.norm(t, dim=dim, keepdim=True)))


def _gvp_gather(x, E_idx):
    # x: (B, L, *feat) -> (B, L, K, *feat) at the neighbour indices
    B, L, K = E_idx.shape
    flat = E_idx.reshape(B, L * K)
    feat = x.shape[2:]
    idx = flat.view(B, L * K, *([1] * len(feat))).expand(B, L * K, *feat)
    return torch.gather(x, 1, idx).view(B, L, K, *feat)


class GVP(nn.Module):
    def __init__(self, in_dims, out_dims, h_dim=None, activations=(F.relu, torch.sigmoid)):
        super().__init__()
        self.si, self.vi = in_dims
        self.so, self.vo = out_dims
        self.scalar_act, self.vector_act = activations
        if self.vi:
            self.h_dim = h_dim or max(self.vi, self.vo)
            self.wh = nn.Linear(self.vi, self.h_dim, bias=False)
            self.ws = nn.Linear(self.h_dim + self.si, self.so)
            if self.vo:
                self.wv = nn.Linear(self.h_dim, self.vo, bias=False)
        else:
            self.ws = nn.Linear(self.si, self.so)

    def forward(self, s, v):
        if self.vi:
            vh = self.wh(v.transpose(-1, -2))                 # (..., 3, h)
            s = self.ws(torch.cat([s, _gvp_norm(vh, axis=-2)], -1))
            if self.vo:
                v = self.wv(vh).transpose(-1, -2)             # (..., vo, 3)
                if self.vector_act:
                    v = v * self.vector_act(_gvp_norm(v, axis=-1, keepdims=True))
        else:
            s = self.ws(s)
            if self.vo:
                v = torch.zeros(*s.shape[:-1], self.vo, 3, device=s.device, dtype=s.dtype)
        if self.scalar_act:
            s = self.scalar_act(s)
        return s, (v if self.vo else None)


class GVPLayerNorm(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.s, self.v = dims
        self.scalar_norm = nn.LayerNorm(self.s)

    def forward(self, s, v):
        if not self.v:
            return self.scalar_norm(s), v
        vn = _gvp_norm(v, axis=-1, keepdims=True, sqrt=False)
        vn = torch.sqrt(torch.mean(vn, dim=-2, keepdim=True))
        return self.scalar_norm(s), v / vn


class GVPDropout(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p
        self.sdrop = nn.Dropout(p)

    def forward(self, s, v):
        if self.training and v is not None and self.p > 0:
            keep = torch.bernoulli((1 - self.p) * torch.ones(v.shape[:-1], device=v.device)).unsqueeze(-1)
            v = keep * v / (1 - self.p)
        return self.sdrop(s), v


class GVPConvLayer(nn.Module):
    def __init__(self, node_dims, edge_dims, drop_rate=0.1):
        super().__init__()
        si, vi = node_dims
        se, ve = edge_dims
        self.message = nn.ModuleList([
            GVP((2 * si + se, 2 * vi + ve), node_dims),
            GVP(node_dims, node_dims),
            GVP(node_dims, node_dims, activations=(None, None)),
        ])
        hid = (4 * si, 2 * vi)
        self.ff = nn.ModuleList([GVP(node_dims, hid), GVP(hid, node_dims, activations=(None, None))])
        self.norm = nn.ModuleList([GVPLayerNorm(node_dims) for _ in range(2)])
        self.drop = nn.ModuleList([GVPDropout(drop_rate) for _ in range(2)])

    def forward(self, s, v, e_s, e_v, E_idx, mask_attend):
        K = E_idx.shape[2]
        s_j, v_j = _gvp_gather(s, E_idx), _gvp_gather(v, E_idx)
        s_i = s.unsqueeze(2).expand(-1, -1, K, -1)
        v_i = v.unsqueeze(2).expand(-1, -1, K, -1, -1)
        ms = torch.cat([s_j, e_s, s_i], -1)                 # tuple_cat((s_j,v_j), edge, (s_i,v_i))
        mv = torch.cat([v_j, e_v, v_i], -2)
        for g in self.message:
            ms, mv = g(ms, mv)
        w = mask_attend.unsqueeze(-1)
        n = w.sum(dim=2).clamp(min=1)                       # mean over incoming messages
        dh_s = (ms * w).sum(2) / n
        dh_v = (mv * w.unsqueeze(-1)).sum(2) / n.unsqueeze(-1)
        ds, dv = self.drop[0](dh_s, dh_v)
        s, v = self.norm[0](s + ds, v + dv)
        fs, fv = s, v
        for g in self.ff:
            fs, fv = g(fs, fv)
        ds, dv = self.drop[1](fs, fv)
        return self.norm[1](s + ds, v + dv)


def _gvp_features(X, mask, top_k):
    B, L = X.shape[0], X.shape[1]
    X_ca = X[:, :, 1, :]
    # 30 nearest CA neighbours, no self loop (torch_cluster.knn_graph default)
    m2 = mask.unsqueeze(1) * mask.unsqueeze(2)
    D = torch.sqrt(((X_ca.unsqueeze(1) - X_ca.unsqueeze(2)) ** 2).sum(-1) + 1e-6)
    D = D + (1 - m2) * 1e6 + torch.eye(L, device=X.device).unsqueeze(0) * 1e6
    k = min(top_k, max(L - 1, 1))
    D_nb, E_idx = torch.topk(D, k, dim=-1, largest=False)
    mask_attend = mask.unsqueeze(-1) * _gvp_gather(mask.unsqueeze(-1), E_idx).squeeze(-1)
    mask_attend = mask_attend * (D_nb < 1e5).float()
    # node scalars: dihedrals (featurizer.py:231-257)
    Xb = X[:, :, :3, :].reshape(B, 3 * L, 3)
    U = _gvp_normalize(Xb[:, 1:] - Xb[:, :-1], dim=-1)
    u_2, u_1, u_0 = U[:, :-2], U[:, 1:-1], U[:, 2:]
    n_2 = _gvp_normalize(torch.cross(u_2, u_1, dim=-1), dim=-1)
    n_1 = _gvp_normalize(torch.cross(u_1, u_0, dim=-1), dim=-1)
    cosD = torch.clamp((n_2 * n_1).sum(-1), -1 + 1e-7, 1 - 1e-7)
    Dh = torch.sign((u_2 * n_1).sum(-1)) * torch.acos(cosD)
    Dh = F.pad(Dh, [1, 2]).reshape(B, L, 3)
    node_s = torch.cat([torch.cos(Dh), torch.sin(Dh)], -1)
    # node vectors: forward, backward, side chain (featurizer.py:261-275)
    fwd = F.pad(_gvp_normalize(X_ca[:, 1:] - X_ca[:, :-1]), [0, 0, 0, 1])
    bwd = F.pad(_gvp_normalize(X_ca[:, :-1] - X_ca[:, 1:]), [0, 0, 1, 0])
    n, origin, c = X[:, :, 0], X[:, :, 1], X[:, :, 2]
    c, n = _gvp_normalize(c - origin), _gvp_normalize(n - origin)
    bis = _gvp_normalize(c + n)
    perp = _gvp_normalize(torch.cross(c, n, dim=-1))
    sc = -bis * math.sqrt(1 / 3) - perp * math.sqrt(2 / 3)
    node_v = torch.stack([fwd, bwd, sc], dim=-2)
    # edges: RBF(|CA_j - CA_i|) + sinusoidal(j - i), unit(CA_j - CA_i)
    E_vec = _gvp_gather(X_ca, E_idx) - X_ca.unsqueeze(2)
    mu = torch.linspace(0., 20., 16, device=X.device)
    rbf = torch.exp(-((E_vec.norm(dim=-1).unsqueeze(-1) - mu) / (20. / 16)) ** 2)
    d = (E_idx - torch.arange(L, device=X.device).view(1, L, 1)).float()
    freq = torch.exp(torch.arange(0, 16, 2, dtype=torch.float32, device=X.device) * -(np.log(10000.0) / 16))
    ang = d.unsqueeze(-1) * freq
    edge_s = torch.cat([rbf, torch.cos(ang), torch.sin(ang)], -1)
    edge_v = _gvp_normalize(E_vec).unsqueeze(-2)
    return (torch.nan_to_num(node_s), torch.nan_to_num(node_v), torch.nan_to_num(edge_s),
            torch.nan_to_num(edge_v), E_idx, mask_attend)


class StructureEncoder(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=3, k_neighbors=30, dropout=0.1, num_rbf=16):
        super().__init__()
        self.top_k = k_neighbors
        node_in, node_h = (6, 3), (100, 16)
        edge_in, edge_h = (32, 1), (32, 1)
        self.node_h = node_h
        self.W_v = GVP(node_in, node_h, activations=(None, None))
        self.W_v_norm = GVPLayerNorm(node_h)
        self.W_e = GVP(edge_in, edge_h, activations=(None, None))
        self.W_e_norm = GVPLayerNorm(edge_h)
        self.layers = nn.ModuleList([GVPConvLayer(node_h, edge_h, drop_rate=dropout)
                                     for _ in range(num_layers)])

    def forward(self, X, mask):
        node_s, node_v, edge_s, edge_v, E_idx, mask_attend = _gvp_features(X, mask, self.top_k)
        s, v = self.W_v_norm(*self.W_v(node_s, node_v))
        e_s, e_v = self.W_e_norm(*self.W_e(edge_s, edge_v))
        for layer in self.layers:
            s, v = layer(s, v, e_s, e_v, E_idx, mask_attend)
        return s, v


class InverseFoldingModel(nn.Module):
    def __init__(self, hidden_dim=128, num_encoder_layers=3, k_neighbors=30,
                 dropout=0.1, num_rbf=16):
        super().__init__()
        self.encoder = StructureEncoder(hidden_dim=hidden_dim, num_layers=num_encoder_layers,
                                        k_neighbors=k_neighbors, dropout=dropout, num_rbf=num_rbf)
        self.W_out = GVP(self.encoder.node_h, (NUM_AA, 0), activations=(None, None))

    def forward(self, X, mask):
        s, v = self.encoder(X, mask)
        logits, _ = self.W_out(s, v)
        return F.log_softmax(logits, dim=-1)
"""

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 86,
        "end_line": 238,
        "content": _CONTENT,
    },
]
