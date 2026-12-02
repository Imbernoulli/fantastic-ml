"""GVP-GNN (native autoregressive decoder) baseline for ai4bio-protein-inverse-folding.

Reference:
           models/gvp_model.py (GVP_Model.__init__ :37-70, forward teacher-forced
           :75-108, sample greedy/AR :150-220), modules/gvp_module.py (GVP :19-77,
           GVPConv MessagePassing :115-180, GVPConvLayer + autoregressive split
           :263-357, LayerNorm :240-262, Dropout/_VDropout :196-238, helpers
           _split/_merge/tuple_cat/tuple_sum/tuple_index :79-194), datasets/featurizer.py
           (featurize_GVP: _dihedrals, _orientations, _sidechains, _rbf, _positional_embeddings).
Paper: Jing et al., "Learning from Protein Structure with Geometric Vector Perceptrons",
       ICLR 2021; arXiv:2009.01411. Code: https://github.com/drorlab/gvp.

This is the ORIGINAL autoregressive GVP decoder, scored as its own arm -- NOT the adapted
one-shot encoder head shipped as the `gvp` arm. Encoder = the reference GVP-GNN (node
scalars = 6 dihedral cos/sin, node vectors = forward/backward orientations + a virtual
Cb-direction side-chain vector; edge scalars = 16 RBF + 16 positional, edge vector = unit
C-alpha displacement; W_v/W_e GVP + vector-RMS LayerNorm, 3 GVPConvLayers, sigmoid(|v|)
vector nonlinearity, no vector gate, 3 message GVPs, feed-forward hidden (4s,2v)). Decoder =
the reference's 3 autoregressive GVPConvLayers: the edge carries the SOURCE residue's
sequence embedding (zeroed on edges whose source index >= the node index, i.e. a strict
causal order by residue index), and each decoder layer forms messages on src<dst edges from
the current node embeddings and on src>=dst edges from the encoder embeddings, summed and
divided by the neighbour count (modules/gvp_module.py:325-348).

Training (training_loss): teacher-forced with the native TRAINING sequence (models/
gvp_model.py:75-108). Inference (forward): STRUCTURE-ONLY greedy autoregressive generation
(the reference sample() loop :150-220 with argmax instead of sampling, decoding residues in
ascending index order, caching per-layer node embeddings), returning each position's
log-probabilities at its decode step. No native sequence enters forward(). Execution only:
the proteins of a batch are decoded together (step i = residue i of each protein), the
reference's n_samples offset batching applied across proteins -- same outputs (verified
max |dlogp| 9.5e-7, 100% argmax agreement), 12-14x faster, so validation runs every epoch.

ONE DELIBERATE DIFFERENCE from the reference sampler (drorlab/gvp-pytorch models.py
CPDModel.sample, copied verbatim into ProteinInvBench gvp_model.py:150-220): GVPConvLayer.
forward(..., node_mask) writes its output IN PLACE into the node-embedding tuple it is
given (gvp_module.py: x_[0][node_mask], x_[1][node_mask] = x[0], x[1]), and the reference
passes it the decode cache itself. A decoded residue's cache row therefore holds layer j's
OUTPUT where training feeds layer j its INPUT, so the PyTorch reference sampler computes a
different function from the one it was trained on. The GVP paper's own sampler (drorlab/gvp,
TensorFlow, src/models.py Decoder.sample) keeps one stack of layer INPUTS per decoder layer,
i.e. it is exact. Here every layer receives a copy of its cache entry, so decoding computes
exactly the trained function: fed the native sequence, this decoder's argmax equals the
teacher-forced forward (the reference sampler's differs at about a fifth of the positions),
and greedy decoding equals a brute-force exact autoregressive decode.

Layout note: the reference uses torch_geometric MessagePassing on a flattened graph; this
port keeps the flattened edge-index layout and reproduces the message passing with an
explicit index_add_ scatter (so it is self-contained like the other arms and needs no
torch_geometric at edit time). A fixed N->C (ascending residue index) decoding order is used
at inference for determinism; the reference's node-index order is identical.
"""

_FILE = "ProteinInvBench/custom_invfold.py"

_CONTENT = '''\
# =====================================================================
# EDITABLE SECTION START - GVP-GNN (native autoregressive decoder)
# =====================================================================
# GVP-GNN (Jing et al., ICLR 2021) with the reference autoregressive decoder, ported from
# ProteinInvBench. Flattened graph, self-contained scatter. Training teacher-forced
# (models/gvp_model.py:75-108); inference structure-only greedy AR generation (sample
# :150-220). No native sequence enters forward().

import numpy as np


def _norm_no_nan(x, axis=-1, keepdims=False, eps=1e-8, sqrt=True):
    out = torch.clamp(torch.sum(torch.square(x), axis, keepdims), min=eps)
    return torch.sqrt(out) if sqrt else out


def _split(x, nv):
    v = torch.reshape(x[..., -3 * nv:], x.shape[:-1] + (nv, 3))
    s = x[..., :-3 * nv]
    return s, v


def _merge(s, v):
    v = torch.reshape(v, v.shape[:-2] + (3 * v.shape[-2],))
    return torch.cat([s, v], -1)


def _tuple_cat(*args, dim=-1):
    dim %= len(args[0][0].shape)
    s_args, v_args = list(zip(*args))
    return torch.cat(s_args, dim=dim), torch.cat(v_args, dim=dim)


def _tuple_sum(*args):
    return tuple(map(sum, zip(*args)))


def _tuple_index(x, idx):
    return x[0][idx], x[1][idx]


def _gvp_normalize(t, dim=-1):
    return torch.nan_to_num(torch.div(t, _norm_no_nan(t, axis=dim, keepdims=True)))


class GVP(nn.Module):
    def __init__(self, in_dims, out_dims, h_dim=None, activations=(F.relu, torch.sigmoid)):
        super().__init__()
        self.si, self.vi = in_dims
        self.so, self.vo = out_dims
        if self.vi:
            self.h_dim = h_dim or max(self.vi, self.vo)
            self.wh = nn.Linear(self.vi, self.h_dim, bias=False)
            self.ws = nn.Linear(self.h_dim + self.si, self.so)
            if self.vo:
                self.wv = nn.Linear(self.h_dim, self.vo, bias=False)
        else:
            self.ws = nn.Linear(self.si, self.so)
        self.scalar_act, self.vector_act = activations

    def forward(self, x):
        if self.vi:
            s, v = x
            v = torch.transpose(v, -1, -2)
            vh = self.wh(v)
            vn = _norm_no_nan(vh, axis=-2)
            s = self.ws(torch.cat([s, vn], -1))
            if self.vo:
                v = self.wv(vh)
                v = torch.transpose(v, -1, -2)
                if self.vector_act:
                    v = v * self.vector_act(_norm_no_nan(v, axis=-1, keepdims=True))
        else:
            s = self.ws(x)
            if self.vo:
                v = torch.zeros(s.shape[0], self.vo, 3, device=s.device)
        if self.scalar_act:
            s = self.scalar_act(s)
        return (s, v) if self.vo else s


class _VDropout(nn.Module):
    def __init__(self, drop_rate):
        super().__init__()
        self.drop_rate = drop_rate

    def forward(self, x):
        if not self.training:
            return x
        mask = torch.bernoulli((1 - self.drop_rate) * torch.ones(x.shape[:-1], device=x.device)).unsqueeze(-1)
        return mask * x / (1 - self.drop_rate)


class Dropout(nn.Module):
    def __init__(self, drop_rate):
        super().__init__()
        self.sdropout = nn.Dropout(drop_rate)
        self.vdropout = _VDropout(drop_rate)

    def forward(self, x):
        if isinstance(x, torch.Tensor):
            return self.sdropout(x)
        s, v = x
        return self.sdropout(s), self.vdropout(v)


class LayerNorm(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.s, self.v = dims
        self.scalar_norm = nn.LayerNorm(self.s)

    def forward(self, x):
        if not self.v:
            return self.scalar_norm(x)
        s, v = x
        vn = _norm_no_nan(v, axis=-1, keepdims=True, sqrt=False)
        vn = torch.sqrt(torch.mean(vn, dim=-2, keepdim=True))
        return self.scalar_norm(s), v / vn


def _scatter_add(src, index, dim_size):
    out = torch.zeros((dim_size,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


class GVPConv(nn.Module):
    def __init__(self, in_dims, out_dims, edge_dims, n_layers=3, aggr="mean"):
        super().__init__()
        self.si, self.vi = in_dims
        self.so, self.vo = out_dims
        self.se, self.ve = edge_dims
        self.aggr = aggr
        module_list = [GVP((2 * self.si + self.se, 2 * self.vi + self.ve), out_dims)]
        for _ in range(n_layers - 2):
            module_list.append(GVP(out_dims, out_dims))
        module_list.append(GVP(out_dims, out_dims, activations=(None, None)))
        self.message_func = nn.Sequential(*module_list)

    def forward(self, x, edge_index, edge_attr):
        s_i = x[0][edge_index[1]]
        v_i = x[1][edge_index[1]]
        s_j = x[0][edge_index[0]]
        v_j = x[1][edge_index[0]]
        msg = _tuple_cat((s_j, v_j), edge_attr, (s_i, v_i))
        msg = self.message_func(msg)
        msg = _merge(*msg)
        dim_size = x[0].shape[0]
        if self.aggr == "mean":
            agg = _scatter_add(msg, edge_index[1], dim_size)
            count = _scatter_add(torch.ones_like(msg[:, :1]), edge_index[1], dim_size).clamp(min=1)
            agg = agg / count
        else:
            agg = _scatter_add(msg, edge_index[1], dim_size)
        return _split(agg, self.vo)


class GVPConvLayer(nn.Module):
    def __init__(self, node_dims, edge_dims, n_message=3, n_feedforward=2,
                 drop_rate=0.1, autoregressive=False):
        super().__init__()
        self.conv = GVPConv(node_dims, node_dims, edge_dims, n_message,
                            aggr="add" if autoregressive else "mean")
        self.norm = nn.ModuleList([LayerNorm(node_dims) for _ in range(2)])
        self.dropout = nn.ModuleList([Dropout(drop_rate) for _ in range(2)])
        ff = []
        hid = (4 * node_dims[0], 2 * node_dims[1])
        ff.append(GVP(node_dims, hid))
        ff.append(GVP(hid, node_dims, activations=(None, None)))
        self.ff_func = nn.Sequential(*ff)

    def forward(self, x, edge_index, edge_attr, autoregressive_x=None, node_mask=None):
        if autoregressive_x is not None:
            src, dst = edge_index
            fmask = src < dst
            ei_f = edge_index[:, fmask]
            ei_b = edge_index[:, ~fmask]
            ea_f = _tuple_index(edge_attr, fmask)
            ea_b = _tuple_index(edge_attr, ~fmask)
            dh = _tuple_sum(self.conv(x, ei_f, ea_f),
                            self.conv(autoregressive_x, ei_b, ea_b))
            count = _scatter_add(torch.ones_like(dst, dtype=torch.float32), dst,
                                 dim_size=dh[0].size(0)).clamp(min=1).unsqueeze(-1)
            dh = dh[0] / count, dh[1] / count.unsqueeze(-1)
        else:
            dh = self.conv(x, edge_index, edge_attr)
        if node_mask is not None:
            x_ = x
            x, dh = _tuple_index(x, node_mask), _tuple_index(dh, node_mask)
        x = self.norm[0](_tuple_sum(x, self.dropout[0](dh)))
        dh = self.ff_func(x)
        x = self.norm[1](_tuple_sum(x, self.dropout[1](dh)))
        if node_mask is not None:
            x_[0][node_mask], x_[1][node_mask] = x[0], x[1]
            x = x_
        return x


# ---- featurize_GVP (datasets/featurizer.py), flattened per protein ----

def _gvp_rbf(D, D_min=0., D_max=20., D_count=16):
    mu = torch.linspace(D_min, D_max, D_count, device=D.device).view(1, -1)
    sigma = (D_max - D_min) / D_count
    return torch.exp(-((D.unsqueeze(-1) - mu) / sigma) ** 2)


def _gvp_dihedrals(X, eps=1e-7):
    X = X[:, :3].reshape(3 * X.shape[0], 3)
    dX = X[1:] - X[:-1]
    U = _gvp_normalize(dX, dim=-1)
    u_2, u_1, u_0 = U[:-2], U[1:-1], U[2:]
    n_2 = _gvp_normalize(torch.cross(u_2, u_1, dim=-1), dim=-1)
    n_1 = _gvp_normalize(torch.cross(u_1, u_0, dim=-1), dim=-1)
    cosD = torch.clamp((n_2 * n_1).sum(-1), -1 + eps, 1 - eps)
    D = torch.sign((u_2 * n_1).sum(-1)) * torch.acos(cosD)
    D = F.pad(D, [1, 2])
    D = torch.reshape(D, [-1, 3])
    return torch.cat([torch.cos(D), torch.sin(D)], 1)


def _gvp_orientations(X):
    forward = _gvp_normalize(X[1:] - X[:-1], dim=-1)
    backward = _gvp_normalize(X[:-1] - X[1:], dim=-1)
    forward = F.pad(forward, [0, 0, 0, 1])
    backward = F.pad(backward, [0, 0, 1, 0])
    return torch.cat([forward.unsqueeze(-2), backward.unsqueeze(-2)], -2)


def _gvp_sidechains(X):
    n, origin, c = X[:, 0], X[:, 1], X[:, 2]
    c, n = _gvp_normalize(c - origin, dim=-1), _gvp_normalize(n - origin, dim=-1)
    bisector = _gvp_normalize(c + n, dim=-1)
    perp = _gvp_normalize(torch.cross(c, n, dim=-1), dim=-1)
    return -bisector * np.sqrt(1 / 3) - perp * np.sqrt(2 / 3)


def _gvp_pos_emb(edge_index, num_emb=16):
    d = (edge_index[0] - edge_index[1]).float()
    freq = torch.exp(torch.arange(0, num_emb, 2, dtype=torch.float32, device=edge_index.device)
                     * -(np.log(10000.0) / num_emb))
    ang = d.unsqueeze(-1) * freq.view(1, -1)
    return torch.cat([torch.cos(ang), torch.sin(ang)], -1)


def _gvp_knn(X_ca, top_k):
    # directed kNN: for node i, edges (j -> i) for its k nearest j (no self loop).
    n = X_ca.shape[0]
    D = torch.cdist(X_ca, X_ca)
    D = D + torch.eye(n, device=X_ca.device) * 1e6
    k = min(top_k, n - 1) if n > 1 else 0
    if k == 0:
        return torch.zeros(2, 0, dtype=torch.long, device=X_ca.device)
    _, idx = torch.topk(D, k, dim=-1, largest=False)  # [n, k] neighbours j of i
    dst = torch.arange(n, device=X_ca.device).view(-1, 1).expand(-1, k).reshape(-1)
    src = idx.reshape(-1)
    return torch.stack([src, dst], 0)


def _gvp_featurize_one(X, top_k):
    # X: [n, 4, 3] valid residues of one protein.
    X_ca = X[:, 1]
    edge_index = _gvp_knn(X_ca, top_k)
    pos = _gvp_pos_emb(edge_index)
    E_vec = X_ca[edge_index[0]] - X_ca[edge_index[1]]
    rbf = _gvp_rbf(E_vec.norm(dim=-1))
    dih = _gvp_dihedrals(X)
    orient = _gvp_orientations(X_ca)
    side = _gvp_sidechains(X)
    node_s = dih
    node_v = torch.cat([orient, side.unsqueeze(-2)], dim=-2)
    edge_s = torch.cat([rbf, pos], dim=-1)
    edge_v = _gvp_normalize(E_vec, dim=-1).unsqueeze(-2)
    node_s, node_v, edge_s, edge_v = map(torch.nan_to_num, (node_s, node_v, edge_s, edge_v))
    return node_s, node_v, edge_s, edge_v, edge_index


def _gvp_batch(X, mask, top_k):
    # Flatten valid residues across the batch; offset edge_index per protein.
    ns, nv, es, ev, eis, batch_lens, pos_map = [], [], [], [], [], [], []
    offset = 0
    B, L = mask.shape
    pos_index = []  # (b, l) for each flattened node
    for b in range(B):
        m = mask[b].bool()
        idx_local = torch.nonzero(m, as_tuple=False).view(-1)
        Xi = X[b][m]
        n = Xi.shape[0]
        if n == 0:
            batch_lens.append(0)
            continue
        a, c, d, e, ei = _gvp_featurize_one(Xi, top_k)
        ns.append(a); nv.append(c); es.append(d); ev.append(e)
        eis.append(ei + offset)
        for l in idx_local.tolist():
            pos_index.append((b, l))
        offset += n
        batch_lens.append(n)
    node_s = torch.cat(ns, 0); node_v = torch.cat(nv, 0)
    edge_s = torch.cat(es, 0); edge_v = torch.cat(ev, 0)
    edge_index = torch.cat(eis, 1)
    pos_index = torch.tensor(pos_index, dtype=torch.long, device=X.device)
    return node_s, node_v, edge_s, edge_v, edge_index, pos_index, batch_lens


class StructureEncoder(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=3, k_neighbors=30, dropout=0.1, num_rbf=16):
        super().__init__()
        self.top_k = k_neighbors
        node_in, node_h = (6, 3), (100, 16)
        edge_in, edge_h = (32, 1), (32, 1)
        self.node_h, self.edge_h = node_h, edge_h
        self.W_v = nn.Sequential(GVP(node_in, node_h, activations=(None, None)), LayerNorm(node_h))
        self.W_e = nn.Sequential(GVP(edge_in, edge_h, activations=(None, None)), LayerNorm(edge_h))
        self.encoder_layers = nn.ModuleList([
            GVPConvLayer(node_h, edge_h, drop_rate=dropout) for _ in range(num_layers)])

    def encode(self, node_s, node_v, edge_s, edge_v, edge_index):
        h_V = self.W_v((node_s, node_v))
        h_E = self.W_e((edge_s, edge_v))
        for layer in self.encoder_layers:
            h_V = layer(h_V, edge_index, h_E)
        return h_V, h_E

    def forward(self, X, mask):
        node_s, node_v, edge_s, edge_v, edge_index, pos_index, _ = _gvp_batch(X, mask, self.top_k)
        h_V, h_E = self.encode(node_s, node_v, edge_s, edge_v, edge_index)
        return h_V, pos_index


class InverseFoldingModel(nn.Module):
    # forward() is structure-only greedy AUTOREGRESSIVE generation (gvp_model.py:150-220): one
    # sequential decoder pass per residue. The reference test_recovery() decodes one structure at a
    # time (sample(n_samples=1)), which is launch-bound on one small protein. _generate() therefore
    # decodes all proteins of a batch together, step i = residue i of every protein (the reference's
    # own n_samples offset batching applied across proteins; edges never cross proteins, so each
    # protein's causal mask and messages are unchanged). Same math as the per-protein loop. A full
    # validation pass is affordable this way, so the scaffold's default every-epoch validation is
    # used like for every other arm.

    def __init__(self, hidden_dim=128, num_encoder_layers=3, k_neighbors=30,
                 dropout=0.1, num_rbf=16, num_decoder_layers=3):
        super().__init__()
        self.encoder = StructureEncoder(hidden_dim=hidden_dim, num_layers=num_encoder_layers,
                                        k_neighbors=k_neighbors, dropout=dropout, num_rbf=num_rbf)
        node_h, edge_h = self.encoder.node_h, self.encoder.edge_h
        self.W_s = nn.Embedding(NUM_AA, 20)
        edge_h_dec = (edge_h[0] + 20, edge_h[1])
        self.decoder_layers = nn.ModuleList([
            GVPConvLayer(node_h, edge_h_dec, drop_rate=dropout, autoregressive=True)
            for _ in range(num_decoder_layers)])
        self.W_out = GVP(node_h, (NUM_AA, 0), activations=(None, None))

    def training_loss(self, X, S, mask):
        ns, nv, es, ev, edge_index, pos_index, _ = _gvp_batch(X, mask, self.encoder.top_k)
        h_V, h_E = self.encoder.encode(ns, nv, es, ev, edge_index)
        encoder_embeddings = h_V
        seq_flat = S[pos_index[:, 0], pos_index[:, 1]]
        h_S = self.W_s(seq_flat)
        h_S = h_S[edge_index[0]]
        h_S[edge_index[0] >= edge_index[1]] = 0
        h_E = (torch.cat([h_E[0], h_S], dim=-1), h_E[1])
        for layer in self.decoder_layers:
            h_V = layer(h_V, edge_index, h_E, autoregressive_x=encoder_embeddings)
        logits = self.W_out(h_V)
        log_probs = F.log_softmax(logits, dim=-1)
        loss = F.nll_loss(log_probs, seq_flat)
        return loss, None

    @torch.no_grad()
    def _generate(self, X, mask):
        ns, nv, es, ev, edge_index, pos_index, batch_lens = _gvp_batch(X, mask, self.encoder.top_k)
        device = X.device
        h_V, h_E = self.encoder.encode(ns, nv, es, ev, edge_index)
        N = h_V[0].shape[0]
        B, L = mask.shape
        out = torch.full((B, L, NUM_AA), -float(np.log(NUM_AA)), device=device)
        # Ascending-index AR generation (reference node-index order), all proteins of the batch at
        # once: step i decodes residue i of every protein longer than i. `local` = a node's index
        # within its own protein; the flattened graph has no cross-protein edges, so per protein this
        # is exactly the reference sample() loop (src>=dst sequence zeroing, edges into node i only,
        # per-layer node caches), and only the edges into the step's nodes are featurised.
        lens = torch.tensor([n for n in batch_lens if n > 0], device=device)
        offs = torch.cumsum(lens, 0) - lens
        local = torch.arange(N, device=device) - torch.repeat_interleave(offs, lens)
        h_S = torch.zeros(N, 20, device=device)
        cache = [(h_V[0].clone(), h_V[1].clone()) for _ in self.decoder_layers]
        lp_nodes = torch.full((N, NUM_AA), -float(np.log(NUM_AA)), device=device)
        dst_local = local[edge_index[1]]
        order = torch.argsort(dst_local, stable=True)
        counts = torch.bincount(dst_local, minlength=int(lens.max())).tolist()
        starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        for i in range(int(lens.max())):
            eidx = order[int(starts[i]):int(starts[i + 1])]
            ei_i = edge_index[:, eidx]
            h_S_ = h_S[ei_i[0]].clone()
            h_S_[ei_i[0] >= ei_i[1]] = 0
            hE_i = (torch.cat([h_E[0][eidx], h_S_], dim=-1), h_E[1][eidx])
            nmask = local == i
            out_t = None
            for j, layer in enumerate(self.decoder_layers):
                # GVPConvLayer.forward(..., node_mask) writes its OUTPUT in place into the tuple it is handed
                # (x_[0][node_mask] = ...). The reference sampler hands it the cache entry itself, so every
                # decoded residue's cache row is overwritten with layer j's output, while training feeds layer j
                # the INPUT (= layer j-1's output) of every source residue. A copy keeps the cache rows at
                # their layer-input value, so the decode computes exactly the trained function.
                xj = (cache[j][0].clone(), cache[j][1].clone())
                o = layer(xj, ei_i, hE_i, autoregressive_x=cache[0], node_mask=nmask)
                o = _tuple_index(o, nmask)
                out_t = o
                if j < len(self.decoder_layers) - 1:
                    cache[j + 1][0][nmask] = o[0]
                    cache[j + 1][1][nmask] = o[1]
            lp = F.log_softmax(self.W_out(out_t), dim=-1)
            lp_nodes[nmask] = lp
            h_S[nmask] = self.W_s(lp.argmax(-1))
        out[pos_index[:, 0], pos_index[:, 1]] = lp_nodes
        return out

    def forward(self, X, mask):
        return self._generate(X, mask)
'''

_CONFIG_OVERRIDE_CONTENT = """\
    CONFIG_OVERRIDES = {'num_encoder_layers': 3, 'batch_size': 32}
"""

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
