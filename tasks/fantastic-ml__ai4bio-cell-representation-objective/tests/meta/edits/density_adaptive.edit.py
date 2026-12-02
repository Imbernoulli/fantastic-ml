"""density_adaptive -- Density-Adaptive BBSG embedding and graph.

Chung & Du, *The Station: An Open-World Environment for AI-Driven Discovery*,
arXiv:2511.06309 (2025), the batch-integration method its agents discovered
(dualverse-ai/station@cdbb4511 `example/research_batch_integration/misc/station_sota`).
Port of `openproblems-bio/task_batch_integration@b3da9d64` `src/methods/density_adaptive/script.py`:
from the dataset's raw `counts` (its 2,000 batch-aware HVGs) -- `normalize_total
(1e4)` + `log1p`, `highly_variable_genes(flavor="seurat_v3", batch_key="batch",
n_top_genes=1500)` on the log data (as the authors do), each HVG scaled by
`var^(-0.5 * 0.5)`, `sc.pp.pca(n_comps=60, random_state=0)`, then `sc.pp.combat`
on the PCs.  That 60-d matrix is the method's `X_emb`, the input of every
embedding metric in the benchmark.

The graph uses a separate variance-weighted 50-PC representation (alpha=0.6),
without ComBat, cosine neighbours, k_total=48, k_density=20 and delta=0.10,
as configured by the upstream component. Both the embedding and graph are
returned through the existing output contract.

Protocol: PCA / HVGs use all fit cells; the graph is built among the scored
cells, matching this task's BBKNN graph protocol. For a batch smaller than the
upstream neighbour request, query every available cell and truncate its quota;
no other batch gains its unused slots. This is a feasibility adaptation to the
scored subset, not a change to the density / quota rule. This protocol differs
from building one graph over the full fit set.

"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

# MIT License
#
# Copyright (c) 2024 Open Problems in Single-Cell Analysis
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


# --- shared helpers: OpenProblems' dataset, ported -------------------------
def _op_dataset(counts, batch, n_hvgs=2000):
    """OpenProblems' method input (src/data_processors/process_dataset): the
    log_cp10k normalisation of the raw counts (`normalize_total(1e4)` + `log1p`,
    on every gene) and the 2,000 batch-aware highly variable genes
    `scib.pp.hvg_batch(target_genes=2000)` -- the genes of `dataset.h5ad`.
    Returns (hvg column indices, normalised CSR over all genes)."""
    import anndata as ad
    import pandas as pd
    import scanpy as sc
    import scib
    a = ad.AnnData(X=sp.csr_matrix(counts, dtype=np.float32),
                   obs=pd.DataFrame({"batch": pd.Categorical([str(b) for b in np.asarray(batch)])}))
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.var_names = [f"g{i}" for i in range(a.n_vars)]
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    if n_hvgs >= a.n_vars:
        idx = np.arange(a.n_vars)
    else:
        hvg = scib.pp.hvg_batch(a, batch_key="batch", target_genes=int(n_hvgs), adataOut=False)
        idx = np.nonzero(np.asarray(a.var_names.isin(hvg)))[0]
    return idx.astype(np.int64), sp.csr_matrix(a.X)


class _Transductive:
    """Integrate every cell `fit` sees, as the benchmark integrates the whole
    dataset, and serve the scored cells by their stable ids.  Scored cells that
    `fit` never saw (an inductive setting) are integrated on their own."""

    def store(self, global_index, emb):
        self.emb = np.asarray(emb, dtype=np.float32)
        self.pos = {int(g): i for i, g in enumerate(np.asarray(global_index))}

    def lookup(self, global_index):
        p = np.asarray([self.pos.get(int(g), -1) for g in np.asarray(global_index)])
        return None if (p < 0).any() else self.emb[p]


def reduce_dim(emb, max_dim, seed):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[1] <= max_dim:
        return emb
    k = min(max_dim, emb.shape[0] - 1, emb.shape[1])
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)


def _symmetrize_binary_with_distances(rows, cols, dists, n):
    """Symmetrize sparse graph with binary connectivities and distances."""
    A = sp.coo_matrix((np.ones_like(dists, dtype=np.float32), (rows, cols)), shape=(n, n)).tocsr()
    D = sp.coo_matrix((dists.astype(np.float32), (rows, cols)), shape=(n, n)).tocsr()
    A_sym = A.maximum(A.T)
    D_sym = D.maximum(D.T)
    A_sym.eliminate_zeros()
    D_sym.eliminate_zeros()
    return A_sym.tocsr().astype(np.float32), D_sym.tocsr().astype(np.float32)

def build_density_adaptive_bbsg(Zcorr, batches, k_total=48, metric='cosine', delta=0.10, k_density=20, rng_seed=0):
    """
    Density-adaptive BBSG:
      - Per-cell cross-batch fraction f_cross = base_cross ± delta scaled by local density (dense => more cross-batch)
      - Within-batch and cross-batch quotas allocated per cell, neighbor selection via per-batch kNN.
      - Returns binary connectivities and true distances (CSR).
    Args:
      Zcorr: (n_cells, d) residualized PC array
      batches: (n_cells,) categorical array of batch labels
      k_total: total neighbors per cell
      delta: max ± modulation of cross-batch fraction (e.g., 0.15 => ±15%)
      k_density: neighbor rank for local density proxy
    """
    n = Zcorr.shape[0]
    cats = np.unique(batches)
    B_other = max(len(cats) - 1, 1)

    # Local density proxy (k-th NN distance, all batches)
    nn_all = NearestNeighbors(n_neighbors=min(k_density + 1, n), metric=metric, algorithm='brute')
    nn_all.fit(Zcorr)
    d_all, idx_all = nn_all.kneighbors(Zcorr, return_distance=True)
    d_k = d_all[:, -1]
    d_min, d_max = float(np.min(d_k)), float(np.max(d_k) + 1e-8)
    d_norm = (d_k - d_min) / (d_max - d_min + 1e-8)        # 0 dense ... 1 sparse
    inv_dense = 1.0 - d_norm
    base_cross = (len(cats) - 1) / float(len(cats))        # e.g., 0.75 for 4 batches
    mix_delta = (inv_dense - 0.5) * 2.0 * float(delta)     # [-delta, +delta]
    f_cross = np.clip(base_cross + mix_delta, 0.60, 0.90)

    # Pre-build per-batch NN indices and distances
    max_cross_per = int(np.ceil(0.9 * k_total / B_other))
    max_within = int(np.ceil((1.0 - 0.60) * k_total))
    rng = np.random.RandomState(rng_seed)

    batch_to_indices = {}
    nn_models = {}
    for j, c in enumerate(cats):
        mask = (batches == c)
        batch_to_indices[j] = np.where(mask)[0]
        nn = NearestNeighbors(n_neighbors=min(max(max_within, max_cross_per) + 1, int(mask.sum())), metric=metric, algorithm='brute')
        nn.fit(Zcorr[mask])
        nn_models[j] = nn

    nn_dists = {}
    nn_idx_local = {}
    for j in range(len(cats)):
        d, ii = nn_models[j].kneighbors(Zcorr, return_distance=True)
        nn_dists[j] = d
        nn_idx_local[j] = ii

    rows, cols, dvals = [], [], []
    batch_codes = {val: idx for idx, val in enumerate(cats)}
    bc = np.array([batch_codes[b] for b in batches], dtype=int)

    for i in range(n):
        bi = int(bc[i])
        q_cross_total = int(round(f_cross[i] * k_total))
        q_within = max(0, min(k_total, int(round(k_total - q_cross_total))))
        q_per_other = q_cross_total // B_other
        rem = q_cross_total - q_per_other * B_other

        # within-batch
        d_i = nn_dists[bi][i]
        ii = nn_idx_local[bi][i]
        start = 1 if d_i[0] == 0.0 else 0
        sel = min(q_within, d_i.shape[0] - start)
        if sel > 0:
            cols.extend(batch_to_indices[bi][ii[start:start + sel]])
            rows.extend([i] * sel)
            dvals.extend(d_i[start:start + sel])

        # other-batch allocation (distribute remainder to closest batches)
        other_batches = [j for j in range(len(cats)) if j != bi]
        batch_scores = [(j, nn_dists[j][i][0]) for j in other_batches]
        batch_scores.sort(key=lambda t: t[1])
        q_map = {j: q_per_other for j in other_batches}
        for k in range(rem):
            q_map[batch_scores[k % len(other_batches)][0]] += 1

        for j in other_batches:
            d_ij = nn_dists[j][i]
            ii_j = nn_idx_local[j][i]
            sel_j = min(q_map[j], d_ij.shape[0])
            if sel_j > 0:
                cols.extend(batch_to_indices[j][ii_j[:sel_j]])
                rows.extend([i] * sel_j)
                dvals.extend(d_ij[:sel_j])

    rows = np.asarray(rows, dtype=np.int32)
    cols = np.asarray(cols, dtype=np.int32)
    dvals = np.asarray(dvals, dtype=np.float32)
    C_sym, D_sym = _symmetrize_binary_with_distances(rows, cols, dvals, n)
    return C_sym, D_sym


def _run(counts_hvg, norm_hvg, batch, seed, ctx):
    import warnings
    import anndata as ad
    import pandas as pd
    import scanpy as sc
    warnings.filterwarnings("ignore", message=".*expects raw count data.*")
    obs = pd.DataFrame({"batch": pd.Categorical([str(b) for b in batch])},
                       index=[f"c{i}" for i in range(counts_hvg.shape[0])])
    a = ad.AnnData(X=sp.csr_matrix(counts_hvg, dtype=np.float32), obs=obs.copy())
    a.var_names = [f"g{i}" for i in range(a.n_vars)]
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, flavor="seurat_v3", batch_key="batch", n_top_genes=1500,
                                inplace=True)
    hv = a.var["highly_variable"].to_numpy()
    Xh = a.X[:, hv]
    Xd = (Xh.toarray() if sp.issparse(Xh) else Xh).astype(np.float32, copy=False)
    var_g = Xd.var(axis=0, ddof=1) + 1e-8
    wv = np.power(var_g, -0.5 * 0.5).astype(np.float32)        # alpha_var_emb = 0.5
    ad_emb = ad.AnnData(Xd * wv, obs=obs.copy())
    sc.pp.pca(ad_emb, n_comps=min(60, Xd.shape[1] - 1), random_state=0)
    ad_pc = ad.AnnData(ad_emb.obsm["X_pca"].copy(), obs=obs.copy())
    sc.pp.combat(ad_pc, key="batch")
    X_emb = np.asarray(ad_pc.X, dtype=np.float32)
    # Upstream deliberately uses no ComBat in its graph branch.
    wv_graph = np.power(var_g, -0.5 * 0.6).astype(np.float32)
    ad_graph = ad.AnnData(Xd * wv_graph)
    sc.pp.pca(ad_graph, n_comps=min(50, Xd.shape[1] - 1), random_state=0)
    return X_emb, np.asarray(ad_graph.obsm["X_pca"], dtype=np.float32)


class CellRepresentation(_Transductive):
    """Density-Adaptive BBSG (Chung & Du 2025): embedding and density-aware graph."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def fit(self, ctx):
        idx, norm = _op_dataset(ctx.counts, ctx.batch)
        ctx.log(f"{len(idx)} batch-aware HVGs, {ctx.n_cells} cells")
        self.hvg = idx
        emb, self.graph_pcs = _run(ctx.counts[:, idx], norm[:, idx],
                                   np.asarray(ctx.batch), ctx.seed, ctx)
        self.store(ctx.global_index, emb)

    def embed(self, ctx):
        emb = self.lookup(ctx.global_index)
        if emb is None:
            ctx.log("scored cells not all seen by fit: integrating them on their own")
            _, norm = _op_dataset(ctx.counts, ctx.batch, n_hvgs=ctx.counts.shape[1])
            emb, graph_pcs = _run(ctx.counts[:, self.hvg], norm[:, self.hvg],
                                  np.asarray(ctx.batch), ctx.seed, ctx)
        else:
            p = np.asarray([self.pos[int(g)] for g in np.asarray(ctx.global_index)])
            graph_pcs = self.graph_pcs[p]
        graph, _ = build_density_adaptive_bbsg(
            graph_pcs, np.asarray(ctx.batch), k_total=48, metric="cosine",
            delta=0.10, k_density=20, rng_seed=0)
        return {"embedding": reduce_dim(emb, self.max_dim, ctx.seed),
                "connectivities": graph}'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
