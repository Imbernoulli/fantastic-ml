"""bbknn -- BBKNN, a graph-output method, as OpenProblems runs it.

Polanski, Young, Miao et al., *BBKNN: fast batch alignment of single cell
transcriptomes*, Bioinformatics 36:964-965 (2020).  Port of `openproblems-bio/task_batch_integration@b3da9d64`
`src/methods/bbknn/script.py` (the default `bbknn` component, log_cp10k): the
dataset's `normalized` layer, its genes ordered by `hvg_score` and the top 2,000
kept (`n_hvg = 2000`: every gene of the 2,000-gene dataset), `sc.pp.pca(adata)`
(scanpy defaults, 50 PCs), then `bbknn.bbknn(adata, batch_key="batch",
neighbors_within_batch=3, annoy_n_trees=10)`.  The output is the batch-balanced
kNN graph (`obsp["connectivities"]`) -- returned through the task's graph output
type, scored on the graph metrics as the benchmark scores a graph method.

Protocol: the PCA is fit on every cell `fit` sees (the whole dataset, as the
benchmark does); the graph is built by BBKNN among the scored cells -- the analogue
of the scorer building its 15-NN graph among the scored cells from an embedding.
DEVIATES: BBKNN refuses a batch with fewer cells than `neighbors_within_batch`;
two settings' scored samples hold donors with 1-2 cells (gtex, tabula).  There each
cell takes min(3, batch size) neighbours from such a batch and the unused slots are
left empty (index -1, which UMAP's membership strengths skip, at the row's largest
real distance, so the bandwidth search sees one far term); every other step
is bbknn 1.6.0's own `bbknn.matrix.bbknn` (annoy trees, distance sort, UMAP
connectivities, trimming at 10 x the neighbour count).  On settings where every
batch has >= 3 scored cells this is exactly `bbknn.bbknn`.

Protocol (every OpenProblems port in this task): the method integrates every cell
`fit` sees -- the whole dataset, as the benchmark integrates it -- on the
benchmark's own method input (`openproblems-bio/task_batch_integration@b3da9d64`
src/data_processors/process_dataset: log_cp10k, the 2,000 batch-aware HVGs, the
cell_ranger `hvg` / `hvg_score` columns, `X_pca`), and `embed` returns the scored
cells' rows.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = r'''import os
import subprocess
import tempfile

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


# --- shared helpers: OpenProblems' dataset, ported -------------------------
def _op_dataset_full(counts, batch, n_hvgs=2000, n_pcs=50):
    """OpenProblems' method input, `dataset.h5ad` (src/data_processors/process_dataset
    on the log_cp10k normalisation): the 2,000 batch-aware HVGs
    (`scib.pp.hvg_batch(target_genes=2000)`) with layers `counts` and `normalized`
    (`normalize_total(1e4)` + `log1p`), var `hvg` / `hvg_score` (scanpy
    `highly_variable_genes(flavor="cell_ranger", n_top_genes=2000)` on every gene:
    `highly_variable`, `dispersions_norm`) and obsm `X_pca`
    (`sc.pp.pca(normalized, n_comps=50, mask_var=batch_hvg)`)."""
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
        mask = np.ones(a.n_vars, dtype=bool)
    else:
        hvg = scib.pp.hvg_batch(a, batch_key="batch", target_genes=int(n_hvgs), adataOut=False)
        mask = np.asarray(a.var_names.isin(hvg))
    hv = sc.pp.highly_variable_genes(a, n_top_genes=int(n_hvgs), flavor="cell_ranger",
                                     inplace=False)
    x_pca = np.asarray(sc.pp.pca(sp.csr_matrix(a.X), n_comps=int(n_pcs), mask_var=mask,
                                 return_info=False), dtype=np.float64)
    idx = np.nonzero(mask)[0].astype(np.int64)
    norm = sp.csr_matrix(a.X)[:, idx]
    return {
        "idx": idx,
        "normalized": norm,
        "counts": sp.csr_matrix(counts, dtype=np.float32)[:, idx],
        "hvg": np.asarray(hv["highly_variable"].values, dtype=bool)[idx],
        "hvg_score": np.nan_to_num(np.asarray(hv["dispersions_norm"].values,
                                              dtype=np.float64)[idx], nan=-np.inf),
        "X_pca": x_pca,
        "batch": np.asarray([str(b) for b in np.asarray(batch)]),
    }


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


def _transform_pca(corrected):
    """src/data_processors/transform: a feature output (`corrected_counts`) becomes
    the embedding by sc.pp.pca(n_comps=50, use_highly_variable=False, svd_solver="arpack")."""
    import scanpy as sc
    return np.asarray(sc.pp.pca(corrected, n_comps=50, use_highly_variable=False,
                                svd_solver="arpack", return_info=False), dtype=np.float32)



def _bbknn(pca, batch_list, neighbors_within_batch=3, annoy_n_trees=10, log=print):
    """bbknn 1.6.0 `bbknn.matrix.bbknn` with its defaults, except that a batch with
    fewer than `neighbors_within_batch` cells contributes all of its cells and leaves
    the other slots empty (-1 / inf) instead of raising."""
    import bbknn.matrix as bm
    params = dict(neighbors_within_batch=neighbors_within_batch, n_pcs=50, trim=None,
                  computation="annoy", annoy_n_trees=annoy_n_trees, pynndescent_n_neighbors=30,
                  pynndescent_random_state=0, metric="euclidean", set_op_mix_ratio=1,
                  local_connectivity=1, approx=None, use_annoy=None, use_faiss=None,
                  scanpy_logging=False)
    params["n_pcs"] = int(np.min([params["n_pcs"], pca.shape[1]]))
    batch_list = np.asarray([str(i) for i in batch_list])
    batches, counts = np.unique(batch_list, return_counts=True)
    params = bm.legacy_computation_selection(params, False)
    params = bm.check_knn_metric(params, counts, False)
    k = params["neighbors_within_batch"]
    if counts.min() >= k:
        knn_distances, knn_indices = bm.get_graph(pca=pca, batch_list=batch_list, params=params)
    else:
        log(f"batches with < {k} scored cells: {dict(zip(batches[counts < k], counts[counts < k]))}")
        knn_distances = np.full((pca.shape[0], k * len(batches)), np.inf)
        knn_indices = np.full((pca.shape[0], k * len(batches)), -1, dtype=int)
        for to_ind, batch_to in enumerate(batches):
            mask_to = batch_list == batch_to
            ind_to = np.arange(len(batch_list))[mask_to]
            kb = min(k, int(mask_to.sum()))
            ckd = bm.create_tree(data=pca[mask_to, :params["n_pcs"]], params=params)
            ckdout = bm.query_tree(data=pca[:, :params["n_pcs"]], ckd=ckd,
                                   params=dict(params, neighbors_within_batch=kb))
            cols = np.arange(to_ind * k, to_ind * k + kb)
            knn_indices[:, cols] = ind_to[ckdout[1]]
            knn_distances[:, cols] = ckdout[0]
        # an empty slot keeps index -1 (UMAP's membership strengths skip it) and takes
        # the row's largest real distance, so it adds at most one far term to the
        # bandwidth search instead of an infinite one
        empty = knn_indices < 0
        row_max = np.where(empty, -np.inf, knn_distances).max(axis=1)
        knn_distances = np.where(empty, row_max[:, None], knn_distances)
    newidx = np.argsort(knn_distances, axis=1)
    rows = np.arange(np.shape(knn_indices)[0])[:, np.newaxis]
    knn_indices = knn_indices[rows, newidx]
    knn_distances = knn_distances[rows, newidx]
    dist, cnts = bm.compute_connectivities_umap(
        knn_indices, knn_distances, knn_indices.shape[0], knn_indices.shape[1],
        set_op_mix_ratio=params["set_op_mix_ratio"], local_connectivity=params["local_connectivity"])
    trim = 10 * knn_distances.shape[1]
    cnts = bm.trimming(cnts=cnts, trim=trim)
    return sp.csr_matrix(cnts)

class CellRepresentation(_Transductive):
    """BBKNN (Polanski et al. 2020): a batch-balanced kNN graph (graph output type)."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def _pca(self, ctx):
        import anndata as ad
        import pandas as pd
        import scanpy as sc
        d = _op_dataset_full(ctx.counts, ctx.batch)
        order = np.argsort(d["hvg_score"])[::-1][:2000]
        a = ad.AnnData(X=sp.csr_matrix(d["normalized"][:, order]),
                       obs=pd.DataFrame({"batch": pd.Categorical(d["batch"])}))
        sc.pp.pca(a)
        ctx.log(f"PCA {a.obsm['X_pca'].shape} on {len(order)} genes, {ctx.n_cells} cells")
        return np.asarray(a.obsm["X_pca"], dtype=np.float32)

    def fit(self, ctx):
        self.store(ctx.global_index, self._pca(ctx))

    def embed(self, ctx):
        pcs = self.lookup(ctx.global_index)
        if pcs is None:
            ctx.log("scored cells not all seen by fit: PCA on their own")
            pcs = self._pca(ctx)
        batch = np.asarray([str(b) for b in np.asarray(ctx.batch)])
        conn = _bbknn(pcs, batch, neighbors_within_batch=3, annoy_n_trees=10, log=ctx.log)
        ctx.log(f"BBKNN graph: {conn.nnz} edges over {conn.shape[0]} cells")
        return {"connectivities": conn}'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
