"""scalex -- SCALEX, as OpenProblems runs it.

Xiong, Tian, Wang, Li & Zhang, *Online single-cell data integration through
projecting heterogeneous datasets into a common cell-embedding space*, Nat Commun
13:6118 (2022).  Port of `openproblems-bio/task_batch_integration@b3da9d64` `src/methods/scalex/script.py`:
`scalex.SCALEX(adata, batch_key="batch", ignore_umap=True, impute=<first batch>,
processed=True, max_iteration=40, min_features=None, min_cells=None,
n_top_features=0, outdir=None, gpu=0)` on the `normalized` layer (log_cp10k,
2,000 batch-aware HVGs, `processed=True` so SCALEX does not re-preprocess);
`obsm["latent"]` (10-d) is the embedding.  scalex 1.0.4 (PyPI).  The VAE encoder is
batch-free with domain-specific batch norm in the decoder, the published design.

Protocol: the whole dataset is integrated in `fit`; `embed` returns the scored
cells' rows.  `gpu=0` selects this container's GPU.  No deviations.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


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


def _run(counts_hvg, norm_hvg, batch, seed, ctx):
    import os
    import tempfile
    import anndata as ad
    import pandas as pd
    import scalex
    a = ad.AnnData(X=sp.csr_matrix(norm_hvg, dtype=np.float32),
                   obs=pd.DataFrame({"batch": pd.Categorical([str(b) for b in batch])}))
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.var_names = [f"g{i}" for i in range(a.n_vars)]
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:   # SCALEX may write logs to the cwd
        os.chdir(tmp)
        try:
            out = scalex.SCALEX(
                a, batch_key="batch", ignore_umap=True,
                impute=a.obs["batch"].cat.categories[0], processed=True,
                max_iteration=40, min_features=None, min_cells=None,
                n_top_features=0, outdir=None, gpu=0, seed=124)
        finally:
            os.chdir(cwd)
    order = pd.Index(out.obs_names).get_indexer(a.obs_names)
    return np.asarray(out.obsm["latent"], dtype=np.float32)[order]


class CellRepresentation(_Transductive):
    """SCALEX (Xiong et al. 2022): VAE with a batch-free encoder and DSBN decoder."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def fit(self, ctx):
        idx, norm = _op_dataset(ctx.counts, ctx.batch)
        ctx.log(f"{len(idx)} batch-aware HVGs, {ctx.n_cells} cells")
        self.hvg = idx
        self.store(ctx.global_index, _run(ctx.counts[:, idx], norm[:, idx],
                                          np.asarray(ctx.batch), ctx.seed, ctx))

    def embed(self, ctx):
        emb = self.lookup(ctx.global_index)
        if emb is None:
            ctx.log("scored cells not all seen by fit: integrating them on their own")
            _, norm = _op_dataset(ctx.counts, ctx.batch, n_hvgs=ctx.counts.shape[1])
            emb = _run(ctx.counts[:, self.hvg], norm[:, self.hvg], np.asarray(ctx.batch),
                       ctx.seed, ctx)
        return reduce_dim(emb, self.max_dim, ctx.seed)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
