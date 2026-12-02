"""scanorama -- Scanorama's integrated low-dimensional embedding.

Hie, Bryson & Berger, *Efficient integration of heterogeneous single-cell
transcriptomes using Scanorama*, Nat Biotech 37:685-691 (2019).  scIB's
`integration.scanorama` splits the object by batch and calls
`scanorama.correct_scanpy(split, return_dimred=True)`, taking
`obsm["X_scanorama"]` as the embedding, with Scanorama's own defaults and no
dimred/knn/sigma overrides (theislab/scib@cd679133 `scib/integration.py`).

Scanorama corrects the datasets it is given and has no mechanism for mapping an
unseen batch, so -- like Harmony -- it runs on the SCORED cells; `fit` only
learns the HVG panel used to align the per-batch matrices.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


class CellRepresentation:
    """Scanorama (Hie et al. 2019), embedding output."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def fit(self, ctx):
        self.panel = _hvg_panel(ctx.counts, ctx.batch, ctx.gene_symbols)
        ctx.log(f"HVG panel {len(self.panel)} genes")

    def embed(self, ctx):
        import anndata as ad
        import pandas as pd
        import scanorama
        X = _lognorm(ctx.counts)[:, self.panel]
        genes = [f"g{i}" for i in range(X.shape[1])]
        b = np.asarray(ctx.batch)
        order, parts = [], []
        for bv in np.unique(b):
            rows = np.nonzero(b == bv)[0]
            order.append(rows)
            parts.append(ad.AnnData(X=sp.csr_matrix(X[rows]),
                                    var=pd.DataFrame(index=genes)))
        if len(parts) < 2:
            return reduce_dim(np.asarray(X.todense(), dtype=np.float32),
                              self.max_dim, ctx.seed)
        corrected = scanorama.correct_scanpy(parts, return_dimred=True)
        d = corrected[0].obsm["X_scanorama"].shape[1]
        out = np.zeros((ctx.n_cells, d), dtype=np.float32)
        for rows, part in zip(order, corrected):
            out[rows] = np.asarray(part.obsm["X_scanorama"], dtype=np.float32)
        return reduce_dim(out, self.max_dim, ctx.seed)


# --- shared helpers (scIB's preprocessing, ported) --------------------------
def _lognorm(counts, target_sum=1e4):
    """Total-count normalisation to `target_sum` then log1p.

    scIB's own `normalize()` uses R's `scran::computeSumFactors(min_mean=0.1)`,
    which needs an R runtime; this is scanpy's `normalize_total` + `log1p`, the
    standard substitute.  Recorded as a DEVIATES in the provenance table and
    applied identically to every arm that preprocesses counts.
    """
    X = counts.astype(np.float64).tocsr()
    tot = np.asarray(X.sum(axis=1)).ravel()
    tot[tot == 0] = 1.0
    X = sp.diags(target_sum / tot) @ X
    X.data = np.log1p(X.data)
    return sp.csr_matrix(X)


def _hvg_panel(counts, batch, gene_symbols, n_top=2000):
    """scib.preprocessing.hvg_batch: scanpy highly_variable_genes with
    flavor='cell_ranger', n_top_genes=2000, n_bins=20, batch_key=the batch."""
    import anndata as ad
    import pandas as pd
    import scanpy as sc
    X = _lognorm(counts)
    obs = pd.DataFrame({"batch": pd.Categorical([str(b) for b in np.asarray(batch)])})
    var = pd.DataFrame(index=pd.Index(np.asarray(gene_symbols, dtype=str)).astype(str))
    a = ad.AnnData(X=X, obs=obs, var=var)
    a.var_names_make_unique()
    kw = dict(n_top_genes=int(n_top), flavor="cell_ranger", n_bins=20)
    try:
        sc.pp.highly_variable_genes(a, batch_key="batch", **kw)
    except Exception:
        sc.pp.highly_variable_genes(a, **kw)
    idx = np.nonzero(np.asarray(a.var["highly_variable"]).astype(bool))[0]
    if idx.size == 0:
        idx = np.arange(min(n_top, counts.shape[1]))
    return idx.astype(np.int64)


class _PcaBasis:
    """scib.preprocessing.reduce_data's Unintegrated embedding: HVG panel,
    scanpy `scale` (no clipping, as scib calls it) and 50 principal components.
    Fitted on one split and applied to another, so it transfers."""

    def __init__(self, n_comps=50):
        self.n_comps = int(n_comps)

    def fit(self, counts, batch, gene_symbols):
        self.panel = _hvg_panel(counts, batch, gene_symbols)
        X = np.asarray(_lognorm(counts)[:, self.panel].todense())
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        Z = (X - self.mu) / self.sd
        k = min(self.n_comps, Z.shape[0] - 1, Z.shape[1])
        self.pca = PCA(n_components=k, random_state=0).fit(Z)
        return self

    def transform(self, counts):
        X = np.asarray(_lognorm(counts)[:, self.panel].todense())
        Z = (X - self.mu) / self.sd
        return self.pca.transform(Z).astype(np.float32)


def reduce_dim(emb, max_dim, seed):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[1] <= max_dim:
        return emb
    k = min(max_dim, emb.shape[0] - 1, emb.shape[1])
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
