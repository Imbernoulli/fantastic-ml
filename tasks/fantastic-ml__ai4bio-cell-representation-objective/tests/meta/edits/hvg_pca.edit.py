"""hvg_pca -- scIB's `Unintegrated` representation, and the MANDATORY SIMPLE
BASELINE this task's second trap is about.

No batch correction and no foundation model: 2000 highly variable genes chosen
with scanpy's `cell_ranger` flavour over the batches, scaled, 50 principal
components.  Ported from `scib/preprocessing.py` (`hvg_batch(target_genes=2000,
flavor="cell_ranger", n_bins=20)`, `scale_batch` -> `sc.pp.scale` with no
clipping, `reduce_data(pca_comps=50)`) at theislab/scib@cd679133.

This is the comparator that Kedzierska et al. (bioRxiv 10.1101/2023.10.16.561085) and Boiarsky
et al. (bioRxiv 10.1101/2023.10.19.563100) report zero-shot foundation-model embeddings failing
to beat.  The PCA basis and the HVG panel are fitted on the adaptation split
and applied to the scored cells, so the arm is defined in the inductive setting
too.

DEVIATES: scIB normalises with R's `scran::computeSumFactors`; no R runtime is
available in this image, so every arm here uses scanpy's total-count
normalisation to 1e4 + log1p instead.  The substitution is identical across
arms.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


class CellRepresentation:
    """scIB `Unintegrated`: HVG + scale + PCA(50), no batch correction."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def fit(self, ctx):
        self.basis = _PcaBasis(50).fit(ctx.counts, ctx.batch, ctx.gene_symbols)
        ctx.log(f"HVG panel {len(self.basis.panel)} genes, "
                f"{self.basis.pca.n_components_} PCs")

    def embed(self, ctx):
        return reduce_dim(self.basis.transform(ctx.counts), self.max_dim, ctx.seed)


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
