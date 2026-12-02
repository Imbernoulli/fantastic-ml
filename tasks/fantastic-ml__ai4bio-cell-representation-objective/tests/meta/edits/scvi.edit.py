"""scvi -- an scVI variational autoencoder with the batch as a covariate.

Lopez, Regier, Cole, Jordan & Yosef, *Deep generative modeling for single-cell
transcriptomics*, Nat Methods 15:1053-1058 (2018).  Constants from scIB's
`integration.scvi` (theislab/scib@cd679133): `n_latent=30, n_hidden=128,
n_layers=2, gene_likelihood="nb"`, trained with `train_size=1.0` and
scvi-tools' own `max_epochs` default, on the 2000-HVG panel (the scib-pipeline
`hvg` scenario).

The architecture additionally carries the flags the scArches reference-mapping
tutorial requires -- `use_layer_norm="both", use_batch_norm="none",
encode_covariates=True, dropout_rate=0.2` (scverse/scvi-tutorials
`multimodal/scarches_scvi_tools.ipynb`) -- so ONE model serves both regimes.
Recorded as a DEVIATES from scIB, whose wrapper leaves those at their defaults.

In the INDUCTIVE setting the scored cells come from batches the reference never
saw, which plain scVI cannot encode; the published answer to exactly that is
scArches surgery (Lotfollahi et al., Nat Biotech 40:121-130, 2022), so `embed`
runs `SCVI.prepare_query_anndata` -> `load_query_data` ->
`train(max_epochs=200, plan_kwargs={"weight_decay": 0.0})`, quoted from the same
tutorial.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


class CellRepresentation:
    """scVI (Lopez et al. 2018) at scIB's settings, with scArches query mapping."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def _adata(self, ctx, panel):
        import anndata as ad
        import pandas as pd
        X = sp.csr_matrix(ctx.counts[:, panel].astype(np.float32))
        obs = pd.DataFrame({"batch": pd.Categorical(
            [str(ctx.batch_names[i]) for i in np.asarray(ctx.batch)],
            categories=[str(x) for x in np.asarray(ctx.batch_names)])})
        var = pd.DataFrame(index=[f"g{i}" for i in range(X.shape[1])])
        return ad.AnnData(X=X, obs=obs, var=var)

    def fit(self, ctx):
        import scvi
        scvi.settings.seed = int(ctx.seed)
        self.panel = _hvg_panel(ctx.counts, ctx.batch, ctx.gene_symbols)
        a = self._adata(ctx, self.panel)
        scvi.model.SCVI.setup_anndata(a, batch_key="batch")
        self.model = scvi.model.SCVI(
            a, n_latent=30, n_hidden=128, n_layers=2, gene_likelihood="nb",
            use_layer_norm="both", use_batch_norm="none",
            encode_covariates=True, dropout_rate=0.2)
        acc = "gpu" if str(ctx.device).startswith("cuda") else "cpu"
        self.model.train(train_size=1.0, accelerator=acc)
        self.ref = a
        ctx.log(f"scVI trained on {a.n_obs} cells x {a.n_vars} genes")

    def embed(self, ctx):
        import scvi
        acc = "gpu" if str(ctx.device).startswith("cuda") else "cpu"
        q = self._adata(ctx, self.panel)
        if not ctx.inductive:
            return reduce_dim(
                np.asarray(self.model.get_latent_representation(q), dtype=np.float32),
                self.max_dim, ctx.seed)
        # scArches surgery: the scored batches are unseen by the reference.
        scvi.model.SCVI.prepare_query_anndata(q, self.model)
        qm = scvi.model.SCVI.load_query_data(q, self.model)
        qm.train(max_epochs=200, plan_kwargs={"weight_decay": 0.0}, accelerator=acc)
        return reduce_dim(np.asarray(qm.get_latent_representation(), dtype=np.float32),
                          self.max_dim, ctx.seed)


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
