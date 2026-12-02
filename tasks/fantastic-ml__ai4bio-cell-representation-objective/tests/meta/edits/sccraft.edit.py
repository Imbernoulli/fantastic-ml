"""sccraft -- scCRAFT, anchor-free integration with partially characterised topology.

He et al., *Partially characterized topology guides reliable anchor-free
scRNA-integration*, Communications Biology 8 (2025); bioRxiv
10.1101/2024.10.22.619682.

PROVENANCE -- faithful, no deviations in the method.
  library   `scCRAFT` 1.0.0 = ch2343/scCRAFT@02ed693b173b3ef1375c6c024ae125585d677744
            (installed in the image at that commit; the method runs from the
            library, nothing is re-implemented here): a VAE with a negative-
            binomial likelihood and a batch-conditioned decoder, a batch
            discriminator on the latent (10 discriminator steps per generator
            step, adversarial weight `d_coef` after `warmup_epoch`), a cosine
            reconstruction term (x20) and a within-batch triplet loss whose
            positives/negatives come from two Leiden resolutions, trained on
            batch-balanced minibatches (512 cells per batch per step).
  protocol  the authors' reproducibility notebooks at the same commit,
            `scCRAFT_reproducible/benchmarking_Pancrease.ipynb` and
            `benchmarking_Lung_altas.ipynb`, and the README quick start:
              * `sc.pp.filter_cells(min_genes=300)`, `sc.pp.filter_genes(min_cells=5)`
              * `sc.pp.normalize_per_cell(counts_per_cell_after=1e4)`, `sc.pp.log1p`
              * `sc.pp.highly_variable_genes(n_top_genes=2000, batch_key=<batch>)`, subset
              * `multi_resolution_cluster(resolution1=0.5, method="Leiden")`
                (resolution1=1 on the lung atlas, as in the lung notebook;
                resolution2 = the library default 7)
              * `train_integration_model(batch_key, z_dim=256)` with the library
                defaults epochs=150, d_coef=0.2, kl_coef=0.005, warmup_epoch=50
              * `obtain_embeddings(adata, VAE)`: the library's own readout, the
                encoder's sampled latent reduced to 50 principal components.
  device    the library trains on the CPU (`SCIntegrationModel.device = 'cpu'`)
            and `obtain_embeddings` sends its inputs to CUDA when a GPU exists;
            the trained VAE is moved to that device before the call, so the
            library's own embedding path runs unchanged.
  cells     the cell filter is a training-set filter: the model is trained on
            the cells that pass it, and every cell to be scored is embedded
            (the integration benchmark scores all of them).  On the transductive
            settings the library embeds the whole dataset, as in the notebooks,
            and the scored cells are read from it; where the scored donors were
            never seen (`ctx.inductive`), the batch-free encoder embeds them
            directly, with the HVG panel of the training cells.
  seed      the task seed seeds the global RNGs (the driver); the library then
            reseeds itself exactly as published (`set_seed(22)` before weight
            init, `set_seed(epoch)` per epoch).
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


class CellRepresentation:
    """scCRAFT (He et al., Commun Biol 2025), the authors' benchmark protocol."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    @staticmethod
    def _raw_adata(ctx):
        import anndata as ad
        import pandas as pd
        X = sp.csr_matrix(ctx.counts, dtype=np.float32)
        obs = pd.DataFrame(
            {"batch": pd.Categorical(
                [str(ctx.batch_names[i]) for i in np.asarray(ctx.batch)],
                categories=[str(x) for x in np.asarray(ctx.batch_names)])},
            index=[f"cell{int(g)}" for g in np.asarray(ctx.global_index)])
        obs["batch"] = obs["batch"].cat.remove_unused_categories()
        var = pd.DataFrame(index=pd.Index(np.asarray(ctx.gene_symbols, dtype=str)))
        a = ad.AnnData(X=X, obs=obs, var=var)
        a.var_names_make_unique()
        return a

    @staticmethod
    def _lognorm(a):
        import scanpy as sc
        sc.pp.normalize_per_cell(a, counts_per_cell_after=1e4)
        sc.pp.log1p(a)
        return a

    def fit(self, ctx):
        import scanpy as sc
        from scCRAFT.model import train_integration_model
        from scCRAFT.utils import multi_resolution_cluster
        a = self._raw_adata(ctx)
        a.raw = a
        sc.pp.filter_cells(a, min_genes=300)
        sc.pp.filter_genes(a, min_cells=5)
        self._lognorm(a)
        sc.pp.highly_variable_genes(a, n_top_genes=2000, batch_key="batch")
        a = a[:, a.var["highly_variable"]].copy()
        self.features = list(a.var_names)
        res1 = 1.0 if str(ctx.label).startswith("lung") else 0.5
        multi_resolution_cluster(a, resolution1=res1, method="Leiden")
        self.vae = train_integration_model(a, batch_key="batch", z_dim=256)
        if not ctx.inductive:
            # the whole dataset, embedded below exactly as the notebooks do
            full = self._lognorm(self._raw_adata(ctx))[:, self.features].copy()
            self.full = self._obtain(full)
        ctx.log(f"scCRAFT trained on {a.n_obs} cells x {a.n_vars} HVGs, "
                f"{a.obs['batch'].nunique()} batches, resolution1={res1}")

    def _obtain(self, q):
        from scCRAFT.model import obtain_embeddings
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.vae.to(device)
        with torch.no_grad():
            obtain_embeddings(q, self.vae)
        return q

    def embed(self, ctx):
        names = [f"cell{int(g)}" for g in np.asarray(ctx.global_index)]
        if not ctx.inductive:
            emb = self.full[names].obsm["X_scCRAFT"]
        else:
            q = self._lognorm(self._raw_adata(ctx))[:, self.features].copy()
            emb = self._obtain(q).obsm["X_scCRAFT"]
        return reduce_dim(np.asarray(emb, dtype=np.float32), self.max_dim, ctx.seed)


def reduce_dim(emb, max_dim, seed):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[1] <= max_dim:
        return emb
    k = min(max_dim, emb.shape[0] - 1, emb.shape[1])
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
