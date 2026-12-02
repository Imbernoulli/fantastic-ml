"""concord -- CONCORD, contrastive learning with dataset-aware and hard-negative sampling.

Zhu, Gartner et al., *Revealing a coherent cell-state landscape across
single-cell datasets with CONCORD*, Nat Biotech (2026); bioRxiv
10.1101/2025.03.13.643146.

PROVENANCE -- faithful, no deviations.
  library   `concord-sc` 1.0.13 = Gartner-Lab/Concord@7c4f3c75383824b85d5cb1989c8cbd3558fa8f02
            (installed in the image at that commit; the method runs from the
            library, nothing is re-implemented here).
  protocol  the authors' own integration-benchmark runs,
            Gartner-Lab/Concord_benchmark@2f00abdf7c1ceb5b84b1f181d43e999adc4f4705
            `notebook/benchmark_pancreasv1.ipynb` and
            `notebook/benchmark_lungv1.ipynb`:
              * counts -> `sc.pp.normalize_total(target_sum=1e4)` -> `sc.pp.log1p`
              * `sc.pp.highly_variable_genes(n_top_genes=5000, flavor="seurat_v3")`
                on that matrix, then subset to the HVGs
              * `concord_hcl` = `run_concord(mode="default", batch_key=<batch>,
                latent_dim=50, p_intra_knn=0.0, clr_beta=1.0, batch_size=64,
                preload_dense=True)` -- `notebook/generate_py_jobs.py` ->
                `concord.benchmarking.run_integration_methods_pipeline` ->
                `concord.utils.integration_methods.run_concord`, which is called
                here directly.  Every other hyperparameter is the library default
                (`Concord.default_params`): 15 epochs, lr 1e-2, schedule_ratio
                0.97, encoder [1000], LayerNorm, element-mask 0.4, feature-mask
                0.3, clr_temperature 0.4, p_intra_domain 1.0, train_frac 1.0.
            HCL is the library's default mode (clr_beta=1.0, p_intra_knn=0.0) and
            the one the README recommends for integration; the benchmark's second
            variant `concord_knn` is not added (one CONCORD arm, its default mode).
  readout   `Concord.predict_adata` on the cells to embed (the library's own call
            for embedding cells with a trained model).  CONCORD's encoder takes
            expression only -- the batch enters through the minibatch sampler, not
            the network -- so the same call embeds the held-out donors of the
            inductive setting without any surgery.
  seed      the task seed (`ctx.seed`), passed as CONCORD's `seed`.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


class CellRepresentation:
    """CONCORD (Zhu et al., Nat Biotech 2026), the authors' scIB-benchmark run."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def _lognorm_adata(self, ctx):
        """counts -> normalize_total(1e4) -> log1p, as the benchmark notebook."""
        import anndata as ad
        import pandas as pd
        import scanpy as sc
        X = sp.csr_matrix(ctx.counts, dtype=np.float32)
        obs = pd.DataFrame(
            {"batch": pd.Categorical(
                [str(ctx.batch_names[i]) for i in np.asarray(ctx.batch)],
                categories=[str(x) for x in np.asarray(ctx.batch_names)])},
            index=[f"cell{i}" for i in range(X.shape[0])])
        var = pd.DataFrame(index=pd.Index(np.asarray(ctx.gene_symbols, dtype=str)))
        a = ad.AnnData(X=X, obs=obs, var=var)
        a.var_names_make_unique()
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        return a

    def fit(self, ctx):
        import tempfile
        import scanpy as sc
        from concord.utils.integration_methods import run_concord
        a = self._lognorm_adata(ctx)
        sc.pp.highly_variable_genes(a, n_top_genes=5000, flavor="seurat_v3", subset=False)
        a = a[:, a.var.highly_variable].copy()
        self.features = list(a.var_names)
        self.model = run_concord(
            a,
            batch_key="batch",
            class_key=None,
            output_key="concord_hcl",
            mode="default",
            seed=int(ctx.seed),
            device=ctx.device,
            save_dir=tempfile.mkdtemp(prefix="concord_"),
            preload_dense=True,
            verbose=False,
            return_corrected=False,
            latent_dim=50,
            batch_size=64,
            p_intra_knn=0.0,
            clr_beta=1.0,
        )
        ctx.log(f"CONCORD trained on {a.n_obs} cells x {a.n_vars} HVGs")

    def embed(self, ctx):
        q = self._lognorm_adata(ctx)
        q = q[:, self.features].copy()
        self.model.predict_adata(q, output_key="concord_hcl")
        emb = np.asarray(q.obsm["concord_hcl"], dtype=np.float32)
        return reduce_dim(emb, self.max_dim, ctx.seed)


def reduce_dim(emb, max_dim, seed):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[1] <= max_dim:
        return emb
    k = min(max_dim, emb.shape[0] - 1, emb.shape[1])
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
