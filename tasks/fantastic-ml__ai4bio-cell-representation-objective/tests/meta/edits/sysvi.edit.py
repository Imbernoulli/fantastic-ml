"""sysvi -- sysVI, a conditional VAE with a VampPrior and latent cycle-consistency.

Hrovatin, Moinfar, Zappia, Parikh, Tejada Lapuerta, Lengerich, Kellis & Theis,
*Integrating single-cell RNA-seq datasets with substantial batch effects*
(bioRxiv 10.1101/2023.11.03.565463; BMC Genomics 26, 2025).

PROVENANCE -- faithful, no deviations.
  library   `scvi.external.SysVI` from scvi-tools 1.4.2 (already the image's
            pinned scvi-tools; scverse/scvi-tools tag 1.4.2), the maintained
            implementation the authors moved sysVI into.  The method runs from
            the library, nothing is re-implemented here.
  model     `SysVI(adata)` at the library defaults: `prior="vamp"`,
            `n_prior_components=5`, `n_latent=15`, `n_hidden=256`, `n_layers=2`,
            `dropout_rate=0.1`, `out_var_mode="feature"`, one-hot covariates.
  training  the scvi-tools sysVI tutorial (scverse/scvi-tutorials@38da76c3
            `scrna/sysVI.ipynb`): `model.train(max_epochs=200,
            check_val_every_n_epoch=1, plan_kwargs={"z_distance_cycle_weight": 2})`
            -- the reference-model call of the tutorial; 2 is also the
            library's own default cycle weight (`SysVAE.loss`), which the user
            guide (docs/user_guide/models/sysvi.md) gives as the default that
            "generates decent results in many settings" when no labelled model
            selection is possible, as here.  KL warm-up is forced off by
            `SysVI.train` itself.
  input     sysVI models approximately normal data: the authors' preprocessing
            (theislab/cross_system_integration@e2958d3f
            `notebooks/data/*.py`): `sc.pp.normalize_total(target_sum=1e4)`,
            `sc.pp.log1p`, `sc.pp.highly_variable_genes(n_top_genes=3000,
            flavor="cell_ranger", batch_key=<batch>)`.  Task protocol: the
            authors call this within each system with the sample as
            `batch_key` and then intersect the per-system panels; these
            datasets carry a single batch annotation, which is used as the
            `batch_key`, and the cross-system intersection step is not
            applicable.
  covariate the dataset's batch column is sysVI's `batch_key` (the "system": the
            covariate the cycle-consistency loss corrects).  These datasets carry
            one batch annotation and nothing finer, so there is no
            `categorical_covariate_keys`.
  readout   transductive settings: `get_latent_representation` of the scored
            cells with the trained model.  Inductive setting (task protocol): sysVI cannot embed
            cells of a system it was not trained on (`SysVI.load_query_data`
            forces `transfer_batch=False`, and the tutorial states that
            reference mapping supports new covariate categories "but not ... new
            system categories"), and the scored donors are exactly that.  So, like
            the `harmony` and `scanorama` arms, sysVI then integrates the scored
            cells it is handed, with their own batch labels, using the same call
            and settings as above.
  seed      the task seed (`ctx.seed`) as `scvi.settings.seed`.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


class CellRepresentation:
    """sysVI (Hrovatin, Moinfar et al.) from scvi-tools, at its defaults."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def _lognorm_adata(self, ctx):
        """counts -> normalize_total(1e4) -> log1p, the authors' preprocessing."""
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
        obs["batch"] = obs["batch"].cat.remove_unused_categories()
        a = ad.AnnData(X=X, obs=obs, var=var)
        a.var_names_make_unique()
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        return a

    def _train(self, ctx, a):
        import scvi
        from scvi.external import SysVI
        scvi.settings.seed = int(ctx.seed)
        SysVI.setup_anndata(adata=a, batch_key="batch")
        model = SysVI(adata=a)
        acc = "gpu" if str(ctx.device).startswith("cuda") else "cpu"
        model.train(max_epochs=200, check_val_every_n_epoch=1,
                    plan_kwargs={"z_distance_cycle_weight": 2}, accelerator=acc)
        return model

    def fit(self, ctx):
        import scanpy as sc
        a = self._lognorm_adata(ctx)
        sc.pp.highly_variable_genes(a, n_top_genes=3000, flavor="cell_ranger",
                                    batch_key="batch", subset=False)
        a = a[:, a.var.highly_variable].copy()
        self.features = list(a.var_names)
        self.model = self._train(ctx, a)
        ctx.log(f"sysVI trained on {a.n_obs} cells x {a.n_vars} HVGs, "
                f"{a.obs['batch'].nunique()} systems")

    def embed(self, ctx):
        q = self._lognorm_adata(ctx)[:, self.features].copy()
        if not ctx.inductive:
            emb = self.model.get_latent_representation(adata=q)
            return reduce_dim(np.asarray(emb, dtype=np.float32), self.max_dim, ctx.seed)
        # The scored donors are systems the model never saw, which sysVI cannot
        # encode; integrate the scored cells themselves, as harmony/scanorama do.
        qm = self._train(ctx, q)
        emb = qm.get_latent_representation(adata=q)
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
