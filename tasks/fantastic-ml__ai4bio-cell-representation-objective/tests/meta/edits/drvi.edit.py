"""drvi -- DRVI, disentangled representation variational inference.

Moinfar & Theis, *Disentangling cellular heterogeneity into interpretable
biological factors through structured latent representations* (first posted as
*Unsupervised Deep Disentangled Representation of Single-Cell Omics*), bioRxiv
10.1101/2024.11.06.622266 (2024; revised 2026).  An scVI-family VAE whose
decoder is additive over latent splits: each latent dimension is decoded
separately and the per-split outputs are aggregated with log-sum-exp, which the
authors show keeps integration quality while making the factors interpretable.

PROVENANCE -- faithful, no deviations in the method.
  library   `drvi-py` 0.2.7 (theislab/DRVI; the model later moved into
            scvi-tools as `scvi.external.DRVI`), installed in the image; the
            method runs from the library, nothing is re-implemented here.
  protocol  the authors' benchmark run on this immune atlas,
            theislab/DRVI_reproducibility@7a764103a88c87bfc9bcfaf19e9fe8a8d1fcc626
            `drvi_notebooks/general/runs.sh` (`--data_keys immune_hvg
            --encoder_dims 128,128 --n_latent 32`) with `drvi_runvis.py`'s
            defaults, and the data preparation of
            `drvi_notebooks/data/immune/data_preparation.py`:
              * counts rounded to integers (`layers['counts'].round()`),
                a log-normalised copy (`normalize_total`, `log1p`) and 2000
                batch-aware HVGs by `hvg_batch(batch_key, target_genes=2000)`
                (`drvi.utils.misc`, the scIB selection)
              * `DRVI.setup_anndata(layer='counts', batch_key, is_count_data=True)`
              * `DRVI(n_latent=32, n_split_latent=32, split_method='split_map',
                split_aggregation='logsumexp', decoder_reuse_weights='everywhere',
                encoder_dims=(128,128), decoder_dims=(128,128),
                covariate_modeling_strategy='one_hot', gene_likelihood='pnb',
                dispersion='gene', encoder_dropout_rate=0.1, use_batch_norm='none',
                use_layer_norm='both', ELU activations, encode/inject covariates off)`
              * `train(max_epochs=400, batch_size=128, early_stopping=False,
                check_val_every_n_epoch=1, plan_kwargs=dict(lr=1e-3,
                weight_decay=1e-6, eps=1e-2, min_kl_weight=0, max_kl_weight=1,
                n_epochs_kl_warmup=400, reduce_lr_on_plateau=False))`
              * readout `get_latent_representation()` (the posterior mean).
            The same run settings are used on every dataset, as the authors do
            across their benchmark datasets.  The authors drop the immune
            atlas's Smart-seq2 study before training; here every cell must be
            embedded, so it stays, with its counts rounded as their preparation
            rounds them.
  inductive DRVI encodes a new batch only through scArches-style surgery, which
            needs `encode_covariates=True` and a different model; where the
            scored donors were never seen (`ctx.inductive`) the model is trained
            on the scored cells with their own batch labels, as the harmony,
            scanorama and sysvi arms are.
  seed      the task seed, as `scvi.settings.seed`.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


class CellRepresentation:
    """DRVI (Moinfar & Theis), the authors' immune-atlas benchmark run."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    @staticmethod
    def _adata(ctx):
        import anndata as ad
        import pandas as pd
        import scanpy as sc
        counts = sp.csr_matrix(ctx.counts, dtype=np.float32)
        counts.data = np.round(counts.data)
        counts.eliminate_zeros()
        obs = pd.DataFrame(
            {"batch": pd.Categorical(
                [str(ctx.batch_names[i]) for i in np.asarray(ctx.batch)],
                categories=[str(x) for x in np.asarray(ctx.batch_names)])},
            index=[f"cell{int(g)}" for g in np.asarray(ctx.global_index)])
        obs["batch"] = obs["batch"].cat.remove_unused_categories()
        var = pd.DataFrame(index=pd.Index(np.asarray(ctx.gene_symbols, dtype=str)))
        a = ad.AnnData(X=counts.copy(), obs=obs, var=var)
        a.var_names_make_unique()
        a.layers["counts"] = counts
        sc.pp.normalize_total(a)
        sc.pp.log1p(a)
        return a

    def _train(self, ctx, a):
        import scvi
        from drvi.model import DRVI
        DRVI.setup_anndata(a, layer="counts", batch_key="batch", is_count_data=True)
        scvi.settings.seed = int(ctx.seed)
        model = DRVI(
            a, n_latent=32, n_split_latent=32, split_method="split_map",
            split_aggregation="logsumexp", decoder_reuse_weights="everywhere",
            encoder_dims=(128, 128), decoder_dims=(128, 128),
            covariate_modeling_strategy="one_hot", gene_likelihood="pnb",
            dispersion="gene", prior="normal", var_activation="exp",
            mean_activation="identity", fill_in_the_blanks_ratio=0.0,
            input_dropout_rate=0.0, encoder_dropout_rate=0.1, decoder_dropout_rate=0.0,
            deeply_inject_covariates=False, encode_covariates=False,
            use_batch_norm="none", use_layer_norm="both", affine_batch_norm="both",
            extra_encoder_kwargs={"activation_fn": torch.nn.ELU},
            extra_decoder_kwargs={"activation_fn": torch.nn.ELU})
        acc = "gpu" if str(ctx.device).startswith("cuda") else "cpu"
        model.train(
            accelerator=acc, max_epochs=400, batch_size=128, early_stopping=False,
            check_val_every_n_epoch=1,
            plan_kwargs=dict(lr=1e-3, weight_decay=1e-6, eps=1e-2, min_kl_weight=0.0,
                             max_kl_weight=1.0, n_epochs_kl_warmup=400,
                             reduce_lr_on_plateau=False))
        return model

    def fit(self, ctx):
        from drvi.utils.misc import hvg_batch
        a = self._adata(ctx)
        self.features = list(hvg_batch(a, batch_key="batch", target_genes=2000, adataOut=False))
        a = a[:, self.features].copy()
        self.model = self._train(ctx, a)
        if not ctx.inductive:
            self.full = dict(zip(a.obs_names, np.asarray(
                self.model.get_latent_representation(), dtype=np.float32)))
        ctx.log(f"DRVI trained on {a.n_obs} cells x {a.n_vars} HVGs")

    def embed(self, ctx):
        names = [f"cell{int(g)}" for g in np.asarray(ctx.global_index)]
        if not ctx.inductive:
            emb = np.stack([self.full[n] for n in names])
        else:
            q = self._adata(ctx)[:, self.features].copy()
            qm = self._train(ctx, q)
            emb = np.asarray(qm.get_latent_representation(), dtype=np.float32)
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
