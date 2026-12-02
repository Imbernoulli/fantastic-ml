"""cellplm -- CellPLM (20231027_85M), zero-shot, as OpenProblems runs it.

Wen, Tang, Dai et al., *CellPLM: pre-training of cell language model beyond single
cells*, ICLR 2024.  Port of `openproblems-bio/task_batch_integration@b3da9d64` `src/methods/cellplm/script.py`: `set_seed(24)`,
`CellEmbeddingPipeline(pretrain_prefix="20231027_85M", pretrain_directory=<model>)`,
`pipeline.predict(adata, device="cuda")` on the raw counts, every default (one
inference batch holding every cell, so cells attend to each other as in
pre-training).  The released checkpoint the benchmark uses (`cellplm-ckpt.zip`:
`20231027_85M.best.ckpt` + `.config.json`) is baked in `$CELLREPR_DATA/cellplm`;
the package is cellplm 0.1.0.post2 (PyPI, the component's `pip: cellplm`).

Because CellPLM embeds a cell in the context of the others, the model runs on every
cell `fit` sees (the whole dataset, as the benchmark does) and `embed` returns the
scored cells' rows.  The genes are the benchmark's dataset's (its 2,000 batch-aware
HVGs: log_cp10k + `scib.pp.hvg_batch`, computed in `fit`), passed by Ensembl id (the pipeline matches its
pre-training gene set by Ensembl id; the benchmark's `var_names` are Ensembl ids);
the id of a gene is the staged data's tokeniser panel mapping (`ctx.gene_ens_col`,
`ctx.ens_ids`), so a gene outside that panel is not passed.  DEVIATES: the 512-d
embedding is reduced to the task's 128-d cap by PCA.  Zero trainable parameters;
the forward pass is not charged to the transformer budget (one pass per cell).
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = r'''import os
import subprocess
import sys
import tempfile

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


def reduce_dim(emb, max_dim, seed):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[1] <= max_dim:
        return emb
    k = min(max_dim, emb.shape[0] - 1, emb.shape[1])
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)


def _ensembl_columns(ctx):
    """Columns of ctx.counts with an Ensembl id, and those ids: the benchmark's
    datasets carry the id of every gene (`var.feature_id`); here it is the tokeniser's
    panel (`ctx.gene_ens_col` -> `ctx.ens_ids`), the genes the staged data maps."""
    col = np.asarray(ctx.gene_ens_col)
    keep = np.nonzero(col >= 0)[0]
    return keep, np.asarray(ctx.ens_ids)[col[keep]].astype(str)


def _op_dataset_genes(counts, batch, n_hvgs=2000):
    """The genes of OpenProblems' dataset.h5ad, the method input: log_cp10k, then
    scib.pp.hvg_batch(target_genes=2000) (src/data_processors/process_dataset)."""
    import anndata as ad
    import pandas as pd
    import scanpy as sc
    import scib
    a = ad.AnnData(X=sp.csr_matrix(counts, dtype=np.float32),
                   obs=pd.DataFrame({"batch": pd.Categorical([str(b) for b in np.asarray(batch)])}))
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.var_names = [f"g{i}" for i in range(a.n_vars)]
    if a.n_vars <= n_hvgs:
        return np.arange(a.n_vars, dtype=np.int64)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    hvg = scib.pp.hvg_batch(a, batch_key="batch", target_genes=int(n_hvgs), adataOut=False)
    return np.nonzero(np.asarray(a.var_names.isin(hvg)))[0].astype(np.int64)



class CellRepresentation:
    """Zero-shot CellPLM (Wen et al. 2024), 20231027_85M; whole-dataset inference."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def _embed_all(self, ctx, genes):
        import anndata as ad
        import pandas as pd
        from CellPLM.utils import set_seed
        from CellPLM.pipeline.cell_embedding import CellEmbeddingPipeline
        set_seed(24)
        cols, ens = _ensembl_columns(ctx)
        keep = np.isin(cols, genes)
        cols, ens = cols[keep], ens[keep]
        a = ad.AnnData(X=sp.csr_matrix(ctx.counts[:, cols], dtype=np.float32),
                       obs=pd.DataFrame(index=[f"c{i}" for i in range(ctx.n_cells)]),
                       var=pd.DataFrame(index=ens))
        a.var_names_make_unique()
        model_dir = os.path.join(os.environ.get("CELLREPR_DATA", "/data/cellrepr"), "cellplm")
        pipeline = CellEmbeddingPipeline(pretrain_prefix="20231027_85M",
                                         pretrain_directory=model_dir)
        ctx.log(f"CellPLM on {ctx.n_cells} cells x {a.n_vars} genes (Ensembl-mapped)")
        emb = pipeline.predict(a, device=str(ctx.device) if ctx.device.type == "cuda" else "cpu")
        return emb.float().cpu().numpy()

    def fit(self, ctx):
        self.genes = _op_dataset_genes(ctx.counts, ctx.batch)
        self.emb = self._embed_all(ctx, self.genes)
        self.pos = {int(g): i for i, g in enumerate(np.asarray(ctx.global_index))}

    def embed(self, ctx):
        p = np.asarray([self.pos.get(int(g), -1) for g in np.asarray(ctx.global_index)])
        if (p < 0).any():
            ctx.log("scored cells not all seen by fit: embedding them on their own")
            emb = self._embed_all(ctx, self.genes)
        else:
            emb = self.emb[p]
        return reduce_dim(emb, self.max_dim, ctx.seed)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
