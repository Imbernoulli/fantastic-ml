"""scimilarity -- the released SCimilarity encoder, zero-shot.

Heimberg, Kuo, DePianto, Salem, Chang, Lillis, ... & Rood, *A cell atlas foundation
model for scalable search of similar human cells*, Nature 638:1085-1094 (2025).
The released "SCimilarity Models 1.1" encoder (Zenodo 10685499; the encoder files
are baked at `$CELLREPR_DATA/scimilarity`, sha256-checked at image build) and
the authors' package (Genentech/scimilarity, scimilarity 0.4.1).  Port of
`openproblems-bio/task_batch_integration@b3da9d64` `src/methods/scimilarity/script.py`: `CellEmbedding(model_path,
use_gpu=<cuda>)`; raw counts with gene symbols as `var_names`;
`scimilarity.utils.align_dataset(adata, ce.gene_order,
gene_overlap_threshold=5000)`, `consolidate_duplicate_symbols`,
`lognorm_counts`; `ce.get_embeddings(X)` (128-d, the model's latent).

Genes: every gene of the cells, the authors' documented use (their tutorials
align a full count matrix and require 5,000 of the model's 28,231 genes).  The
benchmark's component hands the model only the 2,000 HVGs of its dataset and
lowers the overlap threshold to 0.8 x 2,000 -- a branch its own comment reserves
for "subsampled test datasets" -- so this arm follows the authors there
(DEVIATES from the benchmark's run, in the model's favour).  The aligned
log-normalised matrix is handed to `get_embeddings` in dense chunks of the
library's own 10,000-cell buffer (identical arithmetic; it avoids the library's
zarr-2 type check, which the image's zarr 3 does not provide).  No training:
zero trainable parameters.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


class CellRepresentation:
    """Zero-shot SCimilarity (Heimberg et al. 2025): the released encoder's latent."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def fit(self, ctx):
        ctx.log("no training (zero-shot reference model)")

    @torch.no_grad()
    def embed(self, ctx):
        import anndata as ad
        import pandas as pd
        import taskrt_cellrepr_data as cdata
        from scimilarity.cell_embedding import CellEmbedding
        from scimilarity.utils import align_dataset, consolidate_duplicate_symbols, lognorm_counts
        ce = CellEmbedding(model_path=str(cdata.DATA_ROOT / "scimilarity"),
                           use_gpu=bool(torch.cuda.is_available()))
        X = sp.csr_matrix(ctx.counts, dtype=np.float32)
        a = ad.AnnData(X=X.copy(), layers={"counts": X.copy()},
                       obs=pd.DataFrame(index=[f"c{i}" for i in range(X.shape[0])]))
        a.var_names = pd.Index([str(s) for s in ctx.gene_symbols])
        a = align_dataset(a, ce.gene_order, gene_overlap_threshold=5000)
        a = consolidate_duplicate_symbols(a)
        a = lognorm_counts(a)
        Xa = sp.csr_matrix(a.X)
        parts = [ce.get_embeddings(Xa[i:i + 10000].toarray().astype(np.float32))
                 for i in range(0, Xa.shape[0], 10000)]
        emb = np.concatenate(parts, axis=0)
        ctx.log(f"embedded {emb.shape[0]} cells, latent {emb.shape[1]}")
        return reduce_dim(emb, self.max_dim, ctx.seed)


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
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
