"""seurat_rpca -- Seurat v5 RPCAIntegration (R), as OpenProblems runs it.

Stuart, Butler, Hoffman et al., *Comprehensive integration of single-cell data*, Cell
177:1888-1902 (2019); Hao et al., Seurat v5, Nat Biotechnol (2024).  Port of `openproblems-bio/task_batch_integration@b3da9d64`
`src/methods/seurat_rpca/script.R`: the `normalized` layer as the assay's data,
the dataset's `hvg` genes as VariableFeatures, layers split by batch, ScaleData,
RunPCA, `IntegrateLayers(method = RPCAIntegration, orig.reduction = "pca")` with Seurat's
defaults; embedding output `integrated.rpca`.  DEVIATES: where a setting's 100,000-cell
subsample leaves a batch with <= 30 cells, the component's own `--dims` is set to the
smallest batch size - 1 (Seurat refuses larger dims there; its error message prescribes
exactly this) and its `--k_score` / `--k_filter` and Seurat's `k.weight` are held below that batch size;
elsewhere all three stay unset, as in the component.

Protocol (every OpenProblems port in this task): the method integrates every cell
`fit` sees -- the whole dataset, as the benchmark integrates it -- on the
benchmark's own method input (`openproblems-bio/task_batch_integration@b3da9d64`
src/data_processors/process_dataset: log_cp10k, the 2,000 batch-aware HVGs, the
cell_ranger `hvg` / `hvg_score` columns, `X_pca`), and `embed` returns the scored
cells' rows.  The R body is the component's script with only its I/O replaced
(anndata h5ad -> HDF5 via rhdf5, same matrices), run with `Rscript --vanilla` in
the image's R 4.6.1 (CRAN + Bioconductor 3.23 from a date-pinned snapshot; the
component installs the then-current release).  Added for reproducibility only:
`set.seed(42)` before the method (none of these components seeds R) and the
benchmark's batch factor levels in sorted order (pandas' categorical order).
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = r'''import os
import subprocess
import tempfile

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


# --- shared helpers: OpenProblems' dataset, ported -------------------------
def _op_dataset_full(counts, batch, n_hvgs=2000, n_pcs=50):
    """OpenProblems' method input, `dataset.h5ad` (src/data_processors/process_dataset
    on the log_cp10k normalisation): the 2,000 batch-aware HVGs
    (`scib.pp.hvg_batch(target_genes=2000)`) with layers `counts` and `normalized`
    (`normalize_total(1e4)` + `log1p`), var `hvg` / `hvg_score` (scanpy
    `highly_variable_genes(flavor="cell_ranger", n_top_genes=2000)` on every gene:
    `highly_variable`, `dispersions_norm`) and obsm `X_pca`
    (`sc.pp.pca(normalized, n_comps=50, mask_var=batch_hvg)`)."""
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
        mask = np.ones(a.n_vars, dtype=bool)
    else:
        hvg = scib.pp.hvg_batch(a, batch_key="batch", target_genes=int(n_hvgs), adataOut=False)
        mask = np.asarray(a.var_names.isin(hvg))
    hv = sc.pp.highly_variable_genes(a, n_top_genes=int(n_hvgs), flavor="cell_ranger",
                                     inplace=False)
    x_pca = np.asarray(sc.pp.pca(sp.csr_matrix(a.X), n_comps=int(n_pcs), mask_var=mask,
                                 return_info=False), dtype=np.float64)
    idx = np.nonzero(mask)[0].astype(np.int64)
    norm = sp.csr_matrix(a.X)[:, idx]
    return {
        "idx": idx,
        "normalized": norm,
        "counts": sp.csr_matrix(counts, dtype=np.float32)[:, idx],
        "hvg": np.asarray(hv["highly_variable"].values, dtype=bool)[idx],
        "hvg_score": np.nan_to_num(np.asarray(hv["dispersions_norm"].values,
                                              dtype=np.float64)[idx], nan=-np.inf),
        "X_pca": x_pca,
        "batch": np.asarray([str(b) for b in np.asarray(batch)]),
    }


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


def _transform_pca(corrected):
    """src/data_processors/transform: a feature output (`corrected_counts`) becomes
    the embedding by sc.pp.pca(n_comps=50, use_highly_variable=False, svd_solver="arpack")."""
    import scanpy as sc
    return np.asarray(sc.pp.pca(corrected, n_comps=50, use_highly_variable=False,
                                svd_solver="arpack", return_info=False), dtype=np.float32)


# --- the hand-off to R --------------------------------------------------------
# The component's R body runs in a fresh Rscript (R 4.6.1, CRAN/Bioconductor 3.23
# snapshot pinned by date, baked in the image); the matrices travel as HDF5 (rhdf5).
_R_PRELUDE = r"""
suppressPackageStartupMessages({ library(Matrix); library(rhdf5) })
args <- commandArgs(TRUE); IN <- args[1]; OUT <- args[2]
read_csr <- function(key, nr, nc) {
  # a cells x genes CSR is a genes x cells CSC
  new("dgCMatrix", i = as.integer(h5read(IN, paste0(key, "_indices"))),
      p = as.integer(h5read(IN, paste0(key, "_indptr"))),
      x = as.numeric(h5read(IN, paste0(key, "_data"))), Dim = c(as.integer(nr), as.integer(nc)))
}
genes <- as.character(h5read(IN, "genes"))
cells <- as.character(h5read(IN, "cells"))
batch_levels <- as.character(h5read(IN, "batch_levels"))
batch <- factor(as.character(h5read(IN, "batch")), levels = batch_levels)
hvg <- as.logical(h5read(IN, "hvg"))
hvg_score <- as.numeric(h5read(IN, "hvg_score"))
n_cpus <- as.integer(h5read(IN, "n_cpus"))
set.seed(as.integer(h5read(IN, "seed")))
normalized <- read_csr("norm", length(genes), length(cells))
dimnames(normalized) <- list(genes, cells)
write_cells_x <- function(m) {
  # an embedding (cells x d), rows put back in input order when the method named them
  m <- as.matrix(m)
  if (!is.null(rownames(m))) m <- m[cells, , drop = FALSE]
  h5createFile(OUT); h5write(m, OUT, "emb")
}
write_genes_x_cells <- function(m) {
  # a feature output (genes x cells), columns put back in input order
  m <- as.matrix(m)
  if (!is.null(colnames(m))) m <- m[, cells, drop = FALSE]
  h5createFile(OUT); h5write(t(m), OUT, "emb")
}
"""


def _run_r(body, d, seed, ctx, need_counts=False):
    """Run the component's R body on the dataset `d`; returns the R output as a
    (cells x k) array (an embedding, or the corrected features)."""
    import h5py
    tmp = tempfile.mkdtemp(prefix="taskrt_r_")
    inp, outp, rfile = (os.path.join(tmp, n) for n in ("in.h5", "out.h5", "method.R"))
    n, g = d["normalized"].shape
    with h5py.File(inp, "w") as f:
        for key, mat in (("norm", d["normalized"]),) + ((("counts", d["counts"]),) if need_counts else ()):
            m = sp.csr_matrix(mat, dtype=np.float64)
            m.sort_indices()
            f[key + "_data"] = m.data
            f[key + "_indices"] = m.indices.astype(np.int32)
            f[key + "_indptr"] = m.indptr.astype(np.int64)
        f["genes"] = np.asarray([f"g{i}" for i in range(g)], dtype="S")
        f["cells"] = np.asarray([f"c{i}" for i in range(n)], dtype="S")
        f["batch"] = np.asarray(d["batch"], dtype="S")
        f["batch_levels"] = np.asarray(sorted(set(d["batch"].tolist())), dtype="S")
        f["hvg"] = d["hvg"].astype(np.int32)
        f["hvg_score"] = d["hvg_score"]
        f["X_pca"] = d["X_pca"]
        f["seed"] = np.int32(seed)
        f["n_cpus"] = np.int32(max(1, min(int(os.environ.get("OMP_NUM_THREADS", "8")),
                                          os.cpu_count() or 1)))
    with open(rfile, "w") as f:
        f.write(_R_PRELUDE + body)
    ctx.log(f"Rscript on {n} cells x {g} genes")
    subprocess.run(["Rscript", "--vanilla", rfile, inp, outp], check=True)
    with h5py.File(outp, "r") as f:
        out = np.asarray(f["emb"], dtype=np.float64).T
    for p in (inp, outp, rfile):
        os.remove(p)
    os.rmdir(tmp)
    return out


R_BODY = r"""
suppressPackageStartupMessages(library(Seurat))
seurat_obj <- CreateSeuratObject(CreateAssay5Object(data = normalized))
seurat_obj$batch <- batch
VariableFeatures(seurat_obj) <- genes[hvg]
seurat_obj[["RNA"]] <- split(seurat_obj[["RNA"]], f = seurat_obj$batch)
seurat_obj <- ScaleData(seurat_obj, verbose = FALSE)
# the component's `--dims` (default NULL = Seurat's 30); Seurat refuses dims >= the
# smallest batch, so a setting whose subsample has a batch of <= 30 cells passes
# dims = smallest batch - 1, as Seurat's own error message prescribes
n_min <- min(table(batch)[table(batch) > 0])
dims <- if (n_min <= 30) n_min - 1L else NULL
pca_args <- list(object = seurat_obj, verbose = FALSE)
if (!is.null(dims)) pca_args$npcs <- dims
seurat_obj <- do.call(RunPCA, pca_args)
integrate_args <- list(object = seurat_obj, method = RPCAIntegration, orig.reduction = "pca",
                       new.reduction = "integrated.rpca", verbose = FALSE)
if (!is.null(dims)) {
  integrate_args$dims <- seq_len(dims)
  # the component's --k_score / --k_filter (defaults 30 / 200), held below the smallest batch
  integrate_args$k.score <- min(30L, n_min - 1L)
  integrate_args$k.filter <- min(200L, n_min - 1L)
  integrate_args$k.weight <- min(100L, n_min - 1L)
}
seurat_obj <- do.call(IntegrateLayers, integrate_args)
write_cells_x(Embeddings(seurat_obj, reduction = "integrated.rpca"))
"""


class CellRepresentation(_Transductive):
    """Seurat v5 RPCAIntegration (Stuart et al. 2019) on the benchmark's dataset."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def _integrate(self, ctx):
        d = _op_dataset_full(ctx.counts, ctx.batch)
        ctx.log(f"{len(d['idx'])} batch-aware HVGs, {ctx.n_cells} cells, "
                f"{len(set(d['batch'].tolist()))} batches")
        out = _run_r(R_BODY, d, ctx.seed, ctx, need_counts=False)
        return np.asarray(out, dtype=np.float32)

    def fit(self, ctx):
        self.store(ctx.global_index, self._integrate(ctx))

    def embed(self, ctx):
        emb = self.lookup(ctx.global_index)
        if emb is None:
            ctx.log("scored cells not all seen by fit: integrating them on their own")
            emb = self._integrate(ctx)
        return reduce_dim(emb, self.max_dim, ctx.seed)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
