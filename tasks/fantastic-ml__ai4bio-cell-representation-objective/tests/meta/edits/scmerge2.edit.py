"""scmerge2 -- scMerge2 (R), as OpenProblems runs it.

Lin, Ghazanfar, Wang et al., *scMerge leverages factor analysis, stable expression,
and pseudoreplication to merge multiple single-cell RNA-seq datasets*, PNAS 116:9775
(2019); Lin, Cao et al., scMerge2, Nat Commun 14:4272 (2023).  Port of `openproblems-bio/task_batch_integration@b3da9d64`
`src/methods/scmerge2/script.R`, unsupervised (`cell_type_aware = FALSE`, the
default): the 1,000 most stably expressed genes by `scSEGIndex` as negative
controls, `scMerge2(exprsMat = normalized, batch, cellTypes = NULL, ctl,
use_bsparam = RandomParam())`, then `runPCA(t(newY), rank = 50, RandomParam())` of
the corrected matrix; embedding output (50 dimensions).  Workers: the sandbox's
CPUs.  DEVIATES (documented adaptation, label-free): `scSEGIndex` keeps only genes
with at most 80% zeros (hard-coded) and refuses when fewer than 100 of its input
genes pass.  When that happens on the 2,000-gene method input, the stable genes are
ranked by `scSEGIndex` over all of the dataset's genes instead (same QC, same
statistics; its 80% threshold untouched), those control genes join the matrix
scMerge2 adjusts, and the embedding is the PCA of the corrected method-input genes
(`return_subset_genes`).  Wherever the component's own call runs, nothing changes.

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
    norm_all = sp.csr_matrix(a.X)
    norm = norm_all[:, idx]
    return {
        "idx": idx,
        "normalized": norm,
        "normalized_all": norm_all,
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


def _run_r(body, d, seed, ctx, need_counts=False, extra=None):
    """Run the component's R body on the dataset `d`; returns the R output as a
    (cells x k) array (an embedding, or the corrected features).  `extra` maps a key
    to (cells x genes matrix, gene names), written as `<key>_*` and `<key>_genes`."""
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
        for key, (mat, names) in (extra or {}).items():
            m = sp.csr_matrix(mat, dtype=np.float64)
            m.sort_indices()
            f[key + "_data"] = m.data
            f[key + "_indices"] = m.indices.astype(np.int32)
            f[key + "_indptr"] = m.indptr.astype(np.int64)
            f[key + "_genes"] = np.asarray(names, dtype="S")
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
bpparam <- BiocParallel::MulticoreParam(workers = n_cpus)
exprs_mat <- methods::as(normalized, "CsparseMatrix")
broad <- "seg_genes" %in% h5ls(IN)$name
seg_df <- tryCatch(
  scMerge::scSEGIndex(exprs_mat = exprs_mat, BPPARAM = bpparam),
  error = function(e) {
    if (broad && grepl("Not enough gene pass the QC", conditionMessage(e), fixed = TRUE)) NULL else stop(e)
  })
if (is.null(seg_df)) {
  # adaptation: fewer than 100 method-input genes pass scSEGIndex's QC, so the stable
  # genes are ranked over the dataset's genes (every gene the QC could keep is in `seg`)
  message("scSEGIndex: too few method-input genes pass its QC; ranking stable genes over all genes")
  seg_genes <- as.character(h5read(IN, "seg_genes"))
  seg_mat <- read_csr("seg", length(seg_genes), length(cells))
  dimnames(seg_mat) <- list(seg_genes, cells)
  seg_df <- scMerge::scSEGIndex(exprs_mat = seg_mat, BPPARAM = bpparam)
  seg_df <- seg_df[order(seg_df$segIdx, decreasing = TRUE), , drop = FALSE]
  ctl <- rownames(seg_df)[seq_len(min(1000L, nrow(seg_df)))]
  add <- setdiff(ctl, rownames(exprs_mat))
  message(length(ctl), " control genes, ", length(add), " of them outside the method input")
  out <- scMerge::scMerge2(
    exprsMat = methods::as(rbind(exprs_mat, seg_mat[add, , drop = FALSE]), "CsparseMatrix"),
    batch = as.character(batch),
    cellTypes = NULL,
    ctl = ctl,
    use_bpparam = bpparam,
    use_bsparam = BiocSingular::RandomParam(),
    return_subset = TRUE,
    return_subset_genes = genes,
    verbose = TRUE
  )
  newY <- out$newY
  if (!is.null(rownames(newY))) newY <- newY[genes, , drop = FALSE]
  stopifnot(nrow(newY) == length(genes))
} else {
  seg_df <- seg_df[order(seg_df$segIdx, decreasing = TRUE), , drop = FALSE]
  ctl <- rownames(seg_df)[seq_len(min(1000L, nrow(seg_df)))]
  out <- scMerge::scMerge2(
    exprsMat = exprs_mat,
    batch = as.character(batch),
    cellTypes = NULL,
    ctl = ctl,
    use_bpparam = bpparam,
    use_bsparam = BiocSingular::RandomParam(),
    verbose = TRUE
  )
  newY <- out$newY
}
stopifnot(ncol(newY) == length(cells))
if (!is.null(colnames(newY))) newY <- newY[, cells, drop = FALSE]
corrected <- t(newY)
n_dim <- min(50L, min(dim(corrected)) - 1L)
embedding <- BiocSingular::runPCA(corrected, rank = n_dim, center = TRUE, scale = FALSE,
                                  BSPARAM = BiocSingular::RandomParam(), BPPARAM = bpparam)$x
rownames(embedding) <- cells
write_cells_x(embedding)
"""


def _zero_frac(m):
    """Per-gene fraction of cells with a zero, as scSEGIndex's rowMeans(x == 0)."""
    m = sp.csc_matrix(m)
    nz = np.diff(m.indptr) - np.asarray([(m.data[a:b] == 0).sum() for a, b in
                                         zip(m.indptr[:-1], m.indptr[1:])])
    return (m.shape[0] - nz) / m.shape[0]


def _qc_pass(m):
    """Genes scSEGIndex keeps: at most 80% zeros."""
    return np.nonzero(_zero_frac(m) <= 0.8)[0]


class CellRepresentation(_Transductive):
    """scMerge2 (Lin et al. 2019/2023), stably-expressed-gene controls, PCA 50."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def _integrate(self, ctx):
        d = _op_dataset_full(ctx.counts, ctx.batch)
        ctx.log(f"{len(d['idx'])} batch-aware HVGs, {ctx.n_cells} cells, "
                f"{len(set(d['batch'].tolist()))} batches")
        extra = None
        if _qc_pass(d["normalized"]).size < 100:
            # scSEGIndex will refuse the method input: hand R every gene its QC could
            # keep (at most 85% zeros, a superset of its 80% rule, which R re-applies)
            keep = np.nonzero(_zero_frac(d["normalized_all"]) <= 0.85)[0]
            hvg_pos = {int(g): j for j, g in enumerate(d["idx"])}
            names = [f"g{hvg_pos[int(k)]}" if int(k) in hvg_pos else f"s{int(k)}" for k in keep]
            ctx.log(f"{_qc_pass(d['normalized']).size} method-input genes pass scSEGIndex's QC; "
                    f"passing {keep.size} genes for the stable-gene ranking")
            extra = {"seg": (d["normalized_all"][:, keep], names)}
        out = _run_r(R_BODY, d, ctx.seed, ctx, need_counts=False, extra=extra)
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
