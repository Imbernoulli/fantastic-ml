"""uce -- Universal Cell Embeddings (33-layer model), zero-shot, as OpenProblems runs it.

Rosen, Roohani, Agrawal et al., *Universal Cell Embeddings: a foundation model for
cell biology*, bioRxiv 2023.11.28.568918 (2023).  Port of `openproblems-bio/task_batch_integration@b3da9d64`
`src/methods/uce/script.py`, run on the released model files the benchmark uses
(`uce-model-v5.zip`: `33l_8ep_1024t_1280.torch`, `all_tokens.torch`,
`species_offsets.pkl`, `species_chrom.csv`, the human ESM2 protein embeddings),
baked in `$CELLREPR_DATA/uce`, with the UCE code at snap-stanford/UCE@9c416007 (the
component clones the then-current head).  As the component does: the benchmark's
dataset (its 2,000 batch-aware HVGs: log_cp10k + `scib.pp.hvg_batch`, computed in `fit`
on every cell it sees) as raw counts with gene symbols as `var_names`; `process_raw_anndata(skip=True, additional_filter=False)`
(genes without a protein embedding dropped); protein-embedding row indices,
chromosomes and gene starts from `adata_path_to_prot_chrom_starts`; `run_eval` with
the 33-layer model (token_dim 5120, d_hid 5120, output 1280, pad_length 1536,
sample_size 1024, batch_size 25, cls 3, chromosome token offset 143574); the
`X_uce` embedding (1280-d).

The model runs in its own Python process (the image's interpreter, UCE's source on
the path; UCE imports top-level modules named `model`, `utils`, `evaluate`).  A
cell's UCE embedding depends only on that cell (its 1,024 sampled gene tokens), so
only the scored cells are embedded.  DEVIATES: the 1280-d embedding is reduced to
the task's 128-d cap by PCA; Python / NumPy / torch seeded with the run seed for the
gene-token sampling (the component does not seed); the protein-embedding lookup
upper-cases the embedding's gene keys, because UCE's `adata_path_to_prot_chrom_starts`
looks up `k.upper()` and 274 keys are mixed-case ("C10orf105" -> ValueError on any
dataset holding one; every other index is unchanged).  Zero trainable parameters; the
model's forward passes are not charged to the transformer budget (one pass per
scored cell, as for SCimilarity's encoder).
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


UCE_SRC = os.environ.get("TASKRT_UCE_SRC", "/opt/UCE")
UCE_RUNNER = r"""
import os, sys, pickle, random
from argparse import Namespace
import numpy as np, pandas as pd, torch, anndata as ad
work, model_dir, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.chdir(work)
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
from accelerate import Accelerator
from evaluate import run_eval
from data_proc.data_utils import (process_raw_anndata, adata_path_to_prot_chrom_starts,
                                  get_spec_chrom_csv)
species = "human"
model_args = {
    "dir": work + "/", "skip": True, "filter": False, "name": "input",
    "offset_pkl_path": os.path.join(model_dir, "species_offsets.pkl"),
    "spec_chrom_csv_path": os.path.join(model_dir, "species_chrom.csv"),
    "pe_idx_path": os.path.join(work, "input_pe_row_idxs.pt"),
    "chroms_path": os.path.join(work, "input_chroms.pkl"),
    "starts_path": os.path.join(work, "input_starts.pkl"),
}
row = pd.Series(dtype=object)
row.path = "input.h5ad"
row.covar_col = np.nan
row.species = species
processed_adata, num_cells, num_genes = process_raw_anndata(
    row=row, h5_folder_path=model_args["dir"], npz_folder_path=model_args["dir"], scp="",
    skip=model_args["skip"], additional_filter=model_args["filter"], root=model_args["dir"])
pe = torch.load(os.path.join("model_files", "protein_embeddings",
                             "Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt"))
with open(model_args["offset_pkl_path"], "rb") as f:
    species_to_offsets = pickle.load(f)
gene_to_chrom_pos = get_spec_chrom_csv(model_args["spec_chrom_csv_path"])
# upper-cased so the lookup below (k.upper()) finds the 274 mixed-case symbols
# ("C10orf105"); same order, so every other index is unchanged
spec_pe_genes = [g.upper() for g in pe.keys()]
offset = species_to_offsets[species]
pe_row_idxs, dataset_chroms, dataset_pos = adata_path_to_prot_chrom_starts(
    processed_adata, species, spec_pe_genes, gene_to_chrom_pos, offset)
torch.save({model_args["name"]: pe_row_idxs}, model_args["pe_idx_path"])
with open(model_args["chroms_path"], "wb+") as f:
    pickle.dump({model_args["name"]: dataset_chroms}, f)
with open(model_args["starts_path"], "wb+") as f:
    pickle.dump({model_args["name"]: dataset_pos}, f)
args = Namespace(
    token_dim=5120, d_hid=5120, nlayers=33, output_dim=1280, multi_gpu=False,
    token_file=os.path.join(model_dir, "all_tokens.torch"), dir=model_args["dir"],
    pad_length=1536, sample_size=1024, cls_token_idx=3, CHROM_TOKEN_OFFSET=143574,
    chrom_token_right_idx=2, chrom_token_left_idx=1, pad_token_idx=0,
    model_loc=os.path.join(model_dir, "33l_8ep_1024t_1280.torch"), batch_size=25)
accelerator = Accelerator(project_dir=model_args["dir"])
accelerator.wait_for_everyone()
run_eval(adata=processed_adata, name=model_args["name"], pe_idx_path=model_args["pe_idx_path"],
         chroms_path=model_args["chroms_path"], starts_path=model_args["starts_path"],
         shapes_dict={model_args["name"]: (num_cells, num_genes)}, accelerator=accelerator,
         args=args)
emb = ad.read_h5ad(os.path.join(model_args["dir"], "input_uce_adata.h5ad")).obsm["X_uce"]
np.save(os.path.join(work, "emb.npy"), np.asarray(emb, dtype=np.float32))
"""


class CellRepresentation:
    """Zero-shot UCE (Rosen et al. 2023), 33-layer model; embedding of the scored cells."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def fit(self, ctx):
        self.genes = _op_dataset_genes(ctx.counts, ctx.batch)
        ctx.log(f"{len(self.genes)} batch-aware HVGs (the benchmark's dataset genes); no training")

    def embed(self, ctx):
        import anndata as ad
        import pandas as pd
        model_dir = os.path.join(os.environ.get("CELLREPR_DATA", "/data/cellrepr"), "uce")
        work = tempfile.mkdtemp(prefix="taskrt_uce_")
        os.makedirs(os.path.join(work, "model_files"))
        os.symlink(os.path.join(model_dir, "protein_embeddings"),
                   os.path.join(work, "model_files", "protein_embeddings"))
        with open(os.path.join(work, "model_files", "new_species_protein_embeddings.csv"), "w") as f:
            f.write("species,path\n")
        g = self.genes
        a = ad.AnnData(X=sp.csr_matrix(ctx.counts[:, g], dtype=np.float32),
                       obs=pd.DataFrame(index=[f"c{i}" for i in range(ctx.n_cells)]),
                       var=pd.DataFrame(index=[str(s) for s in np.asarray(ctx.gene_symbols)[g]]))
        a.var_names_make_unique()
        a.write_h5ad(os.path.join(work, "input.h5ad"))
        runner = os.path.join(work, "run_uce.py")
        with open(runner, "w") as f:
            f.write(UCE_RUNNER)
        env = dict(os.environ)
        env["PYTHONPATH"] = UCE_SRC + os.pathsep + env.get("PYTHONPATH", "")
        ctx.log(f"UCE on {ctx.n_cells} cells x {a.n_vars} genes")
        subprocess.run([sys.executable, "-u", runner, work, model_dir, str(ctx.seed)],
                       check=True, cwd=work, env=env)
        emb = np.load(os.path.join(work, "emb.npy"))
        if emb.shape[0] != ctx.n_cells:
            raise RuntimeError(f"UCE returned {emb.shape[0]} cells, expected {ctx.n_cells}")
        return reduce_dim(emb, self.max_dim, ctx.seed)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
