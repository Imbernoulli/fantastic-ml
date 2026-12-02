"""scgpt_zeroshot -- the released scGPT, zero-shot, as OpenProblems runs it.

Cui, Wang, Maan, Pang, Luo, Duan & Wang, *scGPT: toward building a foundation model
for single-cell multi-omics using generative AI*, Nat Methods 21:1470-1480
(2024).  Port of `openproblems-bio/task_batch_integration@b3da9d64` `src/methods/scgpt_zeroshot/script.py`, which calls
`scgpt.tasks.embed_data(adata, model_dir, gene_col="feature_name",
batch_size=64, use_fast_transformer=False)` on the dataset's raw counts with the
whole-human checkpoint.  `embed_data` / `get_batch_cell_embeddings`
(bowang-lab/scGPT@cebd6fae `scgpt/tasks/cell_emb.py`) are ported line for line
onto the baked checkpoint (`ctx.scgpt`): genes outside the vocabulary dropped;
per cell the non-zero genes with `<cls>` (value = pad_value) prepended;
`DataCollator(do_padding, do_mlm=False, do_binning=True, max_length=1200,
sampling=True, keep_first_n_tokens=1)` -- 51-bin per-cell quantile binning
(`scgpt/preprocess.py::binning`) and random down-sampling of longer cells to 1,200
tokens; `TransformerModel(n_cls=1, do_mvc=True, do_dab=False,
use_batch_labels=False, domain_spec_batchnorm=False, explicit_zero_prob=False,
pre_norm=False)`; `model._encode` under fp16 autocast; the `<cls>` state,
L2-normalised.

Genes: the benchmark asks for the top 3,000 HVGs by `hvg_score` of its dataset,
whose gene set is the 2,000 batch-aware HVGs, so the model sees exactly those
2,000 genes; they are recomputed here on the cells `fit` sees.

DEVIATES (contract): the 512-d embedding is reduced to the task's 128-d cap with
PCA.  No training: zero trainable parameters, 1 transformer pass per scored cell.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA


class CellRepresentation:
    """Zero-shot scGPT (Cui et al. 2024): <cls> embedding of the released model."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    def fit(self, ctx):
        idx, _ = _op_dataset(ctx.counts, ctx.batch)
        self.hvg = idx
        ctx.log(f"{len(idx)} batch-aware HVGs (the benchmark's dataset genes); no training")

    @torch.no_grad()
    def embed(self, ctx):
        sg = ctx.scgpt
        vocab = sg.vocab
        cfg = sg.config
        symbols = np.asarray(ctx.gene_symbols)[self.hvg]
        ids = np.asarray([vocab.get(str(s), -1) for s in symbols], dtype=np.int64)
        keep = ids >= 0
        ctx.log(f"match {int(keep.sum())}/{len(ids)} genes in the scGPT vocabulary")
        gene_ids = ids[keep]
        counts = sp.csr_matrix(ctx.counts[:, self.hvg[keep]], dtype=np.float32)
        model = sg.new_model(n_cls=1, do_mvc=True, do_dab=False, use_batch_labels=False,
                             domain_spec_batchnorm=False, explicit_zero_prob=False,
                             pre_norm=False)
        model.eval()
        pad_id = vocab[cfg.get("pad_token", "<pad>")]
        pad_value = int(cfg["pad_value"])
        cls_id = vocab["<cls>"]
        max_length, batch_size = 1200, 64
        n = counts.shape[0]
        embs = np.zeros((n, int(cfg["embsize"])), dtype=np.float32)
        dev = next(model.parameters()).device
        for lo in range(0, n, batch_size):
            rows = []
            for i in range(lo, min(lo + batch_size, n)):
                row = counts[i].toarray().ravel()
                nz = np.nonzero(row)[0]
                genes = np.insert(gene_ids[nz], 0, cls_id)
                values = np.insert(row[nz], 0, pad_value)
                rows.append((torch.from_numpy(genes).long(), torch.from_numpy(values).float()))
            max_ori = max(len(g) for g, _ in rows)
            L = max_length if max_ori >= max_length else max_ori
            gs, vs = [], []
            for g, v in rows:
                v[1:] = _binning(v[1:], n_bins=51)
                if len(g) > L:      # DataCollator._sample, keep_first_n_tokens = 1
                    sel = torch.randperm(len(g) - 1)[: L - 1]
                    sel = torch.cat([torch.arange(1), sel + 1], dim=0)
                    g, v = g[sel], v[sel]
                elif len(g) < L:    # DataCollator._pad
                    g = torch.cat([g, torch.full((L - len(g),), pad_id, dtype=g.dtype)])
                    v = torch.cat([v, torch.full((L - len(v),), pad_value, dtype=v.dtype)])
                gs.append(g)
                vs.append(v)
            g = torch.stack(gs).to(dev)
            v = torch.stack(vs).to(dev)
            with torch.cuda.amp.autocast(enabled=True):
                h = model._encode(g, v, src_key_padding_mask=g.eq(pad_id), batch_labels=None)
            embs[lo:lo + len(rows)] = h[:, 0, :].float().cpu().numpy()
        embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
        return reduce_dim(embs, self.max_dim, ctx.seed)


def _digitize(x, bins, side="both"):
    """scgpt/preprocess.py::_digitize (ties spread uniformly at random)."""
    assert x.ndim == 1 and bins.ndim == 1
    left_digits = np.digitize(x, bins)
    if side == "one":
        return left_digits
    right_difits = np.digitize(x, bins, right=True)
    rands = np.random.rand(len(x))
    digits = rands * (right_difits - left_digits) + left_digits
    return np.ceil(digits).astype(np.int64)


def _binning(row, n_bins):
    """scgpt/preprocess.py::binning on a torch row (returns int64 bins)."""
    dtype = row.dtype
    row_np = row.cpu().numpy()
    if row_np.max() == 0:
        return torch.zeros_like(row, dtype=dtype)
    if row_np.min() <= 0:
        non_zero_ids = row_np.nonzero()
        non_zero_row = row_np[non_zero_ids]
        bins = np.quantile(non_zero_row, np.linspace(0, 1, n_bins - 1))
        binned = np.zeros_like(row_np, dtype=np.int64)
        binned[non_zero_ids] = _digitize(non_zero_row, bins)
    else:
        bins = np.quantile(row_np, np.linspace(0, 1, n_bins - 1))
        binned = _digitize(row_np, bins)
    return torch.from_numpy(binned)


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
