"""scgpt_finetuned -- OpenProblems' scGPT fine-tuning component, on scGPT itself.

Cui, Wang, Maan et al., *scGPT*, Nat Methods 21:1470-1480 (2024).  Port of `openproblems-bio/task_batch_integration@b3da9d64`
`src/methods/scgpt_finetuned/script.py` + `scgpt_functions.py` on the released
whole-human checkpoint (`wanglab/scGPT-human@a24c2377`, the component's default
`scGPT_human`), read through `ctx.scgpt` -- the vendored upstream model code
(bowang-lab/scGPT@cebd6fae model.py / dsbn.py / grad_reverse.py, sha256-pinned), so the
fine-tuning runs in-process and its encoder forwards are charged to the task's budget.
This is a separate arm from `scgpt_ecs_dab` (scGPT's own tutorial recipe, which
stays); the component's settings differ from the tutorial's:

    input           the benchmark's dataset: its 2,000 batch-aware HVGs, raw counts;
                    genes outside the vocabulary dropped; `Preprocessor(filter_gene_by_
                    counts=3, normalize_total=1e4, log1p, subset_hvg=3000 (seurat_v3,
                    batch-aware), binning=51)` -- 3,000 > the dataset's genes, so every
                    remaining gene is kept; `<cls>` + every gene, include_zero_gene.
    model           TransformerModel(do_mvc=True (GEPC), do_dab=True, use_batch_labels=True,
                    domain_spec_batchnorm=True, explicit_zero_prob=True, ecs_threshold=0.8,
                    dropout 0.2, pre_norm=False), pretrained tensors loaded where they match.
    loss            masked MSE + zero NLL + GEPC MSE + GEPC zero NLL + 10 x ECS + 1.0 x DAB.
    optimisation    Adam lr 1e-4 (eps 1e-4, AMP), StepLR(1, 0.9), clip 1.0, batch 64,
                    15 epochs, mask ratio 0.4, per-sequencing-batch mini-batches
                    (SubsetsBatchSampler, intra-subset shuffle), 10% random validation
                    split, the epoch with the lowest validation masked MSE kept.
    readout         `scgpt.tasks.embed_data(adata, best_model_dir, gene_col="feature_name",
                    batch_size=64)`: the best model reloaded into TransformerModel(do_mvc=
                    True, do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False,
                    explicit_zero_prob=False), each cell's non-zero genes + <cls>, binned,
                    <= 1,200 tokens (random down-sampling), the <cls> state L2-normalised.

Protocol: fine-tuned on every cell `fit` sees (the whole dataset, as the benchmark
does); `embed` runs the readout on the scored cells (a cell's readout depends only
on that cell).  15 epochs = 15 encoder forwards per adaptation cell, inside the
30-per-cell budget.  Trainable parameters: the scGPT recipe's own (the same modules as
`scgpt_ecs_dab`), under the cap.  DEVIATES (environment, as in `scgpt_ecs_dab`): torch
attention instead of FlashAttention; masks drawn per mini-batch instead of once per
epoch; readout chunks never mix sequencing batches (DSBN is off at readout, so this
changes nothing there); seurat_v3's batch-aware loess falls back to the batches whose
own fit is not singular (reached only when HVGs are actually selected); the random
validation split is seeded (the component's `train_test_split` is not); the 512-d
embedding is reduced to the task's 128-d cap by PCA.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = r'''import copy
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA


def masked_mse_loss(input, target, mask):
    """scgpt/loss.py::masked_mse_loss."""
    mask = mask.float()
    loss = F.mse_loss(input * mask, target * mask, reduction="sum")
    return loss / mask.sum()


def criterion_neg_log_bernoulli(input, target, mask):
    """scgpt/loss.py::criterion_neg_log_bernoulli (the explicit-zero NLL)."""
    mask = mask.float()
    bernoulli = torch.distributions.Bernoulli(probs=input)
    masked_log_probs = bernoulli.log_prob((target > 0).float()) * mask
    return -masked_log_probs.sum() / mask.sum()


class CellRepresentation:
    """OpenProblems' scgpt_finetuned: scGPT integration fine-tuning, then embed_data."""

    EPOCHS = 15
    BATCH = 64
    LR = 1e-4
    SCHEDULE_RATIO = 0.9
    MASK_RATIO = 0.4
    ECS_THRES = 0.8
    ECS_WEIGHT = 10.0
    DAB_WEIGHT = 1.0
    N_HVG = 3000
    N_BINS = 51
    MASK_VALUE = -1
    PAD_VALUE = -2
    MIN_GENE_COUNTS = 3
    VALID_FRACTION = 0.1
    AMP = True

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])
        self.model = None

    def build(self, spec):
        return None

    # ---- scgpt/preprocess.py::Preprocessor, split in a fit half and a per-cell half
    def _select_genes(self, ctx):
        import anndata as ad
        import pandas as pd
        import scanpy as sc
        ids = ctx.scgpt.gene_ids(ctx.gene_symbols)
        op_genes, _ = _op_dataset(ctx.counts, ctx.batch)
        in_vocab = op_genes[ids[op_genes] >= 0]
        counts = ctx.counts.tocsc()[:, in_vocab].tocsr().astype(np.float32)
        keep = np.nonzero(np.asarray(counts.sum(axis=0)).ravel() >= self.MIN_GENE_COUNTS)[0]
        self.cols = in_vocab[keep]                       # kept columns of ctx.counts
        counts = counts[:, keep]
        adata = ad.AnnData(
            X=counts,
            obs=pd.DataFrame({"batch": pd.Categorical([str(b) for b in ctx.batch])},
                             index=[str(i) for i in range(counts.shape[0])]),
            var=pd.DataFrame(index=[str(i) for i in range(counts.shape[1])]))
        try:
            if self.N_HVG >= adata.n_vars:
                # subset_hvg=3000 on the dataset's <= 2,000 genes keeps every gene
                adata.var["highly_variable"] = True
            else:
                sc.pp.highly_variable_genes(adata, n_top_genes=self.N_HVG, batch_key="batch",
                                            flavor="seurat_v3", subset=False)
        except ValueError as exc:
            # seurat_v3 fits a loess (mean vs variance) per batch; on some batches that
            # fit is singular.  The HVGs are then chosen batch-aware on the batches whose
            # own loess fits; every cell is still trained on.
            fit_ok = []
            for lab in adata.obs["batch"].cat.categories:
                one = adata[adata.obs["batch"] == lab].copy()
                try:
                    sc.pp.highly_variable_genes(one, n_top_genes=self.N_HVG,
                                                flavor="seurat_v3", subset=False)
                    fit_ok.append(lab)
                except ValueError:
                    pass
            ctx.log(f"batch-aware seurat_v3 failed ({exc}); HVGs from the "
                    f"{len(fit_ok)}/{len(adata.obs['batch'].cat.categories)} batches "
                    f"whose own loess fits")
            sub = adata[adata.obs["batch"].isin(fit_ok)].copy()
            sub.obs["batch"] = sub.obs["batch"].cat.remove_unused_categories()
            sc.pp.highly_variable_genes(sub, n_top_genes=self.N_HVG, batch_key="batch",
                                        flavor="seurat_v3", subset=False)
            adata.var["highly_variable"] = sub.var["highly_variable"].to_numpy()
        self.hvg_pos = np.nonzero(adata.var["highly_variable"].to_numpy())[0]
        hvg_ids = ids[self.cols][self.hvg_pos]
        if len(hvg_ids) != min(self.N_HVG, len(self.cols)):
            raise RuntimeError(f"expected {min(self.N_HVG, len(self.cols))} highly variable "
                               f"genes, got {len(hvg_ids)}")
        ctx.log(f"{len(hvg_ids)} genes (dataset genes in the vocabulary with >= "
                f"{self.MIN_GENE_COUNTS} counts)")
        cls_id = ctx.scgpt.vocab["<cls>"]
        self.gene_ids = torch.as_tensor(np.concatenate([[cls_id], hvg_ids]), dtype=torch.long,
                                        device=ctx.device)
        self.pad_id = ctx.scgpt.vocab["<pad>"]

    def _binned_values(self, ctx, seed):
        """normalize_total(1e4) over the kept genes, log1p, subset to the HVGs, bin each
        cell into N_BINS (0 = zero; the non-zero values by within-cell quantile, ties
        spread uniformly).  Returns a (n_cells, 1 + N_HVG) float tensor, <cls> value 0."""
        x = ctx.counts.tocsc()[:, self.cols].tocsr().astype(np.float32)
        total = np.asarray(x.sum(axis=1)).ravel()
        total[total == 0] = 1.0
        dense = x[:, self.hvg_pos].toarray()
        dense = np.log1p(dense / total[:, None] * 1e4)
        rs = np.random.RandomState(seed)
        out = np.zeros((dense.shape[0], 1 + len(self.hvg_pos)), dtype=np.float32)
        edges = np.linspace(0, 1, self.N_BINS - 1)
        for r in range(dense.shape[0]):
            row = dense[r]
            nz = np.nonzero(row)[0]
            if len(nz) == 0:
                continue
            v = row[nz]
            bins = np.quantile(v, edges)
            left = np.digitize(v, bins)
            right = np.digitize(v, bins, right=True)
            digits = np.ceil(rs.rand(len(v)) * (right - left) + left).astype(np.int64)
            out[r, 1 + nz] = digits
        return torch.as_tensor(out, device=ctx.device)

    # ---- scgpt/data_sampler.py::SubsetsBatchSampler as finetune_integration.py sets it
    def _batches(self, members_by_batch, rng, shuffle):
        out = []
        for members in members_by_batch:
            if shuffle:
                members = members[rng.permutation(len(members))]
            for lo in range(0, len(members), self.BATCH):
                out.append(members[lo:lo + self.BATCH])
        return out

    def _mask(self, values):
        """scgpt/tokenizer::random_mask_value: int(L * ratio) positions per cell, among every
        position whose value is not the pad value."""
        b, length = values.shape
        n_mask = int(length * self.MASK_RATIO)
        pick = torch.rand(b, length, device=values.device).argsort(dim=1)[:, :n_mask]
        masked = torch.zeros(b, length, dtype=torch.bool, device=values.device)
        masked.scatter_(1, pick, True)
        return torch.where(masked, torch.full_like(values, self.MASK_VALUE), values)

    def _forward_losses(self, model, vals, batch_codes):
        b = vals.shape[0]
        src = self.gene_ids.unsqueeze(0).expand(b, -1)
        pad_mask = src.eq(self.pad_id)
        in_vals = self._mask(vals)
        bl = batch_codes
        with torch.autocast("cuda", enabled=self.AMP and vals.is_cuda):
            out = model(src, in_vals, src_key_padding_mask=pad_mask, batch_labels=bl,
                        MVC=True, ECS=True)
            masked_pos = in_vals.eq(self.MASK_VALUE)
            mse = masked_mse_loss(out["mlm_output"], vals, masked_pos)
            loss = mse
            loss = loss + criterion_neg_log_bernoulli(out["mlm_zero_probs"], vals, masked_pos)
            loss = loss + masked_mse_loss(out["mvc_output"], vals, masked_pos)
            loss = loss + criterion_neg_log_bernoulli(out["mvc_zero_probs"], vals, masked_pos)
            loss = loss + self.ECS_WEIGHT * out["loss_ecs"]
            loss = loss + self.DAB_WEIGHT * F.cross_entropy(out["dab_output"], bl)
        return loss, mse

    def fit(self, ctx):
        sg = ctx.scgpt
        if sg is None:
            raise RuntimeError("this arm needs ctx.scgpt (the baked scGPT checkpoint)")
        n = int(ctx.n_cells)
        self._select_genes(ctx)
        vals_all = self._binned_values(ctx, ctx.seed)
        batch_all = torch.as_tensor(np.asarray(ctx.batch), dtype=torch.long, device=ctx.device)

        # train / validation split: random 10% held out, no labels involved
        order = ctx.rng.permutation(n)
        n_valid = int(np.ceil(self.VALID_FRACTION * n))
        valid_idx, train_idx = np.sort(order[:n_valid]), np.sort(order[n_valid:])
        codes = np.asarray(ctx.batch)

        def by_batch(idx):
            return [idx[codes[idx] == lab] for lab in np.unique(codes[idx])]

        train_groups, valid_groups = by_batch(train_idx), by_batch(valid_idx)

        model = sg.new_model(
            do_mvc=True, do_dab=True, use_batch_labels=True, num_batch_labels=int(ctx.n_batches),
            domain_spec_batchnorm=True, n_input_bins=self.N_BINS, ecs_threshold=self.ECS_THRES,
            explicit_zero_prob=True, pre_norm=False)
        opt = torch.optim.Adam(model.parameters(), lr=self.LR,
                               eps=1e-4 if self.AMP else 1e-8)
        sched = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=self.SCHEDULE_RATIO)
        scaler = torch.amp.GradScaler("cuda", enabled=self.AMP and ctx.device.type == "cuda")

        epochs = int(min(self.EPOCHS, int(ctx.forward_budget) // n))
        ctx.log(f"{epochs} epochs, {len(train_idx)} train / {len(valid_idx)} validation cells, "
                f"batch {self.BATCH}, {len(train_groups)} sequencing batches")
        best_val, best_model, best_epoch = float("inf"), None, 0
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            tot, cnt = 0.0, 0
            for idx in self._batches(train_groups, ctx.rng, shuffle=True):
                vals = vals_all[torch.as_tensor(idx, device=ctx.device)]
                bl = batch_all[torch.as_tensor(idx, device=ctx.device)]
                loss, mse = self._forward_losses(model, vals, bl)
                model.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
                scaler.step(opt)
                scaler.update()
                tot += float(loss.detach()) * len(idx)
                cnt += len(idx)
            # validation: masked-value MSE on the held-out cells (eval mode: DSBN running stats)
            model.eval()
            vtot, vcnt = 0.0, 0
            with torch.no_grad():
                for idx in self._batches(valid_groups, ctx.rng, shuffle=False):
                    vals = vals_all[torch.as_tensor(idx, device=ctx.device)]
                    bl = batch_all[torch.as_tensor(idx, device=ctx.device)]
                    _, mse = self._forward_losses(model, vals, bl)
                    vtot += float(mse) * len(idx)
                    vcnt += len(idx)
            val = vtot / max(vcnt, 1)
            if val < best_val:
                best_val, best_model, best_epoch = val, copy.deepcopy(model), epoch
            ctx.log(f"epoch {epoch}/{epochs} loss {tot / max(cnt, 1):.4f} valid mse {val:.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s")
            sched.step()
        ctx.log(f"kept epoch {best_epoch} (valid mse {best_val:.4f})")
        self.model = best_model if best_model is not None else model

    @torch.no_grad()
    def embed(self, ctx):
        """scgpt.tasks.embed_data(adata, best_model_dir, gene_col="feature_name",
        batch_size=64): the preprocessed dataset's raw counts on the selected genes,
        non-zero genes + <cls>, binned, <= 1,200 tokens, the fine-tuned encoder without
        batch labels or DSBN, the <cls> state L2-normalised."""
        sg = ctx.scgpt
        vocab = sg.vocab
        cfg = sg.config
        sel = self.cols[self.hvg_pos]
        ids = sg.gene_ids(np.asarray(ctx.gene_symbols)[sel])
        keep = ids >= 0
        counts = sp.csr_matrix(ctx.counts[:, sel[keep]], dtype=np.float32)
        gene_ids = ids[keep]
        model = sg.new_model(n_cls=1, do_mvc=True, do_dab=False, use_batch_labels=False,
                             domain_spec_batchnorm=False, explicit_zero_prob=False,
                             pre_norm=False)
        # embed_data reloads the saved best model into this architecture
        # (load_pretrained: tensors whose name and shape match)
        n_loaded, n_total = _load_matching(model, self.model.state_dict())
        ctx.log(f"readout model: {n_loaded}/{n_total} tensors from the fine-tuned model")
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

def reduce_dim(emb, max_dim, seed):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[1] <= max_dim:
        return emb
    k = min(max_dim, emb.shape[0] - 1, emb.shape[1])
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)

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



def _load_matching(model, state):
    """scgpt/utils/util.py::load_pretrained: copy the tensors whose name and shape match."""
    own = model.state_dict()
    use = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
    own.update(use)
    model.load_state_dict(own)
    return len(use), len(own)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
