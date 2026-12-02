"""scgpt_ecs_dab -- scGPT's multi-batch integration fine-tuning, on scGPT itself.

Cui, Wang, Maan et al., *scGPT*, Nat Methods 21:1470-1480 (2024).  Ported from
`bowang-lab/scGPT@cebd6fae` `examples/finetune_integration.py`, run on the released
whole-human checkpoint (`wanglab/scGPT-human@a24c2377`, 51.3 M parameters, vendored in
`Geneformer/taskrt_scgpt.py`, read through `ctx.scgpt`).  The published recipe, all of it:

    preprocessing   keep genes in scGPT's vocabulary; `filter_genes(min_counts=3)`;
                    `normalize_total(1e4)`; `log1p`; 1200 highly variable genes
                    (`seurat_v3`, `batch_key` = the sequencing batch, on the raw counts);
                    bin the log values of each cell into 51 bins (0 = zero, the
                    non-zero values by their within-cell quantile, ties spread by a
                    uniform draw) -- `scgpt/preprocess.py::Preprocessor`.
    input           `<cls>` + all 1200 genes with `include_zero_gene=True`; value 0
                    for `<cls>`; 40% of positions (`mask_ratio=0.4`) get value -1
                    -- `scgpt/tokenizer/gene_tokenizer.py`.
    model           `TransformerModel(do_mvc=True, do_dab=True, use_batch_labels=True,
                    domain_spec_batchnorm=True, explicit_zero_prob=True,
                    ecs_threshold=0.8)`, the pretrained tensors loaded wherever name and
                    shape match (the batch-label embedding, DSBN, the batch-conditioned
                    decoders, the MVC and DAB heads are new).
    loss            masked-value MSE + explicit-zero NLL + MVC MSE + MVC zero-NLL
                    + 10 * ECS + 1.0 * DAB   (CLS is NOT used in this script).
    optimisation    Adam, lr 1e-4, eps 1e-4 (AMP), `StepLR(1, 0.9)` per epoch, gradient
                    clip 1.0, batch 64, 30 epochs, fp16 autocast + GradScaler,
                    dropout 0.2 (the checkpoint's own).
    mini-batches    `per_seq_batch_sample=True`: every mini-batch is drawn from ONE
                    sequencing batch (`SubsetsBatchSampler(intra_subset_shuffle=True,
                    inter_subset_shuffle=False, drop_last=False)`), because DSBN reads
                    `batch_labels[0]` for the whole mini-batch (`model.py:180`).
    selection       10% of the cells are held out (random, no labels); the model with
                    the lowest masked-MSE on them after any epoch is kept.
    readout         the `<cls>` token's final state, L2-normalised
                    (`encode_batch(time_step=0)`, then `/ norm`), DSBN in eval mode.

Every epoch pushes each adaptation cell through the encoder once (90% to train, 10% to
validate), so 30 epochs = 30 forwards per adaptation cell, exactly the task's forward budget.

DEVIATES, each for a reason of this environment and none of it a change of method:
* The embedding is 512-d; the task's contract allows 128, so the readout is reduced by PCA
  (fit on the scored cells' own embedding, unsupervised) -- the same step every other arm
  uses when its encoder is wider than the cap.
* Attention is torch's `nn.MultiheadAttention`, not FlashAttention (not in the image;
  its backward is also nondeterministic).  The released weights' packed `Wqkv` is renamed
  to `in_proj_*`, the same linear map, so the loaded function is unchanged.
* The masked positions are drawn per mini-batch instead of once per epoch for the whole
  split (the same distribution of masks, no epoch-sized copy of the data).
* At readout the cells are chunked WITHIN each sequencing batch.  Upstream chunks a
  batch-sorted array in blocks of 64, so a block that straddles two batches normalises
  all of its cells with the first one's DSBN statistics; chunking within a batch is what
  the DSBN design intends.
* seurat_v3's batch-aware HVG fit is a loess per batch; where that fit is singular for some
  batch (one setting: 3 of its 16 donors), the HVGs are chosen batch-aware on the batches
  whose own loess fits.  Every cell is still trained on; settings where every batch fits
  are unchanged.
* The dataset is the task's settings, so the "batch" is the batch annotation and the
  gene panel is the setting's; no cell type is read anywhere (upstream's `celltype` column
  is only used to score, not to train).
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import copy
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
    """scGPT's integration fine-tuning recipe on the released whole-human scGPT."""

    EPOCHS = 30
    BATCH = 64
    LR = 1e-4
    SCHEDULE_RATIO = 0.9
    MASK_RATIO = 0.4
    ECS_THRES = 0.8
    ECS_WEIGHT = 10.0
    DAB_WEIGHT = 1.0
    N_HVG = 1200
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
        in_vocab = np.nonzero(ids >= 0)[0]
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
        if len(hvg_ids) != self.N_HVG:
            raise RuntimeError(f"expected {self.N_HVG} highly variable genes, got {len(hvg_ids)}")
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
        out = np.zeros((dense.shape[0], 1 + self.N_HVG), dtype=np.float32)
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
        model = self.model
        model.eval()
        vals_all = self._binned_values(ctx, ctx.seed + 1)
        codes = np.asarray(ctx.batch)
        out = np.zeros((ctx.n_cells, int(model.d_model)), dtype=np.float32)
        for lab in np.unique(codes):
            members = np.nonzero(codes == lab)[0]
            for lo in range(0, len(members), self.BATCH):
                idx = members[lo:lo + self.BATCH]
                t_idx = torch.as_tensor(idx, device=ctx.device)
                vals = vals_all[t_idx]
                src = self.gene_ids.unsqueeze(0).expand(len(idx), -1)
                bl = torch.full((len(idx),), int(lab), dtype=torch.long, device=ctx.device)
                with torch.autocast("cuda", enabled=self.AMP and ctx.device.type == "cuda"):
                    hidden = model._encode(src, vals, src.eq(self.pad_id), bl)
                out[idx] = hidden[:, 0, :].float().cpu().numpy()
        out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return reduce_dim(out, self.max_dim, ctx.seed)


def reduce_dim(emb, max_dim, seed):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[1] <= max_dim:
        return emb
    k = min(max_dim, emb.shape[0] - 1, emb.shape[1])
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
