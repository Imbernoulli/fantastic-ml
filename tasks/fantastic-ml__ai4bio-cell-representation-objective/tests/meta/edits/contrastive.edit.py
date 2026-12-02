"""contrastive -- CLEAR's self-supervised contrastive objective.

Han, Cheng, Chen et al., *Self-supervised contrastive learning for integrative
single cell RNA-seq data analysis* (CLEAR), ml4bio/CLEAR@ceda5fa8.  MoCo, not
SimCLR: an online encoder, a momentum encoder (`m=0.999`), a queue of `r=1024`
negatives, InfoNCE at temperature `T=0.2`, and a 128-d representation
(`--low_dim 128`, `--pcl_r 1024`, `--moco-m 0.999`, `--temperature 0.2` in
`CLEAR.py`'s argparse).

Augmentations, ported from `pcl/loader.py:132-262` with CLEAR's own rates: each
is applied with probability `aug_prob = 0.5`, and they are
  * mask 20% of the genes to zero,
  * add Gaussian noise to 80% of the genes -- note the reference passes
    `sigma=0.2` but `random_gaussian_noise` never reads it and hard-codes
    `N(0, 0.5)`; the hard-coded value is what ran, so it is what is used here,
  * "inner swap" 10% of gene pairs within the cell,
  * "cross swap" 25% of genes with those of one other random cell,
  * "cross with many" -- substitute 25% of genes from uniformly random cells.

DEVIATES: CLEAR's encoder is an MLP (`num_genes -> 1024 -> 128`) that is also
its projection head, and it is trained from scratch with SGD
(`lr=5e-3, momentum=0.9, weight_decay=1e-6`).  Here the encoder is the
pretrained transformer -- that is the whole point of the environment -- so the
MLP is replaced by the transformer plus a `hidden -> 1024 -> 128` projection
head matching CLEAR's widths, and the optimiser is AdamW at 1e-4, the same
fine-tuning rate the other two transformer arms use; SGD at 5e-3 does not
fine-tune a pretrained transformer.  The augmented counts are re-encoded
through the FIXED rank-value tokenisation, so the augmentation acts where
CLEAR's does -- on expression -- and the model still sees legal input.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import copy

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA


class _Projector(nn.Module):
    """CLEAR's MLPEncoder widths: hidden -> 1024 -> 128."""

    def __init__(self, d_model, dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, 1024), nn.ReLU(),
                                 nn.Linear(1024, dim), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class CellRepresentation:
    """CLEAR (Han et al. 2022): MoCo InfoNCE over expression augmentations."""

    DIM = 128
    QUEUE = 1024
    MOMENTUM = 0.999
    TEMPERATURE = 0.2
    AUG_PROB = 0.5
    MASK_FRAC = 0.2
    NOISE_FRAC = 0.8
    NOISE_SIGMA = 0.5
    INNER_SWAP = 0.1
    CROSS_SWAP = 0.25
    CROSS_MANY = 0.25
    BATCH = 64
    LR = 1e-4

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return _Projector(int(spec["hidden_size"]), self.DIM)

    # -- CLEAR's augmentations, vectorised over a batch ---------------------
    # They act on log-normalised expression, which is the space CLEAR's own
    # MLP encoder consumes, and the augmented cell is then put back through
    # the FIXED rank-value tokenisation so the transformer sees legal input.
    def _augment(self, L, detected, rng):
        L = L.copy()
        n, g = L.shape
        if rng.random() < self.AUG_PROB:                       # mask 20% of genes
            L[rng.random((n, g)) < self.MASK_FRAC] = 0.0
        if rng.random() < self.AUG_PROB:                       # gaussian noise
            # DEVIATES: CLEAR adds N(0, 0.5) to 80% of ALL genes.  Its encoder
            # is an MLP over the full vector, so turning undetected genes into
            # expressed ones costs it nothing; here the augmented cell is
            # re-ranked, and noising 12k zeros would hand the transformer a
            # sequence of 2048 genes that were never measured.  The noise is
            # therefore applied to the DETECTED genes only.
            m = (rng.random((n, g)) < self.NOISE_FRAC) & detected
            L = L + m * rng.normal(0.0, self.NOISE_SIGMA, size=(n, g))
        if rng.random() < self.AUG_PROB:                       # inner swap 10%
            k = max(1, int(self.INNER_SWAP * g))
            a = rng.integers(0, g, size=(n, k))
            b = rng.integers(0, g, size=(n, k))
            rows = np.repeat(np.arange(n)[:, None], k, axis=1)
            tmp = L[rows, a].copy()
            L[rows, a] = L[rows, b]
            L[rows, b] = tmp
        if rng.random() < self.AUG_PROB:                       # cross swap, one donor
            donor = rng.permutation(n)
            L = np.where(rng.random((n, g)) < self.CROSS_SWAP, L[donor], L)
        if rng.random() < self.AUG_PROB:                       # cross with many
            src = rng.integers(0, n, size=(n, g))
            L = np.where(rng.random((n, g)) < self.CROSS_MANY,
                         L[src, np.arange(g)[None, :]], L)
        return np.clip(L, 0.0, None)

    def _map_matrix(self, ctx):
        """(n_genes x n_panel) 0/1 matrix summing duplicate Ensembl ids -- the
        `sum_ensembl_ids` step of the fixed tokenisation, as one sparse matmul."""
        col = np.asarray(ctx.gene_ens_col)
        keep = np.nonzero(col >= 0)[0]
        return sp.csr_matrix((np.ones(len(keep)), (keep, col[keep])),
                             shape=(len(col), len(ctx.ens_token)))

    def _panel(self, counts_rows, ctx):
        """Log-normalised expression over the tokeniser's gene panel."""
        C = np.asarray(counts_rows.todense(), dtype=np.float64)
        P = np.asarray((self._M.T @ C.T).T, dtype=np.float64)
        tot = C.sum(axis=1)
        tot[tot <= 0] = 1.0
        return np.log1p(P * (ctx.target_sum / tot[:, None])), P > 0

    def _tokenize_panel(self, L, ctx):
        """The FIXED rank-value encoding, applied to an augmented panel."""
        key = np.expm1(L) / np.asarray(ctx.ens_median)[None, :]
        key[L <= 0] = -np.inf
        width = min(int(ctx.max_len), key.shape[1])
        top = np.argsort(-key, axis=1, kind="stable")[:, :width]
        valid = np.take_along_axis(key, top, axis=1) > -np.inf
        ids = np.where(valid, np.asarray(ctx.ens_token)[top], 0).astype(np.int64)
        att = valid.astype(np.int64)
        w = max(1, int(att.sum(axis=1).max()))
        return (torch.from_numpy(ids[:, :w]).to(ctx.device),
                torch.from_numpy(att[:, :w]).to(ctx.device))

    def _encode(self, enc, proj, ids, att, ctx):
        h = enc.bert(input_ids=ids, attention_mask=att).last_hidden_state
        return F.normalize(proj(ctx.mean_pool(h, att)), dim=1)

    def fit(self, ctx):
        enc, proj = ctx.encoder, ctx.extra
        enc.train()
        proj.train()
        key_enc = copy.deepcopy(enc)
        key_proj = copy.deepcopy(proj)
        for p in list(key_enc.parameters()) + list(key_proj.parameters()):
            p.requires_grad_(False)
        params = list(enc.parameters()) + list(proj.parameters())
        opt = torch.optim.AdamW(params, lr=self.LR, weight_decay=1e-3)
        queue = F.normalize(torch.randn(self.QUEUE, self.DIM, device=ctx.device), dim=1)
        qptr = 0
        # each step costs 2 x BATCH encoder forwards (query + key)
        # Pinned to 8 x the adaptation split, the compute this arm's recipe is
        # sized for.  The shared budget (`ctx.forward_budget`) is larger, for the
        # largest faithful recipe (scGPT's 30 epochs); a published method's
        # recipe must not change when a cap moves.
        budget = min(int(ctx.forward_budget), 8 * int(ctx.n_cells))
        total = max(1, budget // (2 * self.BATCH) - 1)
        self._M = self._map_matrix(ctx)
        counts = ctx.counts.tocsr()
        order = ctx.rng.permutation(ctx.n_cells)
        pos, step = 0, 0
        while step < total:
            if pos + self.BATCH > ctx.n_cells:
                order = ctx.rng.permutation(ctx.n_cells)
                pos = 0
            idx = order[pos:pos + self.BATCH]
            pos += self.BATCH
            L, det = self._panel(counts[idx], ctx)
            q_ids, q_att = self._tokenize_panel(self._augment(L, det, ctx.rng), ctx)
            k_ids, k_att = self._tokenize_panel(self._augment(L, det, ctx.rng), ctx)
            q = self._encode(enc, proj, q_ids, q_att, ctx)
            with torch.no_grad():
                for po, pk in zip(enc.parameters(), key_enc.parameters()):
                    pk.mul_(self.MOMENTUM).add_(po.detach(), alpha=1 - self.MOMENTUM)
                for po, pk in zip(proj.parameters(), key_proj.parameters()):
                    pk.mul_(self.MOMENTUM).add_(po.detach(), alpha=1 - self.MOMENTUM)
                k = self._encode(key_enc, key_proj, k_ids, k_att, ctx)
            l_pos = (q * k).sum(1, keepdim=True)
            l_neg = q @ queue.t()
            logits = torch.cat([l_pos, l_neg], dim=1) / self.TEMPERATURE
            target = torch.zeros(logits.shape[0], dtype=torch.long, device=ctx.device)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            with torch.no_grad():
                b = k.shape[0]
                sl = (torch.arange(b, device=ctx.device) + qptr) % self.QUEUE
                queue[sl] = k
                qptr = int((qptr + b) % self.QUEUE)
            step += 1
            if step % 100 == 0:
                ctx.log(f"step {step}/{total} loss {float(loss.detach()):.4f}")
        ctx.log(f"done {step} steps")

    def embed(self, ctx):
        return self._readout(ctx)


    @torch.no_grad()
    def _readout(self, ctx):
        ctx.encoder.eval()
        out = []
        bs = 32
        for lo in range(0, ctx.n_cells, bs):
            idx = np.arange(lo, min(lo + bs, ctx.n_cells))
            ids, att = ctx.token_batch(idx)
            hidden = ctx.encoder.bert(input_ids=ids, attention_mask=att).last_hidden_state
            out.append(ctx.mean_pool(hidden, att).float().cpu().numpy())
        return reduce_dim(np.concatenate(out, axis=0), self.max_dim, ctx.seed)


def reduce_dim(emb, max_dim, seed):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[1] <= max_dim:
        return emb
    k = min(max_dim, emb.shape[0] - 1, emb.shape[1])
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
