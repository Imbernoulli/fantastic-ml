"""mlm_continue -- the foundation model's OWN adaptation objective.

Continued masked-gene-token pretraining of the released Geneformer on the
target dataset.  `GeneformerPretrainer` (ctheodoris/Geneformer@1f7fbae4,
`geneformer/pretrainer.py:578-604`) does not implement a custom masking rule: it
hands its batches to HuggingFace's stock
`DataCollatorForLanguageModeling(mlm=True, mlm_probability=0.15)`, i.e. the
standard 80/10/10 replacement with special tokens excluded.  That is exactly
what `_mask_tokens` reproduces here.  Batch size 12 is Geneformer's own
`per_device_train_batch_size`
(`examples/pretraining_new_model/pretrain_geneformer_w_deepspeed.py`).

DEVIATES on the learning rate: Geneformer's published `lr=1e-3` with 10,000
warm-up steps is a FROM-SCRATCH schedule over three epochs of a 30M-cell corpus.
Applied to a few epochs of a 20-30k-cell dataset it walks away from the
pretrained solution entirely.  This arm uses 1e-4 with a 10% linear warm-up --
the fine-tuning rate scGPT's own integration script uses -- shared with the
other two transformer arms so the three differ only in their objective.

The readout is the released model's own mean-pooled cell embedding.
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import torch
from sklearn.decomposition import PCA


class CellRepresentation:
    """Geneformer's masked-token objective, continued on the target dataset."""

    MASK_PROB = 0.15
    BATCH = 12
    LR = 1e-4
    RANDOM_TARGETS = False

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])
        self.vocab = int(spec["vocab_size"])

    def build(self, spec):
        return None

    def fit(self, ctx):
        enc = ctx.encoder
        enc.train()
        opt = torch.optim.AdamW(enc.parameters(), lr=self.LR, weight_decay=1e-3)
        # Pinned to 8 x the adaptation split, the compute this arm's recipe is
        # sized for.  The shared budget (`ctx.forward_budget`) is larger, for the
        # largest faithful recipe (scGPT's 30 epochs); a published method's
        # recipe must not change when a cap moves.
        budget = min(int(ctx.forward_budget), 8 * int(ctx.n_cells))
        total = max(1, budget // self.BATCH - 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.LR, total_steps=total, pct_start=0.1, anneal_strategy="linear")
        order = ctx.rng.permutation(ctx.n_cells)
        pos, step, loss_sum = 0, 0, 0.0
        while step < total:
            if pos + self.BATCH > ctx.n_cells:
                order = ctx.rng.permutation(ctx.n_cells)
                pos = 0
            idx = order[pos:pos + self.BATCH]
            pos += self.BATCH
            ids, att = ctx.token_batch(idx)
            inp, lab = _mask_tokens(ids, att, ctx.mask_token_id, self.vocab, ctx.rng,
                                    prob=self.MASK_PROB,
                                    random_targets=self.RANDOM_TARGETS)
            out = ctx.encoder(input_ids=inp, attention_mask=att, labels=lab)
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(out.loss.detach())
            step += 1
            if step % 200 == 0:
                ctx.log(f"step {step}/{total} loss {loss_sum / 200:.4f}")
                loss_sum = 0.0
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

def _mask_tokens(ids, att, mask_token_id, vocab_size, rng, prob=0.15, random_targets=False):
    """HuggingFace `DataCollatorForLanguageModeling(mlm=True, mlm_probability=0.15)`,
    which is exactly what `GeneformerPretrainer` hands its batches to
    (geneformer/pretrainer.py): 15% of non-special tokens are selected; 80% of
    those become <mask>, 10% a random token, 10% are left alone; unselected
    positions get label -100.
    """
    labels = ids.clone()
    special = (att == 0)
    prob_matrix = torch.full(labels.shape, prob, device=ids.device)
    prob_matrix.masked_fill_(special, 0.0)
    selected = torch.bernoulli(prob_matrix).bool()
    labels[~selected] = -100
    if random_targets:
        # NULL INTERVENTION: identical compute, identical masking, but the target
        # carries no information about the cell.
        labels[selected] = torch.randint(2, vocab_size, labels[selected].shape,
                                         device=ids.device, dtype=labels.dtype)
    inputs = ids.clone()
    replaced = torch.bernoulli(torch.full(labels.shape, 0.8, device=ids.device)).bool() & selected
    inputs[replaced] = mask_token_id
    randomised = (torch.bernoulli(torch.full(labels.shape, 0.5, device=ids.device)).bool()
                  & selected & ~replaced)
    inputs[randomised] = torch.randint(2, vocab_size, inputs.shape,
                                       device=ids.device, dtype=inputs.dtype)[randomised]
    return inputs, labels


def reduce_dim(emb, max_dim, seed):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[1] <= max_dim:
        return emb
    k = min(max_dim, emb.shape[0] - 1, emb.shape[1])
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
