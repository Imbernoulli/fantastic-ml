"""Medusa-1 (arXiv:2401.10774): five independent heads on the target's last hidden state.

The reference implementation, its provenance and any deviations are in the
docstring of `CustomBlockHead` below."""

_FILE = "speculative-sampling/taskrt_blockhead.py"

_CONTENT = '''def _submit_len(survival, cost_c):
    """The verification-length rule every reference drafter uses (DSpark's
    hardware-aware prefix scheduler, Algorithm 1, for one request under a
    per-position verification price): admit draft positions in order while the
    expected tokens per unit cost, (1 + sum_{i<=n} S_i) / (1 + c n), still rises.
    `survival` (B, L) is the drafter's own estimate that drafts 1..j are all
    accepted -- a calibrated confidence head where the method has one, else the
    product of its top-1 draft probabilities.  With c = 0 every position is
    submitted."""
    B, L = survival.shape
    n = torch.full((B,), L, dtype=torch.long, device=survival.device)
    if cost_c <= 0:
        return n
    thr = (1.0 + survival.float().cumsum(-1)) / (
        1.0 + cost_c * torch.arange(1, L + 1, device=survival.device).float())
    n = torch.ones(B, dtype=torch.long, device=survival.device)
    alive = torch.ones(B, dtype=torch.bool, device=survival.device)
    for j in range(1, L):
        alive = alive & (thr[:, j] > thr[:, j - 1])
        n = torch.where(alive, torch.full_like(n, j + 1), n)
    return n

from torch.utils.checkpoint import checkpoint as _ckpt


class _ResBlock(nn.Module):
    """medusa/model/medusa_model.py ResBlock: x + SiLU(Linear(x)), Linear zero-initialised."""

    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d)
        torch.nn.init.zeros_(self.linear.weight)
        self.act = nn.SiLU()

    def forward(self, x):
        return x + self.act(self.linear(x))


class _Medusa(nn.Module):
    def __init__(self, d, vocab, n_heads, n_layers, lm_weight):
        super().__init__()
        self.medusa_head = nn.ModuleList([
            nn.Sequential(*([_ResBlock(d)] * n_layers), nn.Linear(d, vocab, bias=False))
            for _ in range(n_heads)])
        with torch.no_grad():       # W2 initialised identically to the target's LM head
            for h in self.medusa_head:
                h[-1].weight.copy_(lm_weight)


def _head_ce(head, h, labels):
    return F.cross_entropy(head(h).float().reshape(-1, head[-1].weight.shape[0]), labels.reshape(-1),
                           ignore_index=-100, reduction="sum")


class CustomBlockHead:
    """Medusa-1 (arXiv:2401.10774): five independent heads on the target's last
    hidden state, head k predicting the token k positions after the next one;
    backbone frozen. FasterDecoding/Medusa (medusa_model.py heads,
    train_legacy.py loss and optimiser); lambda_k = 0.8^k (paper App. B.2)."""

    N_HEADS = 5
    N_LAYERS = 1
    TRAIN_OVERRIDES = {"lr": 1e-3, "warmup_ratio": 0.1, "weight_decay": 0.0, "max_grad_norm": 1.0}

    def build(self, cfg):
        self.cfg = cfg
        self.n = min(self.N_HEADS, int(cfg["block_len"]))
        return _Medusa(cfg["hidden_size"], cfg["vocab"], self.N_HEADS, self.N_LAYERS,
                       cfg["lm_head"].weight.detach()).to(cfg["device"])

    def loss(self, module, batch, aux):
        h = batch["target_last_hidden"][0]                   # (S, d) -- the backbone's hidden states
        ids, lm = batch["input_ids"][0], batch["loss_mask"][0]
        labels = torch.where(lm > 0, ids, torch.full_like(ids, -100))   # assistant tokens only
        S = ids.shape[0]
        total = h.new_zeros((), dtype=torch.float32)
        for i, head in enumerate(module.medusa_head):
            lab = labels[2 + i:]                             # head i at t -> token t + 2 + i
            n = int((lab != -100).sum())
            if n == 0:
                continue
            ce = _ckpt(_head_ce, head, h[:S - 2 - i], lab, use_reentrant=False) / n
            total = total + (0.8 ** (i + 1)) * ce
        return total

    @torch.no_grad()
    def propose(self, module, ctx):
        L, K = self.cfg["block_len"], self.cfg["top_k"]
        lens = ctx["lengths"]
        B = lens.shape[0]
        rows = torch.arange(B, device=lens.device)
        h = ctx["target_last_hidden"][rows, lens - 2]        # state that produced the anchor
        toks, lps = [], []
        for j in range(L):
            head = module.medusa_head[min(j, self.N_HEADS - 1)]
            lp = torch.log_softmax(head(h).float(), -1)
            v, i = torch.topk(lp, K, -1)
            toks.append(i)
            lps.append(v)
        cand, logp = torch.stack(toks, 1), torch.stack(lps, 1)
        n_submit = _submit_len(logp[:, :self.n, 0].exp().cumprod(-1), float(self.cfg["cost_c"]))
        return cand, logp, n_submit
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 166, "end_line": 191,
     "content": _CONTENT},
]
