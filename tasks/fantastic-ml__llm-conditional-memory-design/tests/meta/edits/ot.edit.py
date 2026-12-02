"""Over-Tokenized Transformer.
Huang et al., ICML 2025, arXiv:2501.16975.






























"""

_FILE = "nanoGPT/custom_pretrain.py"

_CLASS = '''\
class ConditionalMemory(nn.Module):
    """Over-Tokenized Transformer."""
    ORDERS = (2, 3)
    MTP_WEIGHT = 0.1

    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.vocab_size = config.vocab_size
        rows_total = 5 * config.vocab_size
        self.rows_per_order = rows_total // len(self.ORDERS)
        self.embeds = nn.ModuleList(
            [nn.Embedding(self.rows_per_order, config.n_embd) for _ in self.ORDERS])
        g = torch.Generator().manual_seed(2025)
        self.mult_list = torch.randint(1, 2 ** 30, (len(self.ORDERS), max(self.ORDERS)), generator=g).tolist()
        # MTP-DS module (DeepSeek-V3 Sec. 2.2) for the next-2 token
        self.mtp_norm_h = nn.RMSNorm(config.n_embd, eps=1e-6)
        self.mtp_norm_e = nn.RMSNorm(config.n_embd, eps=1e-6)
        self.mtp_proj = nn.Linear(2 * config.n_embd, config.n_embd, bias=False)
        self.mtp_block = Block(config)
        self.mtp_out_norm = nn.RMSNorm(config.n_embd, eps=1e-6)
        self._tok = None

    def init_weights(self):
        for e in self.embeds:
            nn.init.zeros_(e.weight)

    def _ngram_hash(self, idx, order, oi):
        mod = self.rows_per_order
        x = idx.to(torch.int64)
        acc = torch.zeros_like(x)
        for j in range(order):
            if j == 0:
                shifted = x
            else:
                shifted = torch.zeros_like(x)
                shifted[:, j:] = x[:, :-j]
            acc = torch.bitwise_xor(acc, self.mult_list[oi][j] * shifted)
        return (acc % mod).long()

    def tables(self):
        return [e.weight for e in self.embeds]

    def addresses(self, idx):
        return [self._ngram_hash(idx, order, oi) for oi, order in enumerate(self.ORDERS)]

    def fuse(self, layer_idx, h, idx, rows):
        if layer_idx != 0:
            return None
        out = None
        for e in rows:
            out = e if out is None else out + e
        self._tok = h + out       # the over-encoded input embedding (token + position + OE)
        return out

    def aux_loss(self, h, idx, targets, backbone, rows):
        tok = self._tok
        if tok is None or idx.size(1) < 3:
            return None
        hh = self.mtp_norm_h(h[:, :-1])
        ee = self.mtp_norm_e(tok[:, 1:])
        z = self.mtp_proj(torch.cat([hh, ee], dim=-1))
        z = self.mtp_block(z)
        logits = backbone["head"](self.mtp_out_norm(z))
        tgt = targets[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-1)
        return self.MTP_WEIGHT * loss'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 199,
        "end_line": 217,
        "content": _CLASS,
    },
]
