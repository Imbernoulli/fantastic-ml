"""OverEncoding / Over-Tokenized Transformer.
Huang et al., ICML 2025, arXiv:2501.16975.










"""

_FILE = "nanoGPT/custom_pretrain.py"

_CLASS = '''\
class ConditionalMemory(nn.Module):
    """OverEncoding."""
    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.n_layer = config.n_layer
        self.vocab_size = config.vocab_size
        self.orders = (2, 3)
        rows_total = 5 * config.vocab_size
        self.rows_per_order = rows_total // len(self.orders)
        self.embeds = nn.ModuleList(
            [nn.Embedding(self.rows_per_order, config.n_embd) for _ in self.orders])
        for e in self.embeds:
            nn.init.zeros_(e.weight)
        import torch as _t
        g = _t.Generator().manual_seed(2025)
        self.mult_list = _t.randint(1, 2 ** 30, (len(self.orders), max(self.orders)), generator=g).tolist()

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
        return [self._ngram_hash(idx, order, oi) for oi, order in enumerate(self.orders)]

    def fuse(self, layer_idx, h, idx, rows):
        if layer_idx != 0:
            return None
        out = None
        for e in rows:
            out = e if out is None else out + e
        return out'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 199,
        "end_line": 217,
        "content": _CLASS,
    },
]
