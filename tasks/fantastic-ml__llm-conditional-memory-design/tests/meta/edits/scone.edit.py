"""SCONE.
Yu et al., Scaling Embedding Layers in Language Models, NeurIPS 2025, arXiv:2502.01637.
































"""

_FILE = "nanoGPT/custom_pretrain.py"

_CLASS = '''\
class ConditionalMemory(nn.Module):
    """SCONE conditional memory."""
    S = 1000000
    KMAX = 4
    N_LAYER_F = 12
    KEY_BASE = 50304
    CHUNK = 65536

    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.blocks = nn.ModuleList([Block(config) for _ in range(self.N_LAYER_F)])
        self.fpos = nn.Embedding(self.KMAX, config.n_embd)
        self.bb = None
        self.cache = None
        self.orders = []
        stats = config.ngram_stats
        if stats is None:
            return
        orders = sorted(n for n in stats if 2 <= n <= self.KMAX)
        counts = torch.cat([stats[n][1] for n in orders])
        order_of = torch.cat([torch.full((len(stats[n][1]),), n, dtype=torch.long) for n in orders])
        rank_of = torch.cat([torch.arange(len(stats[n][1])) for n in orders])
        top = torch.argsort(-counts, stable=True)[:self.S]
        base = 0
        for n in orders:
            sel = rank_of[top[order_of[top] == n]]
            grams = stats[n][0][torch.sort(sel).values]
            key = torch.zeros(len(grams), dtype=torch.long)
            for j in range(n):
                key = key * self.KEY_BASE + grams[:, j]
            key, perm = torch.sort(key)
            self.register_buffer("keys%d" % n, key, persistent=False)
            self.register_buffer("grams%d" % n, grams[perm].contiguous(), persistent=False)
            self.orders.append((n, base))
            base += len(key)
        self.n_fgrams = base

    def bind_backbone(self, backbone):
        self.bb = backbone

    def _embed_fgrams(self, grams):
        n = grams.size(1)
        z = self.bb["embed"](grams) + self.fpos.weight[:n]
        for blk in self.blocks:
            z = blk(z)
        return z[:, -1]

    def _match(self, idx):
        """Per order n (ascending): (mask of positions whose longest f-gram has length n, row in keys_n)."""
        x = idx.to(torch.int64)
        B, T = x.shape
        found = []
        for n, base in self.orders:
            keys = self.get_buffer("keys%d" % n)
            key = torch.zeros_like(x)
            for j in range(n):
                sh = torch.zeros_like(x)
                k = n - 1 - j
                if k < T:
                    sh[:, k:] = x[:, :T - k]
                key = key * self.KEY_BASE + sh
            pos = torch.searchsorted(keys, key).clamp(max=keys.numel() - 1)
            ok = keys[pos] == key
            ok[:, :n - 1] = False
            found.append((n, base, ok, pos))
        longest = torch.zeros_like(x)
        for n, base, ok, pos in found:
            longest = torch.where(ok, torch.full_like(x, n), longest)
        return [(n, base, ok & (longest == n), pos) for n, base, ok, pos in found]

    def eval_prepare(self):
        if not self.orders:
            return
        dev = self.fpos.weight.device
        cache = torch.zeros(self.n_fgrams, self.n_embd, device=dev)
        for n, base in self.orders:
            grams = self.get_buffer("grams%d" % n)
            for s in range(0, grams.size(0), self.CHUNK):
                g = grams[s:s + self.CHUNK].to(dev)
                cache[base + s: base + s + g.size(0)] = self._embed_fgrams(g).float()
        self.cache = cache

    def fuse(self, layer_idx, h, idx):
        if layer_idx != 0 or not self.orders:
            return None
        tok = self.bb["embed"](idx)
        e = tok
        for n, base, mask, pos in self._match(idx):
            if self.cache is not None and not self.training:
                out = F.embedding(pos + base, self.cache).to(tok.dtype)
            else:
                u, inv = torch.unique(torch.where(mask, pos, torch.full_like(pos, -1)), return_inverse=True)
                grams = self.get_buffer("grams%d" % n)[u.clamp(min=0)]
                out = self._embed_fgrams(grams).to(tok.dtype)[inv]
            e = torch.where(mask.unsqueeze(-1), out, e)
        return e - tok

    def memory_param_count(self):
        return sum(p.numel() for p in self.parameters())'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 186,
        "end_line": 206,
        "content": _CLASS,
    },
]
