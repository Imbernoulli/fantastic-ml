"""DeepSeek Engram.
Cheng et al., 2026, arXiv:2601.07372.








































"""

_FILE = "nanoGPT/custom_pretrain.py"

_CLASS = '''\
class EngramLayer(nn.Module):
    """Conditional-memory module."""
    def __init__(self, n_embd, primes, multipliers, n_embed_per_ngram, n_head_per_ngram,
                 kernel_size, max_ngram):
        super().__init__()
        self.primes = list(primes)
        self.multipliers = list(multipliers)
        self.max_ngram = max_ngram
        self.n_head = n_head_per_ngram
        offsets, acc = [], 0
        for p in self.primes:
            offsets.append(acc)
            acc += p
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.embedding = nn.Embedding(acc, n_embed_per_ngram // n_head_per_ngram)
        hidden = (max_ngram - 1) * n_embed_per_ngram
        self.value_proj = nn.Linear(hidden, n_embd)
        self.key_proj = nn.Linear(hidden, n_embd)
        self.norm1 = nn.RMSNorm(n_embd)
        self.norm2 = nn.RMSNorm(n_embd)
        self.conv_norm = nn.RMSNorm(n_embd, eps=1e-5)   # ShortConv norm_eps default
        self.conv = nn.Conv1d(n_embd, n_embd, kernel_size=kernel_size, groups=n_embd,
                              bias=False, padding=(kernel_size - 1) * max_ngram,
                              dilation=max_ngram)
        nn.init.zeros_(self.conv.weight)

    def hashes(self, x, pad_id):
        B, T = x.shape
        shifts = [x]
        for k in range(1, self.max_ngram):
            s = torch.full_like(x, pad_id)
            if k < T:
                s[:, k:] = x[:, :T - k]
            shifts.append(s)
        out = []
        head = 0
        for n in range(2, self.max_ngram + 1):
            mix = shifts[0] * self.multipliers[0]
            for k in range(1, n):
                mix = torch.bitwise_xor(mix, shifts[k] * self.multipliers[k])
            for _j in range(self.n_head):
                out.append(mix % self.primes[head])
                head += 1
        return torch.stack(out, dim=2)

    def addresses(self, canon, pad_id):
        return self.hashes(canon, pad_id) + self.offsets

    def forward(self, h, emb):
        emb = emb.flatten(start_dim=-2)
        key = self.norm1(self.key_proj(emb))
        query = self.norm2(h)
        gate = (key * query).sum(dim=-1) / math.sqrt(h.size(-1))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gate = gate.sigmoid().unsqueeze(-1)
        value = gate * self.value_proj(emb)
        T = value.size(1)
        y = self.conv(self.conv_norm(value).transpose(1, 2))[..., :T]
        y = F.silu(y).transpose(1, 2)
        return value + y


class ConditionalMemory(nn.Module):
    """Engram conditional memory.
    """
    LAYER_IDS = (2, 6)
    MAX_NGRAM = 3
    N_EMBED_PER_NGRAM = 512
    N_HEAD_PER_NGRAM = 8
    KERNEL_SIZE = 4
    TABLE_BASE = 93481
    PAD_TOKEN = 50256
    # np.random.default_rng(0 + 10007 * layer_id).integers(0, half_bound, 3) * 2 + 1,
    # half_bound = (2**63 - 1) // 32962 // 2  (engram_demo_v1.py :180-197)
    MULTIPLIERS = {2: (230000551863745, 111525263008225, 68083694223117),
                   6: (119519950771869, 271430741284107, 32438928893859)}

    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        lookup = self._compressed_lookup(config.vocab_bytes, config.vocab_size)
        self.register_buffer("canon", torch.tensor(lookup, dtype=torch.long), persistent=False)
        self.pad_id = lookup[self.PAD_TOKEN]
        primes = self._primes()
        self.layers = nn.ModuleDict()
        for L in self.LAYER_IDS:
            self.layers[str(L)] = EngramLayer(
                config.n_embd, primes[L], self.MULTIPLIERS[L], self.N_EMBED_PER_NGRAM,
                self.N_HEAD_PER_NGRAM, self.KERNEL_SIZE, self.MAX_NGRAM)

    @staticmethod
    def _is_prime(n):
        if n < 2:
            return False
        if n % 2 == 0:
            return n == 2
        i = 3
        while i * i <= n:
            if n % i == 0:
                return False
            i += 2
        return True

    def _primes(self):
        # engram_demo_v1.py calculate_vocab_size_across_layers: distinct primes
        # searched upward from (table size - 1), shared across layers
        seen, out = set(), {}
        for L in self.LAYER_IDS:
            per_layer = []
            for _n in range(2, self.MAX_NGRAM + 1):
                start = self.TABLE_BASE - 1
                for _h in range(self.N_HEAD_PER_NGRAM):
                    c = start + 1
                    while not (self._is_prime(c) and c not in seen):
                        c += 1
                    seen.add(c)
                    per_layer.append(c)
                    start = c
            out[L] = per_layer
        return out

    @staticmethod
    def _byte_level(raw):
        # GPT-2 bytes_to_unicode: the byte-level BPE string of a token
        keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\\u00a1"), ord("\\u00ac") + 1)) \\
            + list(range(ord("\\u00ae"), ord("\\u00ff") + 1))
        table, n = {}, 0
        for b in range(256):
            if b in keep:
                table[b] = chr(b)
            else:
                table[b] = chr(256 + n)
                n += 1
        return "".join(table[b] for b in raw)

    @staticmethod
    def _normalize(text):
        import re
        import unicodedata
        white = set("\\t\\n\\x0b\\x0c\\r \\x85\\xa0\\u1680\\u2000\\u2001\\u2002\\u2003\\u2004"
                    "\\u2005\\u2006\\u2007\\u2008\\u2009\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000")
        s = unicodedata.normalize("NFKC", text)
        s = unicodedata.normalize("NFD", s)
        s = "".join(c for c in s if unicodedata.category(c) != "Mn")
        s = "".join(c.lower() for c in s)
        s = re.sub(r"[ \\t\\r\\n]+", " ", s)
        if s == " ":
            return s
        a, b = 0, len(s)
        while a < b and s[a] in white:
            a += 1
        while b > a and s[b - 1] in white:
            b -= 1
        return s[a:b]

    def _compressed_lookup(self, vocab_bytes, vocab_size):
        key2new, lookup = {}, []
        for raw in vocab_bytes:
            text = raw.decode("utf-8", errors="replace")
            if "\\ufffd" in text:
                key = self._byte_level(raw)
            else:
                norm = self._normalize(text)
                key = norm if norm else text
            if key not in key2new:
                key2new[key] = len(key2new)
            lookup.append(key2new[key])
        pad = lookup[self.PAD_TOKEN]
        while len(lookup) < vocab_size:      # embedding padding ids never occur in data
            lookup.append(pad)
        return lookup

    def tables(self):
        return [self.layers[str(L)].embedding.weight for L in self.LAYER_IDS]

    def addresses(self, idx):
        canon = self.canon[idx]
        return [self.layers[str(L)].addresses(canon, self.pad_id) for L in self.LAYER_IDS]

    def fuse(self, layer_idx, h, idx, rows):
        if layer_idx not in self.LAYER_IDS:
            return None
        return self.layers[str(layer_idx)](h, rows[self.LAYER_IDS.index(layer_idx)])

    def optim_groups(self):
        # Memory parameter groups.
        return [{"params": [m.embedding.weight for m in self.layers.values()],
                 "lr_mult": 5.0, "weight_decay": 0.0}]'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 199,
        "end_line": 217,
        "content": _CLASS,
    },
]
