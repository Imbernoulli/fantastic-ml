"""Engram, DeepSeek-V4.1-Flash.
DeepSeek-AI, 2026, arXiv:2609.19969.























































"""

_FILE = "nanoGPT/custom_pretrain.py"

_CLASS = '''\
class SinkhornMomentum(torch.optim.Optimizer):
    """Sinkhorn-balanced momentum.
    
    """
    def __init__(self, params, beta=0.95, gamma=0.18, steps=11, tau=1e-3, eps=1e-20, lr_mult=5.0):
        defaults = dict(lr=0.0, lr_mult=lr_mult, beta=beta, gamma=gamma, steps=steps, tau=tau,
                        eps=eps, progress=0.0)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            beta = group["beta"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if len(st) == 0:
                    st["m"] = torch.zeros_like(p, dtype=torch.float32)
                m = st["m"]
                m.mul_(beta).add_(g, alpha=1.0 - beta)
                u = m * beta + g * (1.0 - beta)
                rho = u.norm(dim=1)
                keep = (rho > group["tau"] * rho.mean()).to(u.dtype).unsqueeze(1)
                u = u * keep
                for k in range(1, group["steps"] + 1):
                    if k % 2 == 1:
                        u = u / (u.norm(dim=1, keepdim=True) + group["eps"])
                    else:
                        u = u / (u.norm(dim=0, keepdim=True) + group["eps"])
                n = p.shape[1]
                p.sub_((u * (math.sqrt(n) * group["gamma"] * group["lr"])).to(p.dtype))
        return None


class EngramV41Layer(nn.Module):
    """Conditional-memory module."""
    def __init__(self, n_embd, primes, multipliers, n_head_per_ngram, head_dim, max_ngram):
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
        self.register_buffer("prime_t", torch.tensor(self.primes, dtype=torch.long), persistent=False)
        self.embedding = nn.Embedding(acc, head_dim)
        cols = (max_ngram - 1) * n_head_per_ngram
        self.wkv = nn.Linear(cols * head_dim, 2 * n_embd, bias=False)
        self.q_weight = nn.Parameter(torch.ones(n_embd))
        self.k_weight = nn.Parameter(torch.ones(n_embd))
        self.eps = 1e-20
        self.n_embd = n_embd

    def addresses(self, canon, pad_id):
        B, T = canon.shape
        toks = []
        for s in range(self.max_ngram):
            if s == 0:
                toks.append(canon)
            else:
                t = torch.full_like(canon, pad_id)
                if s < T:
                    t[:, s:] = canon[:, :T - s]
                toks.append(t)
        rolling = toks[0] * self.multipliers[0]
        out = []
        for i in range(1, self.max_ngram):
            rolling = torch.bitwise_xor(rolling, toks[i] * self.multipliers[i])
            a = (i - 1) * self.n_head
            out.append(rolling.unsqueeze(-1) % self.prime_t[a:a + self.n_head].view(1, 1, -1))
        return torch.cat(out, dim=-1) + self.offsets

    def forward(self, h, emb):
        kv = self.wkv(emb.flatten(-2).to(h.dtype))
        key, value = kv.split([self.n_embd, self.n_embd], dim=-1)
        key = key.float()
        hf = h.float()
        w = self.q_weight.float() * self.k_weight.float()
        rstd = torch.rsqrt(hf.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (hf * w * key).sum(-1) * rstd * self.n_embd ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        return (gate.unsqueeze(-1) * value.float()).to(h.dtype)


class ConditionalMemory(nn.Module):
    """Engram conditional memory.
    """
    LAYER_IDS = (1, 4)
    MAX_NGRAM = 4
    N_HEAD_PER_NGRAM = 8
    HEAD_DIM = 64
    TABLE_BASE = 61651
    PAD_TOKEN = 50256
    # np.random.default_rng(10007 * layer_id).integers(0, half_bound, 4) * 2 + 1,
    # half_bound = (2**63 - 1) // 32962 // 2  (inference/engram.py:64-83)
    MULTIPLIERS = {1: (230375209678255, 14549875670123, 108103751273253, 222424405176477),
                   4: (247294751087909, 15144860358893, 221420669392939, 56983049578929)}

    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        lookup = self._compressed_lookup(config.vocab_bytes, config.vocab_size)
        self.register_buffer("canon", torch.tensor(lookup, dtype=torch.long), persistent=False)
        self.pad_id = lookup[self.PAD_TOKEN]
        primes = self._primes()
        self.layers = nn.ModuleDict()
        for L in self.LAYER_IDS:
            self.layers[str(L)] = EngramV41Layer(
                config.n_embd, primes[L], self.MULTIPLIERS[L], self.N_HEAD_PER_NGRAM,
                self.HEAD_DIM, self.MAX_NGRAM)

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
        # EngramLayout.from_args: per layer, per order, heads take the next unused
        # prime above (base - 1), the search restarting at the base for each order
        seen, out = set(), {}
        for L in self.LAYER_IDS:
            per_layer = []
            for _n in range(2, self.MAX_NGRAM + 1):
                cur = self.TABLE_BASE - 1
                for _h in range(self.N_HEAD_PER_NGRAM):
                    c = cur + 1
                    while not (self._is_prime(c) and c not in seen):
                        c += 1
                    seen.add(c)
                    per_layer.append(c)
                    cur = c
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

    def memory_optimizer(self):
        # Memory-owned optimiser.
        return SinkhornMomentum([self.layers[str(L)].embedding.weight for L in self.LAYER_IDS])'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 199,
        "end_line": 217,
        "content": _CLASS,
    },
]
