"""Qwen3.8-Flash-Next n-gram embedding.
Qwen Team, 2026, arXiv:2608.30320.














































"""

_FILE = "nanoGPT/custom_pretrain.py"

_CLASS = '''\
class QwenRMSNorm(nn.Module):
    """Qwen4ExpTextRMSNorm: computed in float, weight zero-initialised, scaled by 1 + w."""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * (1.0 + self.weight.float())).type_as(x)


class ConditionalMemory(nn.Module):
    """N-gram embedding layer."""
    LAYER = 1
    NGRAM = 3
    HEADS_PER_NGRAM = 8
    VOCAB_BASE = 252293
    DIVISOR = 128
    SEED = 1234
    EOS = 50256
    KERNEL = 4
    MASK64 = 18446744073709551615
    GAMMA = 0x9E3779B97F4A7C15
    M1 = 0xBF58476D1CE4E5B9
    M2 = 0x94D049BB133111EB

    def __init__(self, config):
        super().__init__()
        d = config.n_embd
        self.n_embd = d
        self.heads = (self.NGRAM - 1) * self.HEADS_PER_NGRAM
        sizes, offsets, acc, p = [], [], 0, self.VOCAB_BASE - 1
        for _h in range(self.heads):
            p = self._next_prime(p)
            sizes.append(p)
            offsets.append(acc)
            acc += p
        rows = -(-acc // self.DIVISOR) * self.DIVISOR
        self.register_buffer("head_sizes", torch.tensor(sizes, dtype=torch.long), persistent=False)
        self.register_buffer("head_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.multipliers = self._multipliers(config.vocab_size)
        self.embedding = nn.Embedding(rows, d // self.heads)
        self.key_proj = nn.Linear(d, d, bias=False)
        self.value_proj = nn.Linear(d, d, bias=False)
        self.norm_key = QwenRMSNorm(d)
        self.norm_query = QwenRMSNorm(d)
        self.norm_conv = QwenRMSNorm(d)
        self.conv = nn.Conv1d(d, d, kernel_size=self.KERNEL, groups=d, dilation=self.NGRAM, bias=False)
        self.conv_pad = (self.KERNEL - 1) * self.NGRAM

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

    def _next_prime(self, p):
        p += 1
        while not self._is_prime(p):
            p += 1
        return p

    def _splitmix64(self, v):
        v = (v + self.GAMMA) & self.MASK64
        v = ((v ^ (v >> 30)) * self.M1) & self.MASK64
        v = ((v ^ (v >> 27)) * self.M2) & self.MASK64
        return (v ^ (v >> 31)) & self.MASK64

    def _multipliers(self, vocab):
        half = max(1, (((1 << 63) - 1) // max(vocab, 1)) // 2)
        base = self.SEED + 10007 * 0          # ple_layer_index 0 (the only n-gram layer)
        return [2 * (self._splitmix64((base + self.GAMMA * (i + 1)) & self.MASK64) % half) + 1
                for i in range(self.NGRAM)]

    def init_weights(self):
        nn.init.zeros_(self.conv.weight)
        for n in (self.norm_key, self.norm_query, self.norm_conv):
            nn.init.zeros_(n.weight)

    def _shifted(self, idx, shift):
        # _shift_right_ignore_eos: the token `shift` back, or EOS if that crosses
        # the start of the current document (or of the window)
        B, T = idx.shape
        if shift == 0:
            return idx
        pos = torch.arange(T, device=idx.device)
        eos_pos = torch.where(idx == self.EOS, pos, torch.full_like(idx, -1))
        prev_incl = torch.cummax(eos_pos, dim=1).values
        prev = torch.cat([torch.full_like(idx[:, :1], -1), prev_incl[:, :-1]], dim=1)
        in_seg = pos.unsqueeze(0) - (prev + 1)
        src = (pos - shift).clamp_min(0).unsqueeze(0).expand(B, -1)
        shifted = idx.gather(1, src)
        valid = (in_seg >= shift) & ((pos - shift) >= 0).unsqueeze(0)
        return torch.where(valid, shifted, torch.full_like(idx, self.EOS))

    def tables(self):
        return [self.embedding.weight]

    def addresses(self, idx):
        x = idx.long()
        sh = [self._shifted(x, s) for s in range(self.NGRAM)]
        blocks = []
        for n in range(2, self.NGRAM + 1):
            a = (n - 2) * self.HEADS_PER_NGRAM
            b = a + self.HEADS_PER_NGRAM
            mix = sh[0] * self.multipliers[0]
            for k in range(1, n):
                mix = torch.bitwise_xor(mix, sh[k] * self.multipliers[k])
            ids = torch.remainder(mix.unsqueeze(-1), self.head_sizes[a:b].view(1, 1, -1))
            blocks.append(ids + self.head_offsets[a:b].view(1, 1, -1))
        return [torch.cat(blocks, dim=-1)]

    def fuse(self, layer_idx, h, idx, rows):
        if layer_idx != self.LAYER:
            return None
        emb = rows[0].flatten(-2).to(h.dtype)
        key = self.norm_key(self.key_proj(emb))
        value = self.value_proj(emb)
        query = self.norm_query(h)
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.n_embd)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value
        normed = self.norm_conv(gated)
        y = F.pad(normed.transpose(1, 2), (self.conv_pad, 0))
        y = F.silu(self.conv(y)).transpose(1, 2)
        return gated + y

    def optim_groups(self):
        # Memory parameter groups.
        return [{"params": [self.embedding.weight], "lr_mult": 5.0, "weight_decay": 0.0}]'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 199,
        "end_line": 217,
        "content": _CLASS,
    },
]
