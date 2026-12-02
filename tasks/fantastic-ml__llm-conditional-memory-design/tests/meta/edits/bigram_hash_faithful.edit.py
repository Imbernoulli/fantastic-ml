"""bigram_hash_faithful.
KellerJordan/modded-nanogpt, record #62.






























"""

_FILE = "nanoGPT/custom_pretrain.py"

_CLASS = '''\
class ConditionalMemory(nn.Module):
    """Bigram-hash memory."""
    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.n_layer = config.n_layer
        self.vocab_size = config.vocab_size
        self.bigram_vocab_size = config.vocab_size * 5
        self.bigram_embed = nn.Embedding(self.bigram_vocab_size, config.n_embd)
        nn.init.zeros_(self.bigram_embed.weight)
        self.bigram_lambdas = nn.Parameter(torch.full((config.n_layer,), 0.1))

    def _bigram_hash(self, idx):
        rand_int_1 = 36313
        rand_int_2 = 27191
        mod = self.bigram_vocab_size - 1
        x = idx.to(torch.int32)
        out = torch.zeros_like(x)
        out[:, 0] = mod
        out[:, 1:] = torch.bitwise_xor(rand_int_1 * x[:, 1:], rand_int_2 * x[:, :-1]) % mod
        return out.long()

    def tables(self):
        return [self.bigram_embed.weight]

    def addresses(self, idx):
        return [self._bigram_hash(idx)]

    def fuse(self, layer_idx, h, idx, rows):
        if layer_idx >= self.n_layer:
            return None
        return self.bigram_lambdas[layer_idx] * rows[0]

    def init_weights(self):
        # Memory-owned initialisation.
        nn.init.zeros_(self.bigram_embed.weight)
        nn.init.constant_(self.bigram_lambdas, 0.1)

    def optim_groups(self):
        # Table parameter group.
        return [{"params": [self.bigram_embed.weight], "lr_mult": 75.0,
                 "weight_decay": 0.1 * 5.0 / 150.0, "betas": (0.75, 0.95)},
                {"params": [self.bigram_lambdas], "lr_mult": 5.0,
                 "weight_decay": 0.0, "betas": (0.9, 0.99)}]'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 199,
        "end_line": 217,
        "content": _CLASS,
    },
]
