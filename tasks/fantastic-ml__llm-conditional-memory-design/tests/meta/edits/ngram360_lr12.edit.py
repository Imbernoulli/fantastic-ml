"""ngram360_lr12: the hashed n-gram table of modded-nanogpt record 92 (ngram360) at learning rate 1.2e-3.

A training-recipe variant of ngram360, not a separately published method. The memory is
edits/ngram360.edit.py unchanged (its region op is reproduced byte-identically below); the only
difference is the open learning-rate value on the template's CONFIG_OVERRIDES line:

    ngram360:        CONFIG_OVERRIDES = {}
    ngram360_lr12:   CONFIG_OVERRIDES = {'learning_rate': 0.0012}

Peak learning rate 1.2e-3 instead of the fixed recipe's 6e-4 (min_lr follows as lr / 10); the
schedule shape, batch, steps and token budget are the fixed recipe's. ngram360's memory-owned
optimiser groups scale with the scheduled rate (their lr_mult), as in ngram360. The learning-rate
value is open to every method. No value was tuned for this arm.
"""

"""ngram360.
KellerJordan/modded-nanogpt, record 92.
















































"""

_FILE = "nanoGPT/custom_pretrain.py"

_CLASS = '''\
class RowSparseAdam(torch.optim.Optimizer):
    """Row-sparse Adam.
    """
    def __init__(self, params, beta2=0.95, eps=1e-10, wd=0.1 / 150.0, wd_mul=5.0,
                 wd_mul_p4=10.0, switch=336.0 / 1194.0, lr_mult=70.0):
        defaults = dict(lr=0.0, lr_mult=lr_mult, beta2=beta2, eps=eps, wd=wd, wd_mul=wd_mul,
                        wd_mul_p4=wd_mul_p4, switch=switch, progress=0.0)
        super().__init__(params, defaults)
        self.t = 0
        self.events = 0

    @torch.no_grad()
    def step(self, closure=None):
        t = self.t
        self.t = t + 1
        for group in self.param_groups:
            p4 = group["progress"] >= group["switch"]
            event = (t % 4 == 3) if p4 else (t % 2 == 1)
            beta2 = group["beta2"] ** 2 if p4 else group["beta2"]
            wd_mul = group["wd_mul_p4"] if p4 else group["wd_mul"]
            if event:
                self.events = self.events + 1
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if len(st) == 0:
                    st["acc"] = torch.zeros_like(p, dtype=torch.float32)
                    st["v"] = torch.zeros(p.shape[0], dtype=torch.float32, device=p.device)
                st["acc"].add_(p.grad.float())
                if not event:
                    continue
                g = st["acc"]
                v = st["v"]
                v.mul_(beta2).add_(g.square().mean(dim=1), alpha=1.0 - beta2)
                step_size = group["lr"] * (1.0 - beta2 ** self.events) ** 0.5
                u = g / (v.sqrt().unsqueeze(1) + group["eps"]) * step_size
                decay = group["lr"] * group["wd"] * wd_mul
                u = u + torch.where(u * p > 0, p * decay, torch.zeros_like(p))
                p.sub_(u.to(p.dtype))
                g.zero_()
        return None


class ConditionalMemory(nn.Module):
    """Hashed n-gram memory."""
    TABLE_ROWS = 216260
    SIGN_ROWS = 8192
    INJECT = (0, 1, 4, 5, 9)
    VE_LAYERS = (1, 2, 8, 10)
    VE_GATE_CH = 6

    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.n_head = config.n_head
        self.vocab_size = config.vocab_size
        self.half = self.TABLE_ROWS // 2
        self.table = nn.Parameter(torch.zeros(self.TABLE_ROWS, config.n_embd))
        g = torch.Generator().manual_seed(360)
        self.register_buffer("sign_pool", torch.randn(self.SIGN_ROWS, config.n_embd, generator=g).sign(),
                             persistent=False)
        self.gates = nn.Parameter(torch.full((len(self.INJECT),), 0.05))
        self.value_embed = nn.Parameter(torch.zeros(config.vocab_size, config.n_embd))
        self.ve_gate = nn.Parameter(torch.zeros(len(self.VE_LAYERS), config.n_head, 2 * self.VE_GATE_CH))
        self._x0 = None

    def init_weights(self):
        nn.init.zeros_(self.table)
        nn.init.normal_(self.value_embed, mean=0.0, std=0.01)
        nn.init.zeros_(self.ve_gate)
        nn.init.constant_(self.gates, 0.05)

    def _rows_and_signs(self, idx):
        x = idx.to(torch.int32)
        half = self.half
        bmod = half - 1
        tmod = self.TABLE_ROWS - half - 1
        B, T = x.shape
        bi = x.clone()
        bi[:, 0] = bmod
        bi[:, 1] = torch.remainder(torch.bitwise_xor(36313 * x[:, 1], 27191 * bi[:, 0]), bmod)
        bi[:, 2:] = torch.remainder(torch.bitwise_xor(36313 * x[:, 2:], 27191 * x[:, 1:-1]), bmod)
        tri = torch.full_like(x, half + tmod)
        tri[:, 2:] = torch.remainder(torch.bitwise_xor(torch.bitwise_xor(17351 * x[:, 2:], 60961 * x[:, 1:-1]),
                                                       45259 * x[:, :-2]), tmod) + half
        mask = self.SIGN_ROWS - 1
        sb = torch.zeros_like(x)
        sb[:, 1:] = torch.bitwise_and(torch.bitwise_xor(30011 * x[:, :-1], 48271 * x[:, 1:]), mask)
        st = torch.zeros_like(x)
        st[:, 2:] = torch.bitwise_and(torch.bitwise_xor(torch.bitwise_xor(26801 * x[:, :-2], 39779 * x[:, 1:-1]),
                                                        58699 * x[:, 2:]), mask)
        return bi.long(), tri.long(), sb.long(), st.long()

    def tables(self):
        # the n-gram table, the fixed sign pool and the value-embedding plane:
        # all three are read at rows computed from the token ids alone
        return [self.table, self.sign_pool, self.value_embed]

    def addresses(self, idx):
        bi, tri, sb, st = self._rows_and_signs(idx)
        return [torch.stack([bi, tri], dim=-1), torch.stack([sb, st], dim=-1), idx]

    def fuse(self, layer_idx, h, idx, rows):
        if layer_idx not in self.INJECT:
            return None
        if layer_idx == self.INJECT[0]:
            t, s = rows[0], rows[1]
            self._x0 = t[:, :, 0] * s[:, :, 0] + t[:, :, 1] * s[:, :, 1]
        return self.gates[self.INJECT.index(layer_idx)] * self._x0.to(h.dtype)

    def attn_value(self, layer_idx, v, h_attn_in, idx, rows):
        if layer_idx not in self.VE_LAYERS:
            return None
        k = self.VE_LAYERS.index(layer_idx)
        B, T, C = v.shape
        ve = rows[2].to(v.dtype)
        xn = F.rms_norm(h_attn_in, (C,))
        gate_in = torch.cat([xn[..., :self.VE_GATE_CH], ve[..., :self.VE_GATE_CH]], dim=-1)
        gate = 2 * torch.sigmoid(F.linear(gate_in, self.ve_gate[k].to(v.dtype)))
        aux = (gate.unsqueeze(-1) * ve.view(B, T, self.n_head, C // self.n_head)).view(B, T, C)
        return v + aux

    def memory_optimizer(self):
        return RowSparseAdam([self.table])

    def optim_groups(self):
        return [{"params": [self.value_embed], "lr_mult": 70.0, "weight_decay": 0.1 * 5.0 / 150.0,
                 "betas": (0.75, 0.95), "eps": 1e-10},
                {"params": [self.gates, self.ve_gate], "lr_mult": 5.0, "weight_decay": 0.0,
                 "betas": (0.9, 0.99)}]'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 199,
        "end_line": 217,
        "content": _CLASS,
    },
]


# the open learning-rate value (template line 717); applied before the region op, so the line
# numbers of both ops refer to the unedited template
OPS = [{'op': 'replace', 'file': 'nanoGPT/custom_pretrain.py', 'start_line': 717, 'end_line': 717,
        'content': "    CONFIG_OVERRIDES = {'learning_rate': 0.0012}"}] + OPS
