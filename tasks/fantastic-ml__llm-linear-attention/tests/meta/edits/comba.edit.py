"""Comba: Hu et al., 2025, arXiv:2506.02475."""

_FILE = "nanoGPT/custom_pretrain.py"

_CONTENT = 'class RecurrentMixer(nn.Module):\n    """Comba: Hu et al., 2025, arXiv:2506.02475."""\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n\n    key_dim = 384\n    value_dim = 768\n    owns_read_out = True\n\n    @staticmethod\n    def train_recipe():\n        return {\'lr\': 0.0048}\n\n    def __init__(self, hidden_size, state_budget):\n        super().__init__()\n        self.hidden_size = hidden_size\n        self.state_budget = state_budget\n        self.num_heads = 3\n        self.head_k_dim = 128\n        self.head_v_dim = 256\n        self.a_proj = nn.Linear(hidden_size, self.num_heads, bias=False)\n        self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=False)\n        self.decay = nn.Parameter(torch.ones(self.num_heads))\n        self.D = nn.Parameter(torch.ones(self.num_heads) * 1.0)\n        self.D._no_weight_decay = True\n        A = torch.empty(self.num_heads, dtype=torch.float32).uniform_(0, 16)\n        self.A_log = nn.Parameter(torch.log(A))\n        self.A_log._no_weight_decay = True\n        dt_min, dt_max, dt_init_floor = 0.001, 0.1, 1e-4\n        dt = torch.exp(torch.rand(self.num_heads) * (math.log(dt_max) - math.log(dt_min))\n                       + math.log(dt_min))\n        dt = torch.clamp(dt, min=dt_init_floor)\n        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))\n        self.dt_bias._no_weight_decay = True\n        self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)\n        self.o_norm = FusedRMSNormGated(self.head_v_dim, activation=\'sigmoid\', eps=1e-6)\n\n    def forward(self, q, k, v, x, state=None, return_state=False):\n        q, k = (rearrange(t, \'... (h d) -> ... h d\', d=self.head_k_dim) for t in (q, k))\n        v = rearrange(v, \'... (h d) -> ... h d\', d=self.head_v_dim)\n        dec = torch.sigmoid(self.decay)\n        corr = self.D * 1.0\n        p = k * dec.to(k.dtype)[None, None, :, None]\n        q = q - corr.to(q.dtype)[None, None, :, None] * p\n        beta = self.b_proj(x).sigmoid()\n        g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)\n        o, s = chunk_comba(q=q, k=k, v=v, p=p, g=g, beta=beta,\n                           initial_state=state[0] if state is not None else None,\n                           output_final_state=return_state, use_qk_l2norm_in_kernel=True)\n        gg = rearrange(self.g_proj(x), \'... (h d) -> ... h d\', d=self.head_v_dim)\n        o = self.o_norm(o, gg)\n        return rearrange(o, \'b t h d -> b t (h d)\'), ((s,) if return_state else None)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 85,
        "end_line": 159,
        "content": _CONTENT,
    },
]
