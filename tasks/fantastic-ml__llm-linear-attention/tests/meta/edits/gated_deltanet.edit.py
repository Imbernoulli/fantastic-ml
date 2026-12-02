"""Gated DeltaNet: Yang et al., ICLR 2025, arXiv:2412.06464."""

_FILE = "nanoGPT/custom_pretrain.py"

_CONTENT = 'class RecurrentMixer(nn.Module):\n    """Gated DeltaNet: Yang et al., ICLR 2025, arXiv:2412.06464."""\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n\n    key_dim = 384\n    value_dim = 768\n    use_output_gate = True\n    norm_eps = 1e-6\n\n    @staticmethod\n    def train_recipe():\n        return {\'lr\': 0.0048}\n\n    def __init__(self, hidden_size, state_budget):\n        super().__init__()\n        self.hidden_size = hidden_size\n        self.state_budget = state_budget\n        self.num_heads = 3\n        self.head_k_dim = 128\n        self.head_v_dim = 256\n        self.a_proj = nn.Linear(hidden_size, self.num_heads, bias=False)\n        self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=False)\n        A = torch.empty(self.num_heads, dtype=torch.float32).uniform_(0, 16)\n        self.A_log = nn.Parameter(torch.log(A))\n        self.A_log._no_weight_decay = True\n        dt_min, dt_max, dt_init_floor = 0.001, 0.1, 1e-4\n        dt = torch.exp(torch.rand(self.num_heads) * (math.log(dt_max) - math.log(dt_min))\n                       + math.log(dt_min))\n        dt = torch.clamp(dt, min=dt_init_floor)\n        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))\n        self.dt_bias._no_weight_decay = True\n\n    def forward(self, q, k, v, x, state=None, return_state=False):\n        q, k = (rearrange(t, \'... (h d) -> ... h d\', d=self.head_k_dim) for t in (q, k))\n        v = rearrange(v, \'... (h d) -> ... h d\', d=self.head_v_dim)\n        beta = self.b_proj(x).sigmoid()\n        g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)\n        o, s = chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta,\n                                      initial_state=state[0] if state is not None else None,\n                                      output_final_state=return_state,\n                                      use_qk_l2norm_in_kernel=True)\n        return rearrange(o, \'b t h d -> b t (h d)\'), ((s,) if return_state else None)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 85,
        "end_line": 159,
        "content": _CONTENT,
    },
]
