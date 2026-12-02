"""Kimi Delta Attention: Kimi Team, 2025, arXiv:2510.26692."""

_FILE = "nanoGPT/custom_pretrain.py"

_CONTENT = 'from fla.ops import chunk_dplr_delta_rule\n\n\nclass RecurrentMixer(nn.Module):\n    """Kimi Delta Attention: Kimi Team, 2025, arXiv:2510.26692."""\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n\n    owns_read_out = True\n    norm_eps = 1e-5\n    mlp_hidden = 2806\n\n    @staticmethod\n    def train_recipe():\n        return {\'lr\': 0.0024}\n\n    def __init__(self, hidden_size, state_budget):\n        super().__init__()\n        self.hidden_size = hidden_size\n        self.state_budget = state_budget\n        self.head_dim = 128\n        self.head_v_dim = 128\n        self.num_heads = hidden_size // 128\n        H, D = self.num_heads, self.head_dim\n        self.f_proj = nn.Sequential(nn.Linear(hidden_size, D, bias=False),\n                                    nn.Linear(D, H * D, bias=False))\n        self.b_proj = nn.Linear(hidden_size, H, bias=False)\n        self.A_log = nn.Parameter(torch.log(torch.empty(H, dtype=torch.float32).uniform_(1, 16)))\n        self.A_log._no_weight_decay = True\n        dt = torch.exp(torch.rand(H * D, dtype=torch.float32) * (math.log(0.1) - math.log(0.001))\n                       + math.log(0.001)).clamp(min=1e-4)\n        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))\n        self.dt_bias._no_weight_decay = True\n        self.g_proj = nn.Sequential(nn.Linear(hidden_size, D, bias=False),\n                                    nn.Linear(D, H * D, bias=True))\n        self.o_norm = FusedRMSNormGated(D, activation=\'sigmoid\', eps=1e-5)\n\n    def forward(self, q, k, v, x, state=None, return_state=False):\n        D = self.head_dim\n        q, k, v = (rearrange(t, \'b t (h d) -> b t h d\', d=D) for t in (q, k, v))\n        g = rearrange(self.f_proj(x), \'b t (h d) -> b t h d\', d=D)\n        beta = self.b_proj(x)\n        s0 = state[0] if state is not None else None\n        o, s1 = chunk_kda(q=q, k=k, v=v, g=g, beta=beta, A_log=self.A_log, dt_bias=self.dt_bias,\n                          initial_state=s0, output_final_state=return_state,\n                          use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,\n                          use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,\n                          safe_gate=False, lower_bound=None, state_v_first=True)\n        g = rearrange(self.g_proj(x), \'b t (h d) -> b t h d\', d=D)\n        o = self.o_norm(o, g)\n        return rearrange(o, \'b t h d -> b t (h d)\'), ((s1,) if return_state else None)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 85,
        "end_line": 159,
        "content": _CONTENT,
    },
]
