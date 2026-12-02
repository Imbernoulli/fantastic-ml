"""Gated Linear Attention (GLA): Yang et al., ICML 2024, arXiv:2312.06635."""

_FILE = "nanoGPT/custom_pretrain.py"

_CONTENT = 'class RecurrentMixer(nn.Module):\n    """Gated Linear Attention (GLA): Yang et al., ICML 2024, arXiv:2312.06635."""\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n\n    key_dim = 384\n    value_dim = 768\n    use_short_conv = False\n    use_output_gate = True\n    norm_eps = 1e-6\n\n    @staticmethod\n    def train_recipe():\n        return {\'lr\': 0.0024}\n\n    def __init__(self, hidden_size, state_budget):\n        super().__init__()\n        self.hidden_size = hidden_size\n        self.state_budget = state_budget\n        self.num_heads = 4\n        self.head_k_dim = self.key_dim // self.num_heads\n        self.head_v_dim = self.value_dim // self.num_heads\n        self.gate_logit_normalizer = 16\n        self.gk_proj_0 = nn.Linear(hidden_size, 16, bias=False)\n        self.gk_proj_1 = nn.Linear(16, self.key_dim, bias=True)\n\n    def forward(self, q, k, v, x, state=None, return_state=False):\n        dk, dv = self.head_k_dim, self.head_v_dim\n        qh = rearrange(q, \'... (h d) -> ... h d\', d=dk)\n        kh = rearrange(k, \'... (h d) -> ... h d\', d=dk)\n        vh = rearrange(v, \'... (h d) -> ... h d\', d=dv)\n        gk = rearrange(self.gk_proj_1(self.gk_proj_0(x)), \'... (h d) -> ... h d\', d=dk)\n        gk = F.logsigmoid(gk) / self.gate_logit_normalizer\n        s0 = state[0] if state is not None else None\n        o, s1 = chunk_gla(q=qh, k=kh, v=vh, g=gk, initial_state=s0,\n                          output_final_state=return_state, state_v_first=True)\n        return rearrange(o, \'... h d -> ... (h d)\'), ((s1,) if return_state else None)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 85,
        "end_line": 159,
        "content": _CONTENT,
    },
]
