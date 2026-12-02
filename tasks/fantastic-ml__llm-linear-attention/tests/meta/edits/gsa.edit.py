"""Gated Slot Attention: Zhang et al., NeurIPS 2024, arXiv:2409.07146."""

_FILE = "nanoGPT/custom_pretrain.py"

_CONTENT = 'class RecurrentMixer(nn.Module):\n    """Gated Slot Attention: Zhang et al., NeurIPS 2024, arXiv:2409.07146."""\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n\n    use_short_conv = False\n    mlp_hidden = 2944\n\n    @staticmethod\n    def train_recipe():\n        return {\'lr\': 0.0024}\n\n    def __init__(self, hidden_size, state_budget):\n        super().__init__()\n        self.hidden_size = hidden_size\n        self.state_budget = state_budget\n        self.num_heads = 4\n        self.head_k_dim = hidden_size // self.num_heads\n        self.head_dim_v = hidden_size // self.num_heads\n        self.head_v_dim = hidden_size\n        self.num_slots = 64\n        self.gate_logit_normalizer = 8\n        self.scale = 1.0\n        self.f_proj = nn.Linear(hidden_size, self.num_heads * self.num_slots, bias=False)\n\n    def forward(self, q, k, v, x, state=None, return_state=False):\n        q = rearrange(q, \'... (h d) -> ... h d\', d=self.head_k_dim)\n        k = rearrange(k, \'... (h d) -> ... h d\', d=self.head_k_dim)\n        v = rearrange(v, \'... (h d) -> ... h d\', d=self.head_dim_v)\n        f = rearrange(self.f_proj(x), \'... (h m) -> ... h m\', m=self.num_slots)\n        q, k = F.silu(q), F.silu(k)\n        v = F.silu(v)\n        f = F.logsigmoid(f) / self.gate_logit_normalizer\n        s = (1 - f.exp()).to(f.dtype)\n        h0 = (state[0], state[1]) if state is not None else None\n        o, st = chunk_gsa(q=q, k=k, v=v, s=s, g=f, initial_state=h0,\n                          output_final_state=return_state, scale=self.scale)\n        o = F.silu(rearrange(o, \'... h d -> ... (h d)\'))\n        return o, ((st[0], st[1]) if return_state else None)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 85,
        "end_line": 159,
        "content": _CONTENT,
    },
]
