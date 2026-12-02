"""Linear Transformer: Katharopoulos et al., ICML 2020, arXiv:2006.16236."""

_FILE = "nanoGPT/custom_pretrain.py"

_CONTENT = 'class RecurrentMixer(nn.Module):\n    """Linear Transformer: Katharopoulos et al., ICML 2020, arXiv:2006.16236."""\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n\n    owns_block = True\n    n_layer = 12\n    value_dim = 768\n\n    def __init__(self, hidden_size, state_budget):\n        super().__init__()\n        self.hidden_size = hidden_size\n        self.state_budget = state_budget\n        d = hidden_size\n        self.n_heads = d // 64\n        self.head_dim = 64\n        self.head_v_dim = 64\n        self.eps = 1e-6\n        self.query_projection = nn.Linear(d, d)\n        self.key_projection = nn.Linear(d, d)\n        self.value_projection = nn.Linear(d, d)\n        self.out_projection = nn.Linear(d, d)\n        self.linear1 = nn.Linear(d, 4 * d)\n        self.linear2 = nn.Linear(4 * d, d)\n        self.norm1 = nn.LayerNorm(d)\n        self.norm2 = nn.LayerNorm(d)\n        self.query_projection._taskrt_preserve_init = True\n        self.key_projection._taskrt_preserve_init = True\n        self.value_projection._taskrt_preserve_init = True\n        self.out_projection._taskrt_preserve_init = True\n        self.linear1._taskrt_preserve_init = True\n        self.linear2._taskrt_preserve_init = True\n\n    def forward(self, q, k, v, x, state=None, return_state=False):\n        D = self.head_dim\n        qh, kh, vh = (rearrange(p(x), \'b t (h d) -> b t h d\', d=D).float()\n                      for p in (self.query_projection, self.key_projection, self.value_projection))\n        qh, kh = F.elu(qh) + 1.0, F.elu(kh) + 1.0\n        vh = torch.cat([vh, torch.ones_like(vh[..., :1])], dim=-1)\n        s0 = state[0] if state is not None else None\n        o, s1 = chunk_linear_attn(q=qh, k=kh, v=vh, scale=1.0, normalize=False,\n                                  initial_state=s0, output_final_state=return_state)\n        o = o[..., :-1] / (o[..., -1:] + self.eps)\n        a = self.out_projection(rearrange(o, \'b t h d -> b t (h d)\').to(x.dtype))\n        x = self.norm1(x + a)\n        y = self.linear2(F.relu(self.linear1(x)))\n        x = self.norm2(x + y)\n        return x, ((s1,) if return_state else None)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 85,
        "end_line": 159,
        "content": _CONTENT,
    },
]
