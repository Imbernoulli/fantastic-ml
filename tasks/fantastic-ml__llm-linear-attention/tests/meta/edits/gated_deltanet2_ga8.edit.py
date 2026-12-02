"""gated_deltanet2_ga8: Gated DeltaNet-2 with half the batch per optimizer step (grad_accum 8).

A training-recipe variant of Gated DeltaNet-2 (Hatamizadeh et al., 2026, arXiv:2605.22791). The mixer
is edits/gated_deltanet2.edit.py unchanged; the only difference is one key in its train_recipe():

    gated_deltanet2:      {'lr': 0.0048, 'init_std_mult': {'attn_in': 0.3194, 'attn_out': 0.3194}}
    gated_deltanet2_ga8:  {'lr': 0.0048, 'grad_accum': 8, 'init_std_mult': {'attn_in': 0.3194, 'attn_out': 0.3194}}

grad_accum 8 (default 16) halves the tokens per optimizer step at the same micro-batch, so the fixed
token budget is spent in about twice as many optimizer steps; the learning-rate schedule shape is the
task's fixed one (4% warmup + cosine to lr/10). grad_accum is a train_recipe() key open to every
method. No value was tuned for this arm. The batch setting is not part of Gated DeltaNet-2.
"""

_FILE = "nanoGPT/custom_pretrain.py"

_CONTENT = 'class RecurrentMixer(nn.Module):\n    """Gated DeltaNet-2: Hatamizadeh et al., 2026, arXiv:2605.22791."""\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n    #\n\n    key_dim = 768\n    value_dim = 768\n    owns_read_out = True\n    mlp_hidden = 2048\n\n    @staticmethod\n    def train_recipe():\n        return {\'lr\': 0.0048, \'grad_accum\': 8, \'init_std_mult\': {\'attn_in\': 0.3194, \'attn_out\': 0.3194}}\n\n    def __init__(self, hidden_size, state_budget):\n        super().__init__()\n        self.hidden_size = hidden_size\n        self.state_budget = state_budget\n        self.num_heads = 6\n        self.head_k_dim = 128\n        self.head_v_dim = 128\n        K, V = self.key_dim, self.value_dim\n        self.f_proj_0 = nn.Linear(hidden_size, self.head_v_dim, bias=False)\n        self.f_proj_1 = nn.Linear(self.head_v_dim, K, bias=False)\n        self.b_proj = nn.Linear(hidden_size, K, bias=False)\n        self.w_proj = nn.Linear(hidden_size, V, bias=False)\n        self.A_log = nn.Parameter(torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16)))\n        self.A_log._no_weight_decay = True\n        dt = torch.exp(torch.rand(K, dtype=torch.float32) * (math.log(0.1) - math.log(0.001))\n                       + math.log(0.001)).clamp(min=1e-4)\n        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))\n        self.dt_bias._no_weight_decay = True\n        self.g_proj_0 = nn.Linear(hidden_size, self.head_v_dim, bias=False)\n        self.g_proj_1 = nn.Linear(self.head_v_dim, V, bias=True)\n        self.o_norm = FusedRMSNormGated(self.head_v_dim, activation=\'swish\', eps=1e-5)\n        for lin in (self.f_proj_0, self.f_proj_1, self.b_proj, self.w_proj, self.g_proj_0, self.g_proj_1):\n            nn.init.xavier_uniform_(lin.weight, gain=2 ** -2.5)\n        nn.init.zeros_(self.g_proj_1.bias)\n        self.f_proj_0._taskrt_preserve_init = True\n        self.f_proj_1._taskrt_preserve_init = True\n        self.b_proj._taskrt_preserve_init = True\n        self.w_proj._taskrt_preserve_init = True\n        self.g_proj_0._taskrt_preserve_init = True\n        self.g_proj_1._taskrt_preserve_init = True\n\n    def forward(self, q, k, v, x, state=None, return_state=False):\n        dk, dv = self.head_k_dim, self.head_v_dim\n        g = F.softplus(self.f_proj_1(self.f_proj_0(x)).float() + self.dt_bias)\n        b = self.b_proj(x).sigmoid()\n        w = self.w_proj(x).sigmoid()\n        q, k, g, b = (rearrange(t, \'... (h d) -> ... h d\', d=dk) for t in (q, k, g, b))\n        v = rearrange(v, \'... (h d) -> ... h d\', d=dv)\n        w = rearrange(w, \'... (h d) -> ... h d\', d=dv)\n        g = -self.A_log.float().exp().unsqueeze(-1) * g\n        o, s = chunk_gdn2(q=q, k=k, v=v, g=g, b=b, w=w,\n                          initial_state=state[0] if state is not None else None,\n                          output_final_state=return_state, use_qk_l2norm_in_kernel=True)\n        gg = rearrange(self.g_proj_1(self.g_proj_0(x)), \'... (h d) -> ... h d\', d=dv)\n        o = self.o_norm(o, gg)\n        return rearrange(o, \'b t h d -> b t (h d)\'), ((s,) if return_state else None)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 85,
        "end_line": 159,
        "content": _CONTENT,
    },
]
