"""Falcon-H1; Falcon-LLM Team, 2025, arXiv:2507.22448.






























"""
_FILE = 'nanoGPT/custom_pretrain.py'

_CONTENT = 'class LayerComposition:\n    """Falcon-H1; Falcon-LLM Team, 2025, arXiv:2507.22448.\n\n\n\n\n\n\n\n\n\n"""\n\n    ATTN_IN = 1.0                   # attention_in_multiplier\n    SSM_IN = 1.25                   # ssm_in_multiplier\n    ATTN_OUT = 0.9375               # attention_out_multiplier\n    SSM_OUT = 0.23570226039551587   # ssm_out_multiplier\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        return {"mixer": "parallel",\n                "branches": [{"mixer": "attn", "num_heads": 6, "head_dim": 64,\n                              "num_kv_heads": 2, "rope_theta": 1e11},\n                             {"mixer": "mamba2", "d_state": 128, "expand": 1.5,\n                              "head_dim": 64, "n_groups": 1, "rmsnorm": False,\n                              "chunk_size": 128}],\n                "fuse": "sum",\n                "in_scale": [self.ATTN_IN, self.SSM_IN],\n                "out_scale": [self.ATTN_OUT, self.SSM_OUT],\n                "mlp": {"act": "swiglu", "hidden": 2 * self.hidden_size}}\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 64,
        "end_line": 140,
        "content": _CONTENT,
    },
]
