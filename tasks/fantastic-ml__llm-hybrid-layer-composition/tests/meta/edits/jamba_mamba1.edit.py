"""Jamba (Mamba-1); Lieber et al., 2024, arXiv:2403.19887.
























"""
_FILE = 'nanoGPT/custom_pretrain.py'

_CONTENT = 'class LayerComposition:\n    """Jamba (Mamba-1); Lieber et al., 2024, arXiv:2403.19887.\n\n\n\n\n\n\n\n"""\n\n    ATTN_LAYER_PERIOD = 8\n    ATTN_LAYER_OFFSET = 4\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        if layer_idx % self.ATTN_LAYER_PERIOD == self.ATTN_LAYER_OFFSET:\n            return {"mixer": "attn", "rope": False, "num_heads": 6, "head_dim": 128,\n                    "num_kv_heads": 2}\n        return {"mixer": "mamba1", "d_state": 16, "expand": 2, "d_conv": 4,\n                "dt_rank": self.hidden_size // 16, "inner_norm": True}\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 64,
        "end_line": 140,
        "content": _CONTENT,
    },
]
