"""Nemotron-H; NVIDIA, 2025, arXiv:2504.03624.





































"""
_FILE = 'nanoGPT/custom_pretrain.py'

_CONTENT = 'class LayerComposition:\n    """Nemotron-H; NVIDIA, 2025, arXiv:2504.03624.\n\n\n\n\n\n\n\n\n"""\n\n    PATTERN = "M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-"\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        subs = []\n        for j in (2 * layer_idx, 2 * layer_idx + 1):\n            c = self.PATTERN[j % len(self.PATTERN)]\n            if c == "M":\n                subs.append({"mixer": "mamba2", "d_state": 128, "expand": 2,\n                             "head_dim": 64, "n_groups": 2, "chunk_size": 128})\n            elif c == "*":\n                subs.append({"mixer": "attn", "rope": False, "num_heads": 6,\n                             "head_dim": 128, "num_kv_heads": 2})\n            else:\n                subs.append({"mlp": {"act": "relu2", "hidden": 4 * self.hidden_size}})\n        return {"sublayers": subs}\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 64,
        "end_line": 140,
        "content": _CONTENT,
    },
]
