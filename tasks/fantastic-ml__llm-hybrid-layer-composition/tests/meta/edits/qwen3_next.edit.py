"""Qwen3-Next; Qwen Team, 2025, Qwen/Qwen3-Next-80B-A3B-Instruct model card.



























































"""
_FILE = 'nanoGPT/custom_pretrain.py'

_CONTENT = 'class LayerComposition:\n    """Qwen3-Next; Qwen Team, 2025, Qwen/Qwen3-Next-80B-A3B-Instruct model card.\n\n\n\n\n\n\n"""\n\n    FULL_ATTENTION_INTERVAL = 4\n    ROPE_THETA = 10000000.0         # config.json rope_theta\n    PARTIAL_ROTARY_FACTOR = 0.25    # config.json partial_rotary_factor\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        if bool((layer_idx + 1) % self.FULL_ATTENTION_INTERVAL):\n            return {"mixer": "gdn"}\n        return {"mixer": "attn", "rope_theta": self.ROPE_THETA,\n                "rope_fraction": self.PARTIAL_ROTARY_FACTOR}\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 64,
        "end_line": 140,
        "content": _CONTENT,
    },
]
