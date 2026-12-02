"""Gemma 3; Gemma Team, 2025, arXiv:2503.19786.































"""
_CONTENT = 'class LayerComposition:\n    """Gemma 3; Gemma Team, 2025, arXiv:2503.19786.\n\n\n\n\n\n"""\n\n    SLIDING_WINDOW_PATTERN = 6\n    LOCAL_WINDOW = 128              #\n    LOCAL_ROPE_THETA = 10000.0\n    GLOBAL_ROPE_THETA = 1000000.0\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        if bool((layer_idx + 1) % self.SLIDING_WINDOW_PATTERN):\n            return {"mixer": "swa", "window": self.LOCAL_WINDOW,\n                    "rope_theta": self.LOCAL_ROPE_THETA}\n        return {"mixer": "attn", "rope_theta": self.GLOBAL_ROPE_THETA}\n'
_FILE = 'nanoGPT/custom_pretrain.py'


OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 64,
        "end_line": 140,
        "content": _CONTENT,
    },
]
