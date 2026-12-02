"""SWAN-GPT; Puvvada et al., 2025, arXiv:2504.08719.






























"""
_CONTENT = 'class LayerComposition:\n    """SWAN-GPT; Puvvada et al., 2025, arXiv:2504.08719.\n"""\n\n    GLOBAL_EVERY = 4\n    LOCAL_WINDOW = 512\n    LOCAL_ROPE_THETA = 1000000.0\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        if layer_idx % self.GLOBAL_EVERY == 0:\n            return {"mixer": "attn", "rope": False}\n        return {"mixer": "swa", "window": self.LOCAL_WINDOW,\n                "rope_theta": self.LOCAL_ROPE_THETA}\n'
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
