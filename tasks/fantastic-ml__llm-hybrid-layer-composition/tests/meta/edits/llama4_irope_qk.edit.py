"""Llama 4 iRoPE with qk-norm; Meta AI, 2025, https://ai.meta.com/blog/llama-4-multimodal-intelligence/.





















"""
_FILE = 'nanoGPT/custom_pretrain.py'

_CONTENT = 'class LayerComposition:\n    """Llama 4 iRoPE with qk-norm; Meta AI, 2025, https://ai.meta.com/blog/llama-4-multimodal-intelligence/.\n\n\n\n\n\n\n\n\n"""\n\n    NO_ROPE_LAYER_INTERVAL = 4\n    CHUNK = 128\n    ROPE_THETA = 500000.0\n    ATTN_SCALE = 0.1\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        spec = {"num_heads": 6, "head_dim": 128, "num_kv_heads": 1}\n        if (layer_idx + 1) % self.NO_ROPE_LAYER_INTERVAL != 0:\n            spec.update({"mixer": "chunk", "chunk": self.CHUNK,\n                         "rope_theta": self.ROPE_THETA, "qk_norm": "l2"})\n        else:\n            spec.update({"mixer": "attn", "rope": False,\n                         "attn_temperature": {"floor_scale": self.CHUNK,\n                                              "scale": self.ATTN_SCALE}})\n        return spec\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 64,
        "end_line": 140,
        "content": _CONTENT,
    },
]
