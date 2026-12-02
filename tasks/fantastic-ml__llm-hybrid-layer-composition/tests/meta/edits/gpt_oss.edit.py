"""gpt-oss; OpenAI, 2025, arXiv:2508.10925.


























"""
_FILE = 'nanoGPT/custom_pretrain.py'

_CONTENT = 'class LayerComposition:\n    """gpt-oss; OpenAI, 2025, arXiv:2508.10925.\n\n\n\n\n\n\n\n\n"""\n\n    WINDOW = 128\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        spec = {"num_heads": 12, "num_kv_heads": 2, "rope_theta": 150000.0,\n                "sinks": True, "bias": True}\n        if layer_idx % 2 == 0:\n            spec.update({"mixer": "swa", "window": self.WINDOW})\n        else:\n            spec["mixer"] = "attn"\n        return spec\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 64,
        "end_line": 140,
        "content": _CONTENT,
    },
]
