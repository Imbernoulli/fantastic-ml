"""Samba (Mamba-1); Ren et al., ICLR 2025, arXiv:2406.07522.























"""
_FILE = 'nanoGPT/custom_pretrain.py'

_CONTENT = 'class LayerComposition:\n    """Samba (Mamba-1); Ren et al., ICLR 2025, arXiv:2406.07522.\n\n\n\n\n\n\n\n\n"""\n\n    SAMBA_WINDOW = 2048\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        mlp = {"act": "swiglu", "hidden": 2048 * self.hidden_size // 768}\n        if layer_idx % 2 == 0:\n            return {"mixer": "mamba1", "d_state": 16, "expand": 2, "d_conv": 4,\n                    "mlp": mlp}\n        return {"mixer": "swa", "window": self.SAMBA_WINDOW, "num_heads": 6,\n                "mlp": mlp}\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 64,
        "end_line": 140,
        "content": _CONTENT,
    },
]
