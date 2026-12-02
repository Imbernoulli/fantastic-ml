"""Samba; Ren et al., ICLR 2025, arXiv:2406.07522.



































"""
_FILE = 'nanoGPT/custom_pretrain.py'

_CONTENT = 'class LayerComposition:\n    """Samba; Ren et al., ICLR 2025, arXiv:2406.07522.\n\n\n\n\n\n\n\n"""\n\n    SAMBA_WINDOW = 2048     #\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        if layer_idx % 2 == 0:\n            return {"mixer": "gdn"}\n        return {"mixer": "swa", "window": self.SAMBA_WINDOW}\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 64,
        "end_line": 140,
        "content": _CONTENT,
    },
]
