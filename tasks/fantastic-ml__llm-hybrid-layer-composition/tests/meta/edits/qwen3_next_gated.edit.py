"""Qwen3-Next gated attention; Qiu et al., NeurIPS 2025, arXiv:2505.06708; Qwen Team, 2025, Qwen/Qwen3-Next-80B-A3B-Instruct model card.



























"""
_FILE = 'nanoGPT/custom_pretrain.py'

_CONTENT = 'class LayerComposition:\n    """Qwen3-Next gated attention; Qiu et al., NeurIPS 2025, arXiv:2505.06708; Qwen Team, 2025, Qwen/Qwen3-Next-80B-A3B-Instruct model card.\n\n\n\n\n\n\n\n\n"""\n\n    FULL_ATTENTION_INTERVAL = 4\n\n    def __init__(self, n_layer, hidden_size):\n        self.n_layer = n_layer\n        self.hidden_size = hidden_size\n\n    def layer_spec(self, layer_idx):\n        if bool((layer_idx + 1) % self.FULL_ATTENTION_INTERVAL):\n            return {"mixer": "gdn", "head_dim": 128,\n                    "num_v_heads": 2 * self.hidden_size // 128}\n        return {"mixer": "attn", "num_heads": 2 * self.hidden_size // 256,\n                "head_dim": 256, "num_kv_heads": 2, "qk_norm": "rms",\n                "output_gate": "elementwise", "rope_theta": 10000000.0,\n                "rope_fraction": 0.25}\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 64,
        "end_line": 140,
        "content": _CONTENT,
    },
]
