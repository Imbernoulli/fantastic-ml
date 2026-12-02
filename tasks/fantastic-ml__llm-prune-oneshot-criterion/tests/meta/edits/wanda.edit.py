"""Wanda.

Sun, Liu, Bair, Kolter. "A Simple and Effective Pruning Approach for Large
Language Models", ICLR 2024, arXiv:2306.11695.


















"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """Wanda."""

    def prune(self, W, scaler_row, H, cfg, meta):
        W_metric = torch.abs(W) * torch.sqrt(scaler_row.reshape((1, -1)))
        mask = select_by_metric(W_metric, cfg["sparsity"], cfg["prune_n"],
                               cfg["prune_m"], per_output_row=True)
        return mask, None

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
