"""Random null.






"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """Random null."""

    def prune(self, W, scaler_row, H, cfg, meta):
        W_metric = torch.rand_like(W)
        mask = select_by_metric(W_metric, cfg["sparsity"], cfg["prune_n"],
                               cfg["prune_m"], per_output_row=False)
        return mask, None

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
