"""Relative Importance alone.

Zhang, Bai, Lin, Zhao, Hou, Cannistraci. "Plug-and-Play: An Efficient
Post-training Pruning Method for Large Language Models", ICLR 2024
(OpenReview Tr0lPx9woF).













"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """Relative Importance alone."""

    def prune(self, W, scaler_row, H, cfg, meta):
        absW = torch.abs(W)
        W_metric = (absW / torch.sum(absW, dim=0)
                    + absW / torch.sum(absW, dim=1).reshape(-1, 1))
        mask = select_by_metric(W_metric, cfg["sparsity"], cfg["prune_n"],
                               cfg["prune_m"], per_output_row=False)
        return mask, None

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
