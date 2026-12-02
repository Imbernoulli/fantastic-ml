"""GBLM-Pruner.

Das, Ma, Shen. "Beyond Size: How Gradients Shape Pruning Decisions in Large
Language Models", arXiv:2311.04902 (2023).



































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """GBLM-Pruner."""

    grad_scale = 100.0

    def prepare(self, model, batches, ctx):
        from taskrt_prune.prune_tools import dense_lm_gradients
        self.grads = dense_lm_gradients(model, batches, ctx.device,
                                        reduce="l2", scale=self.grad_scale,
                                        out_dtype=torch.float16,
                                        inputs=ctx.inputs, kwargs=ctx.kwargs)

    def prune(self, W, scaler_row, H, cfg, meta):
        G = self.grads.pop(meta["name"]).to(W.device)
        W_metric = torch.abs(W) * torch.sqrt(scaler_row.reshape((1, -1)))
        W_metric_grad = torch.abs(W.half()) * torch.abs(G)
        W_metric = W_metric.to(dtype=torch.float32) + \\
            W_metric_grad.to(dtype=torch.float32)
        mask = select_by_metric(W_metric, cfg["sparsity"], cfg["prune_n"],
                                cfg["prune_m"], per_output_row=True)
        return mask, None

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
