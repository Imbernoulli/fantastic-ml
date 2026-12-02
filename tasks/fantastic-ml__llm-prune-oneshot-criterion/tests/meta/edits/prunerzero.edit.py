"""Pruner-Zero.

Dong, Li, Tang, Liu, Pan, Wang, Chu. "Pruner-Zero: Evolving Symbolic Pruning
Metric from Scratch for Large Language Models", ICML 2024, arXiv:2406.02924.




































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """Pruner-Zero."""

    grad_scale = 100.0

    def prepare(self, model, batches, ctx):
        from taskrt_prune.prune_tools import dense_lm_gradients
        self.grads = dense_lm_gradients(model, batches, ctx.device,
                                        reduce="l2", scale=self.grad_scale,
                                        out_dtype=torch.float16,
                                        inputs=ctx.inputs, kwargs=ctx.kwargs)

    def prune(self, W, scaler_row, H, cfg, meta):
        Wa = torch.abs(W).to(dtype=torch.float32)
        G = self.grads.pop(meta["name"]).to(device=W.device, dtype=torch.float32)
        G = (G - G.min()) / (G.max() - G.min())
        W_metric = torch.abs(torch.mul(Wa, Wa)) * G
        mask = select_by_metric(W_metric, cfg["sparsity"], cfg["prune_n"],
                                cfg["prune_m"], per_output_row=True)
        return mask, None

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
