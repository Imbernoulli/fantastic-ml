"""NoWag-P.

Liu, Chakrabarti, Li, Wang, Zhao, Yang. "NoWag: A Unified Framework for Shape
Preserving Compression of Large Language Models", ICLR 2025 Workshop (SLLM),
arXiv:2504.14569.

























"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """NoWag-P."""


    wants_dense_stream = True
    norm_eps = 1e-5

    def _mask(self, W, h, cfg):
        h = h.clone()
        valid = torch.isfinite(h) & (h > 0)
        if bool((~valid).any()):
            h[~valid] = h[valid].mean()
        c = torch.norm(W, dim=0, p=2) + self.norm_eps
        Wn = W / c.unsqueeze(0)
        r = torch.norm(Wn, dim=1, p=2) + self.norm_eps
        Wn = Wn / r.unsqueeze(1)
        imp = Wn ** 2 * h.unsqueeze(0)
        if cfg["prune_n"] > 0:
            G = int(cfg["prune_m"])
            K = G - int(cfg["prune_n"])
            g = imp.view(-1, G)
            top = torch.argsort(g, dim=1, descending=True)[:, :K]
            keep = torch.zeros_like(g, dtype=torch.bool)
            keep.scatter_(1, top, True)
            return ~keep.view_as(W)
        return select_by_metric(imp, cfg["sparsity"], 0, 0, per_output_row=False)

    def prune_block(self, block, cfgs, ctx):
        st = ctx.collect(ctx.dense_block, x=ctx.dense_inputs, names=ctx.names)
        seqlen = int(ctx.dense_inputs.shape[1])
        res = {}
        for n in ctx.names:
            W = ctx.dense_block.get_submodule(n).weight.data.float()
            h = 2.0 * st[n]["scaler_row"].float() / seqlen
            res[n] = (self._mask(W, h, cfgs[n]), None)
            st[n] = None
        return res

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
