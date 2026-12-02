"""Wanda++ (regional gradient score).

Yang, Zhen, Ban, Banijamali, Mouchtaris et al. "Wanda++: Pruning Large Language
Models via Regional Gradients", Findings of ACL 2025, arXiv:2503.04992.





























"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """Wanda++ (regional gradient score)."""

    alpha = 100.0

    def prune(self, W, scaler_row, H, cfg, meta):
        raise RuntimeError("Wanda++ RGS prunes whole blocks")

    def prune_block(self, block, cfgs, ctx):
        lin = {n: block.get_submodule(n) for n in ctx.names}
        params = [lin[n].weight for n in ctx.names]
        sq = {n: torch.zeros_like(lin[n].weight, dtype=torch.float32)
              for n in ctx.names}
        N = ctx.inputs.shape[0]
        with torch.enable_grad():
            for j in range(N):
                x = ctx.inputs[j].unsqueeze(0).to(ctx.device)
                out = block(x, **ctx.kwargs)[0]
                loss = torch.norm(out.float())
                grads = torch.autograd.grad(loss, params)
                for n, g in zip(ctx.names, grads):
                    sq[n] += g.detach().to(torch.float32) ** 2
                del out, loss, grads
        res = {}
        for n in ctx.names:
            G = torch.sqrt(sq.pop(n) / N)
            W = lin[n].weight.data.float()
            sr = ctx.stats[n]["scaler_row"]
            W_metric = (self.alpha * G + torch.sqrt(sr.reshape((1, -1)))) * torch.abs(W)
            cfg = cfgs[n]
            res[n] = (select_by_metric(W_metric, cfg["sparsity"], cfg["prune_n"],
                                       cfg["prune_m"], per_output_row=True), None)
        return res

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
