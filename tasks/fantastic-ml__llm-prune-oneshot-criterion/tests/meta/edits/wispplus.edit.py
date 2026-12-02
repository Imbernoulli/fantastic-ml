"""Wisp+.

Kong, Subramanian, Adler, Alistarh, Gutfreund, Shavit. "The Sparsity
Whisperer", NeurIPS 2026, arXiv:2608.06630.


































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """Wisp+."""



    wants_inputs = True
    top_frac = 0.005
    n_pairs = 1
    wisp_layers = ("mlp.gate_proj", "mlp.up_proj", "fc1")

    def prune(self, W, scaler_row, H, cfg, meta):
        if meta["layer"] in self.wisp_layers:
            act = self._feature_diff(W, meta.get("bias"), meta["inputs"])
        else:
            act = torch.sqrt(scaler_row.reshape((1, -1)))
        W_metric = torch.abs(W) * act
        mask = select_by_metric(W_metric, cfg["sparsity"], cfg["prune_n"],
                                cfg["prune_m"], per_output_row=True)
        return mask, None

    def _feature_diff(self, W, bias, inputs):
        import torch.nn.functional as F
        rows, columns = W.shape
        dev = W.device
        w = W.to(torch.float16)
        b = bias.to(torch.float16) if bias is not None else None
        feature_diff = torch.zeros((rows, columns), device=dev, dtype=torch.float32)
        nsamples = 0
        for x in inputs:
            inp = x.to(dev).t()
            tmp = 1
            feature_diff *= nsamples / (nsamples + tmp)
            nsamples += tmp

            inp = inp.type(torch.float32)
            feat = torch.zeros(rows, columns, device=dev, dtype=torch.float32)
            k = max(1, min(int(self.top_frac * inp.shape[1]), inp.shape[1]))

            for _ in range(self.n_pairs):
                perm = torch.randperm(inp.shape[1], device=inp.device)
                diff = inp.index_select(1, perm) - inp

                diff_T = diff.t().contiguous()
                output_diff = torch.abs(F.linear(diff_T.to(w.dtype), w, b).float())

                input_diff = torch.linalg.vector_norm(diff_T, ord=2, dim=1)
                input_diff[input_diff == 0] = -1
                mapping_ratios = output_diff / input_diff.unsqueeze(1)
                _, top_indices = torch.topk(mapping_ratios, k, dim=0)

                abs_diff_T = torch.abs(diff_T)
                for j in range(k):
                    feat.add_(abs_diff_T[top_indices[j]])

            feat.div_(k * self.n_pairs)
            feature_diff += (feat / nsamples).to(feature_diff.dtype)
        return feature_diff

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
