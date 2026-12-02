"""SparseGPT.

Frantar & Alistarh. "SparseGPT: Massive Language Models Can Be Accurately Pruned
in One-Shot", ICML 2023, arXiv:2301.00774.







































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """SparseGPT."""

    blocksize = 128
    percdamp = 0.01

    def prune(self, W, scaler_row, H, cfg, meta):
        sparsity = cfg["sparsity"]
        prune_n, prune_m = cfg["prune_n"], cfg["prune_m"]
        rows, columns = W.shape
        dev = W.device

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        damp = self.percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(columns, device=dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H

        mask = torch.zeros_like(W, dtype=torch.bool)

        for i1 in range(0, columns, self.blocksize):
            i2 = min(i1 + self.blocksize, columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            if prune_n == 0:
                tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
                flat = tmp.flatten()
                # upstream: thresh = sort(tmp)[int(numel * sparsity)], remove
                # tmp <= thresh, i.e. the int(numel * sparsity) + 1 smallest
                k = min(int(flat.numel() * sparsity) + 1, flat.numel())
                flat_mask = torch.zeros_like(flat, dtype=torch.bool)
                if k > 0:
                    flat_mask[torch.argsort(flat, stable=True)[:k]] = True
                mask1 = flat_mask.reshape(tmp.shape)
            else:
                mask1 = torch.zeros_like(W1) == 1

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if prune_n != 0 and i % prune_m == 0:
                    tmp = W1[:, i:(i + prune_m)] ** 2 \\
                        / (torch.diag(Hinv1)[i:(i + prune_m)].reshape((1, -1))) ** 2
                    mask1.scatter_(
                        1, i + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)

                q = w.clone()
                q[mask1[:, i]] = 0

                Q1[:, i] = q
                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            W[:, i1:i2] = Q1
            mask[:, i1:i2] = mask1.bool()
            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

        return mask, W

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
