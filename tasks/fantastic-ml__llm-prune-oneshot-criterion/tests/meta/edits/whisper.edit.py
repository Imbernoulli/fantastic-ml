"""Whisper.

Kong, Subramanian, Adler, Alistarh, Gutfreund, Shavit. "The Sparsity
Whisperer", NeurIPS 2026, arXiv:2608.06630.















































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """Whisper."""



    wants_inputs = True
    gamma = 0.01
    blocksize = 128
    percdamp = 0.01
    whisper_layers = ("mlp.gate_proj", "mlp.up_proj", "fc1")

    def prune(self, W, scaler_row, H, cfg, meta):
        if meta["layer"] in self.whisper_layers:
            H_diff = self._diff_hessian(meta["inputs"], H.shape[0], H.device)
            diff_scale = torch.mean(torch.diag(H_diff))
            scale_ratio = torch.mean(torch.diag(H)) / diff_scale
            if diff_scale > 0 and torch.isfinite(scale_ratio):
                H = self.gamma * H + (1 - self.gamma) * H_diff * scale_ratio
            else:
                print("Difference Hessian is empty, falling back to SparseGPT for this layer")
            del H_diff
        return self._fasterprune(W, H, cfg["sparsity"], cfg["prune_n"], cfg["prune_m"])

    @staticmethod
    def _diff_hessian(inputs, columns, dev):
        H_diff = torch.zeros((columns, columns), device=dev)
        nsamples = 0
        for x in inputs:
            inp = x.to(dev).t()
            tmp = 1
            H_diff *= nsamples / (nsamples + tmp)
            nsamples += tmp
            inp = math.sqrt(2 / nsamples) * inp.float()
            inp_c = inp - inp.mean(dim=1, keepdim=True)
            H_diff += 2 * inp_c.matmul(inp_c.t())
        return H_diff

    def _fasterprune(self, W, H, sparsity, prune_n, prune_m):
        blocksize, percdamp = self.blocksize, self.percdamp
        rows, columns = W.shape
        dev = W.device
        W = W.clone().float()

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(columns, device=dev)

        total_tries = 0
        H[diag, diag] += damp

        while True:
            total_tries += 1
            try:
                L = torch.linalg.cholesky(H)
                Hinv = torch.cholesky_inverse(L, out=L)
                Hinv = torch.linalg.cholesky(Hinv, upper=True, out=Hinv)
                break
            except Exception as e:
                print(f"Cholesky failed (try {total_tries}, damp={damp}): {repr(e)}")
                H[diag, diag] += damp
                damp *= 2
                if total_tries > 10:
                    raise Exception("Failed to invert Hessian")
        if total_tries > 1:
            print(f"Hessian not PSD, added damping {total_tries} times")

        del H

        mask = torch.zeros_like(W, dtype=torch.bool)

        for i1 in range(0, columns, blocksize):
            i2 = min(i1 + blocksize, columns)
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
                    mask1.scatter_(1, i + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)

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
