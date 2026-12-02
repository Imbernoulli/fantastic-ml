"""FISTAPruner.

Zhao, Hu, Li, Zheng, Wang, Yuan. "FISTAPruner: Layer-wise Post-training Pruning
for Large Language Models", EMNLP 2025 (main), arXiv:2408.03728.

Per-model hyperparameters:
    OPT: SparseGPT warm start, eps = 1e-6.
    LLaMA: Wanda warm start, eps = 1e-3.









































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """FISTAPruner."""


    wants_dense_stream = True
    lam0 = 1e-5
    K = 20
    T = 3
    M = 1e6
    xi = 0.3
    stop_tol = 1e-6

    def prune(self, W, scaler_row, H, cfg, meta):
        raise RuntimeError("FISTAPruner prunes whole decoder layers")

    # -- warm starts (Sec. 4.1) ------------------------------------------------
    def _sparsegpt(self, W, H, cfg, blocksize=128, percdamp=0.01):
        # IST-DASLab/sparsegpt fasterprune, as edits/sparsegpt.edit.py ports it
        sparsity, prune_n, prune_m = cfg["sparsity"], cfg["prune_n"], cfg["prune_m"]
        rows, columns = W.shape
        dev = W.device
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(columns, device=dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        Hinv = torch.linalg.cholesky(H, upper=True)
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
        return W.masked_fill(mask, 0.0)

    def _wanda(self, W, scaler_row, cfg):
        metric = torch.abs(W) * torch.sqrt(scaler_row.reshape((1, -1)))
        mask = select_by_metric(metric, cfg["sparsity"], cfg["prune_n"],
                                cfg["prune_m"], per_output_row=True)
        return W.masked_fill(mask, 0.0)

    # -- the per-operator solver ----------------------------------------------
    def _hard(self, Wk, cfg):
        mask = select_by_metric(torch.abs(Wk), cfg["sparsity"], cfg["prune_n"],
                                cfg["prune_m"], per_output_row=False)
        return Wk.masked_fill(mask, 0.0), mask

    @staticmethod
    def _err(Ws, A64, WCt64, const):
        # ||W* X* - W X||_F = sqrt(tr(W* A W*^T) - 2 tr(W* C W^T) + tr(W B W^T)),
        # A = X* X*^T, C = X* X^T, B = X X^T; WCt64 = W C^T and const = tr(W B W^T)
        Ws64 = Ws.double()
        v = ((Ws64 @ A64) * Ws64).sum() - 2.0 * (Ws64 * WCt64).sum() + const
        return math.sqrt(max(float(v), 0.0))

    def _fista(self, W, A, CT_W, lam, Winit, Lc):
        Wk = Winit.clone()
        t = 1.0
        for _ in range(self.K):
            W13 = Wk - (Wk @ A - CT_W) / Lc                              # (4a)
            W23 = torch.sign(W13) * torch.clamp(W13.abs() - lam / Lc, min=0)  # (4b)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))             # (4c)
            Wn = W23 + ((t - 1.0) / t_next) * (W23 - Wk)                   # (4d)
            stop = torch.linalg.norm(Wn - Wk).item() < self.stop_tol        # (5)
            Wk, t = Wn, t_next
            if stop:
                break
        return Wk

    def _operator(self, W, W0, A, C, B, cfg, eps):
        A64 = A.double()
        W64 = W.double()
        WCt64 = W64 @ C.double().t()           # W X X*^T (fp64)
        const = float(((W64 @ B.double()) * W64).sum())
        Lc = float(torch.linalg.eigvalsh(A64)[-1])
        CT_W = WCt64.float()
        err = lambda Ws: self._err(Ws, A64, WCt64, const)
        Wbest, _ = self._hard(W0, cfg)
        Ebest = err(Wbest)
        lam, lo, hi = self.lam0, 0.0, self.M
        t, Estop, it = 0, float("inf"), 0
        while True:
            it += 1
            WK = self._fista(W, A, CT_W, lam, Wbest, Lc)
            WK1, _ = self._hard(WK, cfg)
            Etot = err(WK1)
            Eround = Etot - err(WK)
            if Etot < Ebest:
                Wbest = WK1
                Estop = (Ebest - Etot) / Ebest
                Ebest = Etot
            else:
                t += 1
            if Etot > 0 and Eround / Etot > self.xi:
                lo = lam
            else:
                hi = lam
            lam = 0.5 * (lo + hi)
            if t >= self.T or Estop < eps:
                break
        self.log.append((it, Ebest))
        return Wbest

    def prune_block(self, block, cfgs, ctx):
        llama = "self_attn.o_proj" in ctx.names
        if llama:
            groups = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                      ["self_attn.o_proj"], ["mlp.gate_proj", "mlp.up_proj"],
                      ["mlp.down_proj"]]
            eps = 1e-3
        else:
            groups = [["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
                      ["self_attn.out_proj"], ["fc1"], ["fc2"]]
            eps = 1e-6
        self.log = []
        X = ctx.dense_inputs
        N = X.shape[0]
        res = {}
        for group in groups:
            st = ctx.collect(block, x=X, names=group, pair=(ctx.dense_block, X))
            for n in group:
                W = ctx.dense_block.get_submodule(n).weight.data.float()
                A = st[n]["H"] * (N / 2.0)           # X* X*^T (raw sums)
                C = st[n]["H_cross"] * (N / 2.0)     # X* X^T
                B = st[n]["H_pair"] * (N / 2.0)      # X X^T
                if llama:
                    W0 = self._wanda(W.clone(), st[n]["scaler_row"], cfgs[n])
                else:
                    W0 = self._sparsegpt(W.clone(), st[n]["H"].clone(), cfgs[n])
                Wbest = self._operator(W, W0, A, C, B, cfgs[n], eps)
                Wbest, mask = self._hard(Wbest, cfgs[n])
                block.get_submodule(n).weight.data = Wbest.to(
                    block.get_submodule(n).weight.dtype)
                res[n] = (mask, Wbest)
                del A, C, B, W0
            del st
        print("FISTA " + " ".join(f"{it}:{e:.4g}" for it, e in self.log), flush=True)
        return res

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
