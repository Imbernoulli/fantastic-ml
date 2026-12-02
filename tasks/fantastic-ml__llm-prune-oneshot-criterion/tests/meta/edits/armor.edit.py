"""ARMOR.

Liu, Liu, Wang, Zhao, Yang. "ARMOR: High-Performance Semi-Structured Pruning via
Adaptive Matrix Factorization", ICLR 2026, arXiv:2510.05528.























































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """ARMOR."""


    wants_dense_stream = True
    block_size = 128
    n_iters = 20000
    lr = 1e-4
    patience = 100
    loss_atol = 1e-8
    loss_rtol = 1e-6
    norm_eps = 1e-5

    # blockwise_diag_matricies.py: __matmul__ / __rmatmul__
    @staticmethod
    def _left(Ab, X):
        return torch.einsum("bik,bkl->bil", Ab,
                            X.reshape(Ab.shape[0], Ab.shape[1], X.shape[-1])).reshape(X.shape)

    @staticmethod
    def _right(X, Bb):
        return torch.einsum("...bi,bij->...bj",
                            X.reshape(-1, Bb.shape[0], Bb.shape[1]), Bb).reshape(X.shape)

    def _loss(self, A, S, B, Wn, h, scale):
        R = self._right(self._left(A, S), B) - Wn
        return ((R ** 2) * h.unsqueeze(0)).mean() / scale

    @torch.no_grad()
    def _sparse_core_step(self, A, B, X, M, Wn, h, scale, G, K, possible):
        m, n = Wn.shape
        bs0 = bs1 = self.block_size
        nb0, nb1 = m // bs0, n // bs1
        NT = nb0 * nb1
        gpbr = bs1 // G
        dev = Wn.device
        A_diag = A.detach()
        B_diag = B.detach() * torch.sqrt(h.view(nb1, -1, bs1))
        idxs = torch.arange(NT, device=dev)
        j = idxs // nb1
        k = idxs % nb1
        with torch.enable_grad():
            S = (X * M).detach().clone().requires_grad_(True)
            loss = self._loss(A.detach(), S, B.detach(), Wn, h, scale)
            loss.backward()
            grad = S.grad
        grad = grad.view(nb0, bs0, nb1, bs1).transpose(1, 2).reshape(NT, bs0, bs1)
        grad = grad.reshape(NT, bs0 * gpbr, G)
        gn = torch.norm(grad, p=1, dim=-1)
        dead = gn.sum(dim=1) <= 0
        if bool(dead.any()):
            gn[dead] = 1.0                                  # Uniform sampling for zero tile-gradient norms.
        sel = torch.multinomial(gn, num_samples=1).squeeze(-1)
        idx_0 = j * bs0 + sel // gpbr
        idx_1 = k * bs1 + (sel % gpbr) * G
        ar = torch.arange(G, device=dev)
        cols = idx_1.unsqueeze(1) + ar.unsqueeze(0)
        orig = (X * M).detach().clone()
        orig[idx_0.unsqueeze(1), cols] = 0.0
        Wrem = self._right(self._left(A_diag, orig), B.detach()) - Wn
        Wrem = Wrem * torch.sqrt(h.unsqueeze(0))
        Wrem = Wrem.view(nb0, bs0, nb1, bs1).transpose(1, 2).reshape(NT, bs0, bs1)
        a = A_diag[j, :, idx_0 % bs0]
        Bs = B_diag[k.unsqueeze(1), (idx_1 % bs1).unsqueeze(1) + ar.unsqueeze(0), :]
        first = 2.0 * torch.bmm(torch.bmm(Bs, Wrem.transpose(1, 2)),
                                a.unsqueeze(2)).squeeze(2)
        P = possible.shape[0]
        Bsel = Bs[:, possible, :]
        B2 = torch.bmm(Bsel.reshape(-1, K, bs1), Bsel.reshape(-1, K, bs1).transpose(1, 2))
        B2 = B2 + torch.eye(K, device=dev) * 1e-9
        B2inv = torch.cholesky_inverse(torch.linalg.cholesky_ex(B2)[0])
        fos = (0.5 * first[:, possible]).reshape(NT * P, K, 1)
        cost = -torch.bmm(fos.transpose(1, 2), torch.bmm(B2inv, fos)).squeeze(2).squeeze(1)
        best = torch.argmin(cost.view(NT, P), dim=1)
        nz = possible[best]
        M[idx_0.unsqueeze(1), cols] = False
        M[idx_0.unsqueeze(1), nz + idx_1.unsqueeze(1)] = True
        Binv = B2inv.view(NT, P, K, K)[idxs, best]
        fo = fos.view(NT, P, K)[idxs, best].unsqueeze(2)
        vals = -torch.bmm(Binv, fo).squeeze(2)
        vals = vals / (torch.sum(a ** 2, dim=1, keepdim=True) + 1e-8)
        X.data[idx_0.unsqueeze(1), nz + idx_1.unsqueeze(1)] = vals

    def _armor(self, W, h, cfg, seed, name):
        import time
        torch.manual_seed(seed)
        m, n = W.shape
        G = int(cfg["prune_m"])
        K = G - int(cfg["prune_n"])
        bs = self.block_size
        if G <= 0 or m % bs or n % bs or bs % G:
            raise ValueError(f"ARMOR needs an N:M pattern and dimensions divisible "
                             f"by {bs}; got {m}x{n}, {cfg}")
        # validate_hessianDiag
        h = h.clone()
        valid = torch.isfinite(h) & (h > 0)
        if bool((~valid).any()):
            h[~valid] = h[valid].mean()
        # NoWag normalisation, norm_order [0, 1]
        c = torch.norm(W, dim=0, p=2) + self.norm_eps
        Wn = W / c.unsqueeze(0)
        r = torch.norm(Wn, dim=1, p=2) + self.norm_eps
        Wn = Wn / r.unsqueeze(1)
        # NoWag-P initial mask: top-K of every G by Wn^2 * h
        imp = (Wn ** 2 * h.unsqueeze(0)).view(-1, G)
        top = torch.argsort(imp, dim=1, descending=True)[:, :K]
        M = torch.zeros_like(imp, dtype=torch.bool)
        M.scatter_(1, top, True)
        M = M.view(m, n)
        X = (Wn * M).detach().clone().requires_grad_(True)
        A = torch.eye(bs, device=W.device).repeat(m // bs, 1, 1).requires_grad_(True)
        B = torch.eye(bs, device=W.device).repeat(n // bs, 1, 1).requires_grad_(True)
        scale = float(((Wn ** 2) * h.unsqueeze(0)).mean())
        opt = torch.optim.Adam([A, B, X], lr=self.lr)
        possible = torch.combinations(torch.arange(G, device=W.device), r=K)
        t0 = time.time()
        with torch.no_grad():
            loss0 = prev = float(self._loss(A, X * M, B, Wn, h, scale))
        remaining = self.patience
        it = 0
        for it in range(self.n_iters):
            opt.zero_grad()
            with torch.enable_grad():
                loss = self._loss(A, X * M, B, Wn, h, scale)
                loss.backward()
            opt.step()
            self._sparse_core_step(A, B, X, M, Wn, h, scale, G, K, possible)
            with torch.no_grad():
                cur = float(self._loss(A, X * M, B, Wn, h, scale))
            if cur > (1 - self.loss_rtol) * prev or cur > prev - self.loss_atol:
                remaining -= 1
                if remaining == 0:
                    break
            else:
                remaining = self.patience
            prev = cur
        print(f"ARMOR {name} iters={it + 1} loss {loss0:.4g}->{cur:.4g} "
              f"({time.time() - t0:.0f}s)", flush=True)
        with torch.no_grad():
            core = (X * M).detach()
            pre = B.detach() * c.view(n // bs, 1, bs)          # B diag(c)
            post = r.view(m // bs, bs, 1) * A.detach()          # diag(r) A
        return {"mask": ~M, "W": core, "pre": pre, "post": post}

    def prune_block(self, block, cfgs, ctx):
        st = ctx.collect(ctx.dense_block, x=ctx.dense_inputs, names=ctx.names)
        seqlen = int(ctx.dense_inputs.shape[1])
        res = {}
        for n in ctx.names:
            W = ctx.dense_block.get_submodule(n).weight.data.float()
            h = 2.0 * st[n]["scaler_row"].float() / seqlen   # (2/N) sum_tokens x^2
            res[n] = self._armor(W, h, cfgs[n], ctx.seed, f"{ctx.index}.{n}")
            st[n] = None
        return res

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
