"""ALPS.

Meng, Behdin, Wang, Mazumder. "ALPS: Improved Optimization for Highly Sparse
One-Shot Pruning for Large Language Models", NeurIPS 2024, arXiv:2406.07831.



















































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """ALPS."""


    rho = 0.1
    max_iter = 300
    update_iter = 3
    switch_iter = 30

    def prune(self, W, scaler_row, H, cfg, meta):
        import time
        import numpy as np

        sp = cfg["sparsity"]
        nm_m = cfg["prune_m"] if cfg["prune_n"] > 0 else 0
        nm_n = (cfg["prune_m"] - cfg["prune_n"]) if cfg["prune_n"] > 0 else 0
        rho = self.rho
        max_iter, update_iter, switch_iter = (self.max_iter, self.update_iter,
                                              self.switch_iter)
        dev = W.device

        # get dense weight
        W = W.clone()
        W = W.float()
        W = W.to(dev)
        XtX = H.cpu()

        # ridge term
        damp1 = 0.01 * torch.mean(torch.diag(XtX)).item()
        diag = torch.arange(XtX.shape[0], device=XtX.device)
        XtX[diag, diag] += damp1

        # normalization
        X_norm = torch.diag(XtX).sqrt() + 1e-8
        XtX = XtX / X_norm
        XtX = (XtX.T / X_norm).T

        YtX = torch.zeros_like(W)
        YtX = torch.matmul(W.cpu() * X_norm, XtX).to(dev)

        admm_st = time.time()

        # initialization
        XTX_inv = torch.zeros_like(XtX).float().to(dev)
        B = (W * X_norm.to(dev)).t().clone()
        W = None
        B_orig = B.cpu().clone()
        V = torch.zeros_like(B)
        D = torch.zeros_like(B)
        D_suppp = torch.zeros_like(B)
        D_supp = torch.zeros_like(B)

        totp, num_cout = B.shape
        L, Q = torch.linalg.eigh(XtX.double())
        XTX_inv = (Q @ ((1 / (L + (rho))) * Q).T).float().to(dev)

        init_rho = False
        fix_supp = False
        D_fix = torch.zeros_like(D)

        Res0 = YtX.T.cpu()
        Res0 = torch.sum(B_orig.cpu() * Res0)
        Res0 = torch.sum(Res0)

        params = B.shape[0] * B.shape[1]
        k_spar = int(np.round((1 - sp) * params))

        if nm_n == 0:
            D = B.clone().reshape(-1)
            _, loss_idx = torch.topk(-D ** 2, totp * num_cout - k_spar)
            D[loss_idx] = 0
            D_suppp = (D == 0).to(torch.float)
            D = D.reshape(totp, num_cout)
        else:
            new_dim = totp * num_cout / nm_m
            new_dim = int(new_dim)
            k_spar = totp * num_cout * nm_n / nm_m

            D = B.clone().t().reshape((new_dim, nm_m))
            _, loss_idx = torch.topk(-D ** 2, nm_m - nm_n, dim=1)
            D = D.scatter(src=torch.zeros((new_dim, nm_m - nm_n)).to(dev),
                          dim=1, index=loss_idx)
            D_suppp = (D == 0).to(torch.float)
            D = D.reshape(num_cout, totp).t()

        D_init = D.clone()
        errorp = 1
        for i_admm in range(max_iter):

            B = XTX_inv @ (YtX.T - V + rho * D)

            if fix_supp:
                D = ((V + rho * B) / rho) * D_fix
            elif nm_n == 0:
                D = ((V + rho * B) / rho).reshape(-1)
                _, loss_idx = torch.topk(-D ** 2, totp * num_cout - k_spar)
                D[loss_idx] = 0
                D = D.reshape(totp, num_cout)
            else:
                D = ((V + rho * B) / rho).t().reshape((new_dim, nm_m))
                _, loss_idx = torch.topk(-D ** 2, nm_m - nm_n, dim=1)
                D = D.scatter(src=torch.zeros((new_dim, nm_m - nm_n)).to(dev),
                              dim=1, index=loss_idx)
                D_supp = (D == 0).to(torch.float)
                D = D.reshape(num_cout, totp).t()

            V = V + rho * (B - D)

            if (i_admm + 1) % update_iter == 0:

                if nm_n == 0:
                    D_supp = (D.reshape(-1) == 0).to(torch.float)
                supp_change = torch.sum((D_supp - D_suppp) ** 2)

                if not fix_supp:
                    if supp_change / k_spar > 0.1:
                        init_rho = True
                        rho *= 1.3
                    elif supp_change / k_spar > 0.005:
                        init_rho = True
                        rho *= 1.2
                    elif supp_change > 0.5:
                        if init_rho:
                            rho *= 1.1
                        else:
                            rho /= 5
                            B = B_orig.clone().to(dev)
                            D = D_init.clone().to(dev)
                            V = torch.zeros_like(B).to(dev)
                    else:
                        if init_rho:
                            break
                        else:
                            rho /= 5

                D_suppp = (D_supp).clone()
                if rho > 1e6:
                    rho = 1e6

                XTX_inv = (Q @ ((1 / (L + (rho))) * Q).T).float().to(dev)

                if nm_n == 0:
                    Btest = B.reshape(-1)
                    _, loss_idx = torch.topk(-Btest ** 2, totp * num_cout - k_spar)
                    Btest[loss_idx] = 0
                    Btest = Btest.reshape(totp, num_cout)
                else:
                    Btest = B.t().reshape((new_dim, nm_m))
                    _, loss_idx = torch.topk(-Btest ** 2, nm_m - nm_n, dim=1)
                    Btest = Btest.scatter(
                        src=torch.zeros((new_dim, nm_m - nm_n)).to(dev),
                        dim=1, index=loss_idx)
                    Btest = Btest.reshape(num_cout, totp).t()

                Resc = torch.matmul(XtX.to(dev), Btest) - YtX.T
                Resc = torch.diag(torch.matmul((Btest - B_orig.to(dev)).t(), Resc))

                errorc = torch.sum(Resc).to("cpu") / Res0
                errorc = errorc.item()

                if i_admm >= switch_iter and supp_change / k_spar < 0.0003:
                    break

        if nm_n == 0:
            B = B.reshape(-1)
            _, loss_idx = torch.topk(-B ** 2, totp * num_cout - k_spar)
            B[loss_idx] = 0
            B = B.reshape(totp, num_cout)
            removed = torch.zeros(totp * num_cout, dtype=torch.bool, device=dev)
            removed[loss_idx] = True
            mask = removed.reshape(totp, num_cout).t()
        else:
            B = B.t().reshape((new_dim, nm_m))
            _, loss_idx = torch.topk(-B ** 2, nm_m - nm_n, dim=1)
            B = B.scatter(src=torch.zeros((new_dim, nm_m - nm_n)).to(dev),
                          dim=1, index=loss_idx)
            B = B.reshape(num_cout, totp).t()
            removed = torch.zeros((new_dim, nm_m), dtype=torch.bool, device=dev)
            removed.scatter_(1, loss_idx, True)
            mask = removed.reshape(num_cout, totp)

        V = None
        D = None

        Res = torch.matmul(XtX, B.cpu()) - YtX.T.cpu()
        Res = torch.diag(torch.matmul((B.cpu() - B_orig).t(), Res))

        error = torch.sum(Res) / Res0
        error = error.item()

        admm_time = time.time() - admm_st

        back_st = time.time()
        B = self.cg_batch((XtX).to(dev), YtX.T,
                          (B != 0).to(torch.float), M_bmm=None, X0=B,
                          rtol=1e-4, atol=0., maxiter=10, verbose=False)

        back_time = time.time() - back_st

        Res = torch.matmul(XtX, B.cpu()) - YtX.T.cpu()
        Res = torch.diag(torch.matmul((B.cpu() - B_orig).t(), Res))

        error = torch.sum(Res) / Res0
        error = error.item()

        if dev.type == "cuda":
            torch.cuda.synchronize()

        W_new = (B.t() / X_norm.to(dev))
        return mask, W_new

    # Batched preconditioned conjugate-gradient solver.

    def cg_batch(self, A, B, A_supp, M_bmm=None, X0=None, rtol=1e-3, atol=0.,
                 maxiter=None, verbose=False):
        """Solves a batch of PD matrix linear systems using the preconditioned
        CG algorithm, A X = B, restricted to the support A_supp
        (`alps.py:280-396`, verbatim)."""
        import time
        import numpy as np

        error_list = np.zeros((maxiter,))
        n, m = B.shape

        if M_bmm is None:
            M_bmm = lambda x: x
        if X0 is None:
            X0 = M_bmm(B)
        if maxiter is None:
            maxiter = 5 * n

        assert B.shape == (n, m)
        assert X0.shape == (n, m)
        assert rtol > 0 or atol > 0
        assert isinstance(maxiter, int)

        X_k = X0

        R_k = B - A @ X_k
        R_k = R_k * A_supp

        Z_k = M_bmm(R_k)

        P_k = torch.zeros_like(Z_k)

        P_k1 = P_k
        R_k1 = R_k
        R_k2 = R_k
        X_k1 = X0
        Z_k1 = Z_k
        Z_k2 = Z_k

        B_norm = torch.norm(B, dim=1)
        stopping_matrix = torch.max(rtol * B_norm, atol * torch.ones_like(B_norm))

        if verbose:
            print("%03s | %010s %06s" % ("it", "dist", "it/s"))

        optimal = False
        start = time.perf_counter()
        for k in range(1, maxiter + 1):
            start_iter = time.perf_counter()
            Z_k = M_bmm(R_k)

            if k == 1:
                P_k = Z_k
                R_k1 = R_k
                X_k1 = X_k
                Z_k1 = Z_k
            else:
                R_k2 = R_k1
                Z_k2 = Z_k1
                P_k1 = P_k
                R_k1 = R_k
                Z_k1 = Z_k
                X_k1 = X_k
                denominator = (R_k2 * Z_k2).sum(0)
                denominator[denominator == 0] = 1e-8
                beta = (R_k1 * Z_k1).sum(0) / denominator
                P_k = Z_k1 + beta.unsqueeze(0) * P_k1

            denominator = (P_k * (A @ P_k)).sum(0)
            denominator[denominator == 0] = 1e-8
            alpha = (R_k1 * Z_k1).sum(0) / denominator
            X_k = X_k1 + alpha.unsqueeze(0) * P_k
            R_k = R_k1 - alpha.unsqueeze(0) * (A @ P_k)
            R_k = R_k * A_supp
            end_iter = time.perf_counter()

            residual_norm = torch.norm(A @ X_k - B, dim=1)

            if verbose:
                print("%03d | %8.4e" % (k, torch.max(residual_norm / B_norm)))

            if (residual_norm <= stopping_matrix).all():
                optimal = True
                break

        end = time.perf_counter()

        return X_k

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
