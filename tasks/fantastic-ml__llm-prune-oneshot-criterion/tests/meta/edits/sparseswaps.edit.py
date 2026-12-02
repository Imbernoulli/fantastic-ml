"""SparseSwaps.

Zimmer, Roux, Wagner, Hendrych, Pokutta. "SparseSwaps: Tractable LLM Pruning
Mask Refinement at Scale", arXiv:2512.10922 (v2).






































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """SparseSwaps."""


    t_max = 100
    pair_budget = 1 << 27        # (kept x pruned) pair costs held at once

    def prune(self, W, scaler_row, H, cfg, meta):
        sparsity = cfg["sparsity"]
        prune_n, prune_m = cfg["prune_n"], cfg["prune_m"]
        W_metric = torch.abs(W) * torch.sqrt(scaler_row.reshape((1, -1)))
        removed = select_by_metric(W_metric, sparsity, prune_n, prune_m,
                                   per_output_row=True)
        G = H
        if prune_n > 0:
            removed = self._swaps_nm(W, G, removed, prune_m)
        else:
            removed = self._swaps_rows(W, G, removed)
        return removed, None

    def _swaps_rows(self, W, G, removed):
        """Per-row budget: any (kept u, pruned p) pair of the row may swap.

        The pair term -2 w_u w_p G_up of Eq. (5) depends only on the two
        indices, so it is gathered once per row (K) and, after a swap, only the
        one row and one column of K whose index changed are rebuilt; the cost
        terms of u and p (they depend on c) are recomputed every iteration.
        """
        m, n = W.shape
        dev = W.device
        diagG = torch.diagonal(G)
        n_pruned = int(removed[0].sum().item())
        n_kept = n - n_pruned
        if n_pruned == 0 or n_kept == 0:
            return removed
        rows_per_batch = max(1, self.pair_budget // (n_pruned * n_kept))
        out = removed.clone()
        for r0 in range(0, m, rows_per_batch):
            r1 = min(r0 + rows_per_batch, m)
            R = r1 - r0
            ar = torch.arange(R, device=dev)
            w = W[r0:r1]
            rem = out[r0:r1].clone()
            # kept indices first, then pruned, each in increasing index order
            order = torch.argsort(rem.to(torch.int8), dim=1, stable=True)
            idx_u = order[:, :n_kept].contiguous()
            idx_p = order[:, n_kept:].contiguous()
            c = (w * rem.to(w.dtype)) @ G
            wu = torch.gather(w, 1, idx_u)
            wp = torch.gather(w, 1, idx_p)
            K = -(2 * wu.unsqueeze(2) * wp.unsqueeze(1)
                  * G[idx_u.unsqueeze(2), idx_p.unsqueeze(1)])
            active = torch.ones(R, dtype=torch.bool, device=dev)
            for _ in range(self.t_max):
                wu = torch.gather(w, 1, idx_u)
                wp = torch.gather(w, 1, idx_p)
                cu = torch.gather(c, 1, idx_u)
                cp = torch.gather(c, 1, idx_p)
                tu = 2 * wu * cu + wu * wu * diagG[idx_u]
                tp = -2 * wp * cp + wp * wp * diagG[idx_p]
                dL = tu.unsqueeze(2) + tp.unsqueeze(1) + K
                best, flat = torch.min(dL.reshape(R, -1), dim=1)
                del dL
                ok = active & (best < 0)
                active &= ok
                if not bool(ok.any()):
                    break
                rows = ar[ok]
                ku = flat[ok] // n_pruned
                kp = flat[ok] % n_pruned
                u = idx_u[rows, ku]
                p = idx_p[rows, kp]
                w_u = w[rows, u].unsqueeze(1)
                w_p = w[rows, p].unsqueeze(1)
                c[rows] += w_u * G[:, u].t() - w_p * G[:, p].t()
                rem[rows, u] = True
                rem[rows, p] = False
                idx_u[rows, ku] = p
                idx_p[rows, kp] = u
                # rebuild the row of K for the new kept index p and the column
                # for the new pruned index u (Eq. 5's pair term, same product)
                ip_new = idx_p[rows]
                iu_new = idx_u[rows]
                K[rows, ku, :] = -(2 * w_p * torch.gather(w[rows], 1, ip_new)
                                   * G[p.unsqueeze(1), ip_new])
                K[rows, :, kp] = -(2 * torch.gather(w[rows], 1, iu_new) * w_u
                                   * G[iu_new, u.unsqueeze(1)])
            del K
            out[r0:r1] = rem
        return out

    def _swaps_nm(self, W, G, removed, prune_m):
        """N:M: a swap exchanges a kept and a pruned weight of the same block."""
        m, n = W.shape
        dev = W.device
        nb = n // prune_m
        diagG = torch.diagonal(G)
        blk = torch.arange(n, device=dev).reshape(nb, prune_m)
        G_blk = G[blk.unsqueeze(2), blk.unsqueeze(1)]          # [nb, M, M]
        per_row = nb * prune_m * prune_m
        rows_per_batch = max(1, self.pair_budget // per_row)
        out = removed.clone()
        for r0 in range(0, m, rows_per_batch):
            r1 = min(r0 + rows_per_batch, m)
            w = W[r0:r1]
            rem = out[r0:r1].clone()
            c = (w * rem.to(w.dtype)) @ G
            active = torch.ones(r1 - r0, dtype=torch.bool, device=dev)
            for _ in range(self.t_max):
                act = torch.nonzero(active).squeeze(1)
                if act.numel() == 0:
                    break
                wa = w[act].reshape(-1, nb, prune_m)
                ca = c[act].reshape(-1, nb, prune_m)
                ra = rem[act].reshape(-1, nb, prune_m)
                dg = diagG.reshape(1, nb, prune_m)
                tu = 2 * wa * ca + wa * wa * dg
                tp = -2 * wa * ca + wa * wa * dg
                dL = tu.unsqueeze(3) + tp.unsqueeze(2) \\
                    - 2 * wa.unsqueeze(3) * wa.unsqueeze(2) * G_blk.unsqueeze(0)
                feas = (~ra).unsqueeze(3) & ra.unsqueeze(2)    # u kept, p pruned
                dL = dL.masked_fill(~feas, float("inf"))
                best, flat = torch.min(dL.reshape(act.numel(), -1), dim=1)
                del dL, feas
                ok = best < 0
                active[act[~ok]] = False
                if not bool(ok.any()):
                    break
                rows = act[ok]
                f = flat[ok]
                b = f // (prune_m * prune_m)
                ju = (f // prune_m) % prune_m
                jp = f % prune_m
                u = b * prune_m + ju
                p = b * prune_m + jp
                w_u = w[rows, u].unsqueeze(1)
                w_p = w[rows, p].unsqueeze(1)
                c[rows] += w_u * G[:, u].t() - w_p * G[:, p].t()
                rem[rows, u] = True
                rem[rows, p] = False
            out[r0:r1] = rem
        return out

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
