"""OPTIMA.

Mozaffari, Kushnir, Mehri Dehnavi, Yazdanbakhsh. "OPTIMA: Optimal One-shot
Pruning for LLMs via Quadratic Programming Reconstruction", arXiv:2512.13886.































































"""

_FILE = "wanda/taskrt_prune/custom_pruner.py"

_CONTENT = '''
class LayerPruner:
    """OPTIMA."""



    qp_eps_abs = 1e-2
    qp_eps_rel = 1e-2
    iteration_limit = 100_000

    def prune(self, W, scaler_row, H, cfg, meta):
        sparsity = cfg["sparsity"]
        prune_n, prune_m = cfg["prune_n"], cfg["prune_m"]

        # shift_zeros (slim/utils.py:71-79)
        min_positive = scaler_row.clone().detach()
        min_positive[min_positive == 0] = 1
        min_positive = min_positive.min()
        shifted = scaler_row + min_positive
        W_metric = torch.abs(W) * torch.sqrt(shifted.reshape((1, -1)))
        if prune_n != 0:
            W_mask = torch.zeros_like(W_metric) == 1
            for ii in range(W_metric.shape[1]):
                if ii % prune_m == 0:
                    tmp = W_metric[:, ii:(ii + prune_m)].float()
                    W_mask.scatter_(1, ii + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
        else:
            W_mask = torch.zeros_like(W_metric) == 1
            sort_res = torch.sort(W_metric, dim=-1, stable=True)
            indices = sort_res[1][:, :int(W_metric.shape[1] * sparsity)]
            W_mask.scatter_(1, indices, True)

        stats = meta["stats"]
        L = stats["ntokens"] / stats["nsamples"]
        input_cov = H / (2.0 * L)

        best_weight = self._update_weights_qp(W, W_mask, input_cov)
        if best_weight is None:
            # skipped layer: upstream's candidate is the masked weight itself,
            # which is never strictly better than the masked weight
            return W_mask, None

        init_loss = self._output_mse(W.masked_fill(W_mask, 0.0), W, input_cov,
                                     stats["mean"], meta.get("bias"))
        final_loss = self._output_mse(best_weight, W, input_cov,
                                      stats["mean"], meta.get("bias"))
        if final_loss < init_loss:
            return W_mask, best_weight
        return W_mask, None

    @staticmethod
    def _output_mse(W_hat, W, C, mu, bias):
        D = (W_hat - W).double()
        C = C.double()
        val = torch.einsum("ij,jk,ik->", D, C, D)
        if bias is not None:
            b = bias.double()
            val = val - 2.0 * torch.dot(b, D @ mu.double()) + torch.dot(b, b)
        return float(val) / W.shape[0]

    def _update_weights_qp(self, W, W_mask, input_cov):
        import gc
        import os
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import numpy as np
        import jax
        import jax.numpy as jnp
        from mpax import create_qp, raPDHG
        from mpax.utils import TerminationStatus

        def torch_to_jax(tensor):
            return jnp.array(tensor)

        qp_eps_abs, qp_eps_rel = self.qp_eps_abs, self.qp_eps_rel
        iteration_limit = self.iteration_limit

        def single_optimize(c_vector, G_matrix, h_vector, l_vector, u_vector,
                            Q_matrix, A_matrix, b_vector, eps_abs=1e-2, eps_rel=1e-2):
            qp = create_qp(Q_matrix, c_vector, A_matrix, b_vector, G_matrix,
                           h_vector, l_vector, u_vector, use_sparse_matrix=False)
            solver = raPDHG(eps_abs=eps_abs, eps_rel=eps_rel, verbose=False,
                            iteration_limit=iteration_limit)
            result = solver.optimize(qp)
            obj = 0.5 * jnp.dot(result.primal_solution,
                                jnp.dot(Q_matrix, result.primal_solution)) \\
                + jnp.dot(c_vector, result.primal_solution)
            return result.primal_solution, obj, result.termination_status

        device = "cpu"
        dtype = torch.float32
        jax.config.update("jax_enable_x64", False)
        weight = W.clone().to(dtype).to(device)
        W_mask_cpu = W_mask.to(device)
        Q = torch_to_jax(input_cov.to(device).to(dtype))
        n_params = Q.shape[0]
        c = torch_to_jax(torch.zeros(n_params, device=device, dtype=dtype))
        A = torch_to_jax(torch.zeros(1, n_params, device=device, dtype=dtype))
        b = torch_to_jax(torch.zeros(1, device=device, dtype=dtype))
        G = torch_to_jax(torch.ones((1, n_params), device=device, dtype=dtype))
        h = torch_to_jax(-torch.ones((1), device=device, dtype=dtype) * 1e5)

        batch_optimize = jax.vmap(
            single_optimize,
            in_axes=(None, None, None, 0, 0, None, None, None, None, None),
        )

        all_solutions = []
        batch_size = weight.shape[0]
        mini_batch_size = min(
            batch_size, max(1, 128 * 12 * 1024 * 1024 // (weight.shape[1] ** 2))
        )
        skip_layer = False
        for start_idx in range(0, batch_size, mini_batch_size):
            end_idx = min(start_idx + mini_batch_size, batch_size)
            current_mini_batch_size = end_idx - start_idx
            l_torch_mini = torch.full((current_mini_batch_size, n_params),
                                      -float("inf"), device=device, dtype=dtype)
            u_torch_mini = torch.full((current_mini_batch_size, n_params),
                                      float("inf"), device=device, dtype=dtype)
            eq = W_mask_cpu[start_idx:end_idx]
            w_blk = weight[start_idx:end_idx]
            l_torch_mini[eq] = -w_blk[eq]
            u_torch_mini[eq] = -w_blk[eq] + 1e-4
            l_mini = torch_to_jax(l_torch_mini)
            u_mini = torch_to_jax(u_torch_mini)
            torch.cuda.empty_cache()
            solutions_mini, objectives_mini, termination_status_mini = batch_optimize(
                c, G, h, l_mini, u_mini, Q, A, b, qp_eps_abs, qp_eps_rel)
            converged_vals = [status == TerminationStatus.OPTIMAL
                              for status in termination_status_mini]
            if sum(converged_vals) / len(converged_vals) < 0.95:
                print(f"OPTIMA: QP solver did not converge, skipping layer "
                      f"(statuses {np.asarray(termination_status_mini).tolist()[:8]}...)",
                      flush=True)
                skip_layer = True
                break
            solutions_mini = np.asarray(solutions_mini)
            solutions_mini = torch.from_numpy(solutions_mini).to(dtype=torch.bfloat16).to(device)
            all_solutions.append(solutions_mini)
            del l_mini, u_mini, l_torch_mini, u_torch_mini
        if skip_layer:
            del Q, c, A, b, G, h, weight, all_solutions
            torch.cuda.empty_cache()
            gc.collect()
            return None
        all_solutions = torch.cat(all_solutions, dim=0)
        best_weight = weight.to(torch.bfloat16) + all_solutions
        best_weight[W_mask_cpu] = 0
        best_weight = best_weight.to(W.device).float()
        del Q, c, A, b, G, h, weight, all_solutions
        torch.cuda.empty_cache()
        gc.collect()
        return best_weight

'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 200, "end_line": 211,
     "content": _CONTENT},
]
