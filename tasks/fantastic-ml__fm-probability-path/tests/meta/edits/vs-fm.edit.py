"""VS-FM -- Velocity Scheduled Flow Matching (Bondar, arXiv:2607.11442, 2026), coasting profile.

Paper port (no code released) of the training-from-scratch method, Algorithms 1 and 2 with the
coasting profile of Table 1, alpha(t) = (3t - t^3) / 2 (the paper's best profile at every NFE,
Table 3):
* training (Alg. 1, eq. 5): t ~ U[0, 1], positions x_t = x0 + alpha(t) (x1 - x0), the network
  v_theta(x_t, t) regresses the UNWEIGHTED displacement x1 - x0 (the paper's chosen form; the
  v(t)^2-weighted form destabilised its training);
* sampling (Alg. 2, eq. 10, "exact tau-space Euler"): x_{i+1} = x_i + v_theta(x_i, t_i) *
  (alpha(t_{i+1}) - alpha(t_i)) on the uniform grid t_i = i / N.
In this scaffold: ``sample`` returns the eq. (4) positions and the displacement target, the training
times stay uniform (no ``time``), the sampler grid stays uniform (no ``grid``), and ``step_sizes``
returns alpha(t_{i+1}) - alpha(t_i), which the evaluator uses as the Euler step multipliers -- so the
network is conditioned on t exactly as in the paper; ``velocity_scale`` = v(t) = alpha'(t) turns the
output into the ODE velocity v(t) v_theta(x, t) for the adaptive solver (Sec. 3.3). Faithful; no
deviation.
"""
_FILE = "flow-matching-gen100/gen100_fm_probability_path.py"
_CONTENT = '''class ProbabilityPath:
    """VS-FM (Bondar, 2026), coasting profile alpha(t) = (3t - t^3) / 2: positions x0 + alpha(t)(x1 - x0),
    displacement target x1 - x0, exact tau-space Euler steps alpha(t_i+1) - alpha(t_i) (Alg. 1-2)."""

    def couple(self, x0, x1, generator):
        index = torch.arange(x0.shape[0], device=x0.device)
        return index, index

    def sample(self, x0, x1, t, generator):
        view = (t.shape[0],) + (1,) * (x0.ndim - 1)
        alpha = (0.5 * (3.0 * t - t ** 3)).view(view)
        x_t = x0 + alpha * (x1 - x0)
        dx_t = x1 - x0
        return x_t, dx_t

    def step_sizes(self, n):
        alpha = [0.5 * (3.0 * (i / n) - (i / n) ** 3) for i in range(n + 1)]
        return [alpha[i + 1] - alpha[i] for i in range(n)]

    def velocity_scale(self, t):
        return 1.5 * (1.0 - t ** 2)
'''
OPS = [{"op": "replace", "file": _FILE, "start_line": 86, "end_line": 98, "content": _CONTENT}]
