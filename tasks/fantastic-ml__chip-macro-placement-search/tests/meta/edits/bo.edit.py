"""`bo` -- WireMask-BO (TuRBO).

Reference impl: @ 39ea1722 (the
  `placement_eval` objective mapping a flat coordinate vector to HPWL, optimised
  by `TuRBO.turbo.Turbo1`) and (uber-research/TuRBO, vendored by the paper's
  authors).
Paper: Shi, Xue, Song, Qian, "Macro Placement by Wire-Mask-Guided Black-Box
  Optimization", NeurIPS 2023, arXiv:2306.16844; TuRBO: Eriksson et al.,
  "Scalable Global Optimization via Local Bayesian Optimization", NeurIPS 2019.

Method (faithful to BO.py): trust-region Bayesian optimisation over the flat
`2 * n_macros` guiding-coordinate vector in `[0, grid_num]`, with the wire-mask
decoder's HPWL as the objective.  Turbo1 hyper-parameters are BO.py's own:
`n_init=20`, `batch_size=10`, `use_ard=True`, `max_cholesky_size=2000`,
`n_training_steps=50`, CPU / float64.  `max_evals` is the shared budget (BO.py
leaves it at 10000, far above any budget here, so it never binds).

The only change is how a TuRBO batch reaches the decoder: Turbo1.optimize
evaluates its `batch_size=10` points with a per-point `self.f(x)` loop; the
subclass below is that method verbatim (TuRBO/turbo/turbo_1.py L236-303, minus
the verbose prints) with the loop replaced by one `ctx.evaluate_batch` call --
the same 10 points, the same answers, the same budget charge, decoded in
parallel.  Every evaluation of the budget is spent (a batch that does not fit
after a late trust-region restart is served up to the budget).
"""

_FILE = "wiremask-bbo/mlsplace/search_policy.py"

_CONTENT = '''# BASELINE: bo -- WireMask-BO (Shi et al., NeurIPS 2023), TuRBO over the flat
# guiding-coordinate vector, HPWL as the objective.


def search(ctx) -> None:
    from copy import deepcopy

    from TuRBO.turbo import Turbo1
    from TuRBO.turbo.utils import from_unit_cube, latin_hypercube, to_unit_cube

    my_inf = 999999999999.0

    def f_batch(X):
        # One evaluate_batch per TuRBO batch: the same points, the same answers
        # and the same budget charge as TuRBO's per-point `self.f(x)` loop.
        # A batch that does not fit (only possible after a trust-region restart
        # near the end) evaluates its affordable prefix and raises
        # BudgetExhausted, which ends the search below.
        return np.array([[h] for h in ctx.evaluate_batch(list(X))])

    class BatchTurbo1(Turbo1):
        # Turbo1.optimize (TuRBO/turbo/turbo_1.py L236-303) verbatim, minus the
        # verbose prints, with `np.array([[self.f(x)] for x in X])` replaced by
        # one batched call.
        def optimize(self):
            while self.n_evals < self.max_evals:
                self._restart()
                X_init = latin_hypercube(self.n_init, self.dim)
                X_init = from_unit_cube(X_init, self.lb, self.ub)
                fX_init = f_batch(X_init)
                self.n_evals += self.n_init
                self._X = deepcopy(X_init)
                self._fX = deepcopy(fX_init)
                self.X = np.vstack((self.X, deepcopy(X_init)))
                self.fX = np.vstack((self.fX, deepcopy(fX_init)))
                while self.n_evals < self.max_evals and self.length >= self.length_min:
                    X = to_unit_cube(deepcopy(self._X), self.lb, self.ub)
                    fX = deepcopy(self._fX).ravel()
                    X_cand, y_cand, _ = self._create_candidates(
                        X, fX, length=self.length,
                        n_training_steps=self.n_training_steps, hypers={})
                    X_next = self._select_candidates(X_cand, y_cand)
                    X_next = from_unit_cube(X_next, self.lb, self.ub)
                    fX_next = f_batch(X_next)
                    self._adjust_length(fX_next)
                    self.n_evals += self.batch_size
                    self._X = np.vstack((self._X, X_next))
                    self._fX = np.vstack((self._fX, fX_next))
                    self.X = np.vstack((self.X, deepcopy(X_next)))
                    self.fX = np.vstack((self.fX, deepcopy(fX_next)))

    turbo = BatchTurbo1(
        f=lambda x: my_inf,
        lb=ctx.lb,
        ub=ctx.ub,
        n_init=20,
        max_evals=int(ctx.budget),
        batch_size=10,
        verbose=False,
        use_ard=True,
        max_cholesky_size=2000,
        n_training_steps=50,
        min_cuda=10 ** 9,
        device="cpu",
        dtype="float64",
    )
    try:
        turbo.optimize()
    except BudgetExhausted:
        pass
'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 39,
        "end_line": 53,
        "content": _CONTENT,
    },
]
