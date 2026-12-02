"""GD -- the gradient-descent planner of JEPA-WMs (Terver et al., TMLR 2026, arXiv:2512.24497,
App. F "Gradient Descent Planner"; the GD planner DINO-WM compares against, arXiv:2411.04983
Table 8).

Port of ``GradientDescentPlanner`` (facebookresearch/jepa-wms @ 13cf1d9c,
evals/simu_env_planning/planning/planning/planner.py:480-648) with its defaults, which are the
paper's ("J = 500 iterations, lambda = 1, sigma_0 = 1, sigma_noise = 0.003"): actions
initialised from a standard Gaussian scaled by var_scale 1, J plain gradient steps
a <- a - lr * grad L(a) on the planning objective through the differentiable unroll, Gaussian
noise of std 0.003 after every step, no clipping (max_norms None). The jepa-wms
``AdamPlanner`` builds an Adam optimiser but applies the same manual update, so it is this
planner (JEPA-WMs Table 11: GD 8.1 / Adam 8.0 on DINO-WM Push-T).

Faithful, no deviations; the per-iteration extra ``unroll`` of the reference class feeds only
its visualisation and is omitted. Budget per plan(): 500 * H predicted steps (two-rooms 45,000
of 360,000; DINO-WM 3,000 of 54,000).
"""

_FILE = "jepa-wms/custom_planner.py"

_CLASS = '''\
class CustomPlanner(Planner):
    """GD planner (JEPA-WMs GradientDescentPlanner defaults)."""

    ITERATIONS = 500
    LR = 1.0
    ACTION_NOISE = 0.003
    VAR_SCALE = 1.0

    def __init__(self, unroll, action_dim, horizon, num_samples, n_iters,
                 num_act_stepped=1, action_bound=None, env_name="", **kwargs):
        super().__init__(unroll)
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_act_stepped = num_act_stepped
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def plan(self, z_init, steps_left=None):
        T = min(self.horizon, steps_left) if steps_left else self.horizon
        with torch.enable_grad():
            actions = (torch.randn(1, self.horizon, self.action_dim, device=self.device)
                       * self.VAR_SCALE)[:, :T, :]
            actions.requires_grad = True
            for _ in range(self.ITERATIONS):
                a_t = actions.transpose(0, 1)                                  # [T, 1, A]
                loss = self.objective(self.unroll(z_init, a_t), a_t).mean()
                loss.backward()
                with torch.no_grad():
                    new = actions - self.LR * actions.grad
                    if self.ACTION_NOISE > 0:
                        new += torch.randn_like(new) * self.ACTION_NOISE
                    actions.copy_(new)
                actions.grad.zero_()
        return PlanningResult(actions=actions.squeeze(0).detach())
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 83, "end_line": 103, "content": _CLASS},
]
