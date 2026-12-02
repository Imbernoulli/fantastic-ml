"""Random shooting MPC -- the zero-iteration sampling planner (Nagabandi et al. 2018,
arXiv:1708.02596, Sec. IV-C "random-sampling shooting method"; Chua et al. 2018 PETS use it
as the RS baseline): draw the whole budget of action sequences at once from the planners'
initial proposal distribution, evaluate them with the world model, execute the best.

Budget: N * J sequences of length H in ONE batch-evaluation pass (the same total model
calls as N samples x J iterations of CEM / MPPI); split into J chunks of N only to bound
GPU memory. Proposal = the initial Gaussian of the reference CEM of each codebase
(two-rooms: std 1.5 with the 2.45 norm projection, eb_jepa planning_cem.yaml;
DINO-WM envs: std 1.0, jepa-wms CEMPlanner var_scale).
"""

_FILE = "jepa-wms/custom_planner.py"

_CLASS = '''\
class CustomPlanner(Planner):
    """Random shooting: best of N * J random action sequences."""

    CONFIGS = {
        "two-rooms": dict(std=1.5, max_norm=2.45),
        "pusht": dict(std=1.0, max_norm=None),
        "wall": dict(std=1.0, max_norm=None),
    }

    def __init__(self, unroll, action_dim, horizon, num_samples, n_iters,
                 num_act_stepped=1, action_bound=None, env_name="", **kwargs):
        super().__init__(unroll)
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_samples = num_samples
        self.n_iters = n_iters
        self.cfg = self.CONFIGS.get(env_name, self.CONFIGS["pusht"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @torch.no_grad()
    def plan(self, z_init, steps_left=None):
        plan_length = min(self.horizon, steps_left) if steps_left else self.horizon
        c = self.cfg
        best_cost, best = float("inf"), None
        for _ in range(self.n_iters):
            actions = c["std"] * torch.randn(plan_length, self.num_samples, self.action_dim, device=self.device)
            if c["max_norm"] is not None:
                norms = actions.norm(dim=-1, keepdim=True)
                actions = actions * (c["max_norm"] / norms.clamp(min=1e-6)).clamp(max=1.0)
            cost = self.cost_function(actions, z_init)
            i = int(cost.argmin())
            if float(cost[i]) < best_cost:
                best_cost, best = float(cost[i]), actions[:, i].clone()
        return PlanningResult(actions=best)
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 83, "end_line": 103, "content": _CLASS},
]
