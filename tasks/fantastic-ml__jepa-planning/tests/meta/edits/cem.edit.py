"""CEM (cross-entropy method) -- the reference planner of both world-model papers.

Port of the two reference implementations, one per codebase, each with that codebase's
own configuration for its environment:

* two-rooms: eb_jepa/planning.py CEMPlanner (facebookresearch/eb_jepa @ 966e61e9,
  planning.py:539-658) with examples/ac_video_jepa/cfgs/planning_cem.yaml:
  num_elites 20, var_scale 1.5, max_norms [2.45] (sampled 2-D actions rescaled onto the
  norm ball before evaluation), returns the elite mean.
* pusht / wall: evals/simu_env_planning/planning/planning/planner.py CEMPlanner
  (facebookresearch/jepa-wms @ 13cf1d9c, planner.py:211-344) with the DINO-WM planning
  configuration of JEPA-WMs Table 10 (configs/evals/simu_env_planning/{pt,wall}/dino-wm):
  num_elites 10, var_scale 1.0, momentum 0, the "mean sample inclusion trick"
  (sample 0 of every iteration is the current mean), no clipping, returns mean[:m].

N (num_samples), J (n_iters) and H are the harness-given budget (200/20/90 and 300/30/6).
The per-iteration extra ``unroll(mean)`` of the jepa-wms class feeds only its plan
visualisation and is omitted.
"""

_FILE = "jepa-wms/custom_planner.py"

_CLASS = '''\
class CustomPlanner(Planner):
    """CEM (eb_jepa CEMPlanner for two-rooms, jepa-wms CEMPlanner for the DINO-WM envs)."""

    CONFIGS = {
        "two-rooms": dict(num_elites=20, var_scale=1.5, max_norm=2.45, mean_inclusion=False),
        "pusht": dict(num_elites=10, var_scale=1.0, max_norm=None, mean_inclusion=True),
        "wall": dict(num_elites=10, var_scale=1.0, max_norm=None, mean_inclusion=True),
    }

    def __init__(self, unroll, action_dim, horizon, num_samples, n_iters,
                 num_act_stepped=1, action_bound=None, env_name="", **kwargs):
        super().__init__(unroll)
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_samples = num_samples
        self.n_iters = n_iters
        self.num_act_stepped = num_act_stepped
        self.cfg = self.CONFIGS.get(env_name, self.CONFIGS["pusht"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @torch.no_grad()
    def plan(self, z_init, steps_left=None):
        plan_length = min(self.horizon, steps_left) if steps_left else self.horizon
        c = self.cfg
        mean = torch.zeros(plan_length, self.action_dim, device=self.device)
        std = c["var_scale"] * torch.ones(plan_length, self.action_dim, device=self.device)
        for _ in range(self.n_iters):
            actions = mean.unsqueeze(1) + std.unsqueeze(1) * torch.randn(
                plan_length, self.num_samples, self.action_dim, device=self.device)
            if c["mean_inclusion"]:
                actions[:, 0, :] = mean
            if c["max_norm"] is not None:
                eps = 1e-6
                norms = actions.norm(dim=-1, keepdim=True)
                coeff = torch.min(torch.max(norms, torch.zeros_like(norms)),
                                  torch.ones_like(norms) * c["max_norm"]) / (norms + eps)
                actions = actions * coeff
            cost = self.cost_function(actions, z_init)                      # [B]
            elite_idxs = torch.topk(-cost, c["num_elites"], dim=0).indices
            elite_actions = actions[:, elite_idxs]                            # [T, E, A]
            mean = torch.mean(elite_actions, dim=1)
            std = torch.std(elite_actions, dim=1)
        return PlanningResult(actions=mean)
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 83, "end_line": 103, "content": _CLASS},
]
