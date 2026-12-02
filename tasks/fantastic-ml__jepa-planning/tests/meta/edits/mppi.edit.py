"""MPPI (model predictive path integral, Williams et al. 2015, arXiv:1509.01149) with elite
selection -- the planner EB-JEPA reports as its best on Two Rooms (Table 4, 97 +- 2%).

Port of the two reference implementations, each with its own codebase's configuration:

* two-rooms: eb_jepa/planning.py MPPIPlanner (facebookresearch/eb_jepa @ 966e61e9,
  planning.py:661-792) with examples/ac_video_jepa/cfgs/planning_mppi.yaml: num_elites 20,
  max_std 2 (the class default -- MPPIPlanner does not read the yaml's var_scale),
  temperature 0.005, weights exp(temperature * (min_cost - cost)) over the elites, final
  action = one elite sequence drawn with those weights; GCAgent.act calls it with
  eval_mode=True (no execution noise).
* pusht / wall: the same EB-JEPA MPPI configuration (20 elites, max_std 2, temperature 0.005,
  no execution noise). jepa-wms ships no MPPI evaluation config for Push-T / Wall, and its
  MPPIPlanner CLASS defaults (64 elites, temperature 0.5, + std * N(0,1) execution noise) are not
  an evaluation setting: with them exp(0.5 * (min - cost)) puts all the weight on one sample
  from the first iteration on. The planner code is jepa-wms MPPIPlanner
  (planner.py:347-477), which is line-for-line the eb_jepa one apart from the defaults.

Budget: N / J / H from the harness. The paper's Algorithm 1 writes the weights as
exp(-S / tau); both codebases multiply by ``temperature`` instead -- the code is the
reference, so it is ported as written. The per-iteration extra unroll(mean) of the
jepa-wms class (visualisation only) is omitted.
"""

_FILE = "jepa-wms/custom_planner.py"

_CLASS = '''\
class CustomPlanner(Planner):
    """MPPI with elite selection (eb_jepa MPPIPlanner / jepa-wms MPPIPlanner)."""

    CONFIGS = {
        "two-rooms": dict(num_elites=20, max_std=2.0, temperature=0.005, exec_noise=False),
        "pusht": dict(num_elites=20, max_std=2.0, temperature=0.005, exec_noise=False),
        "wall": dict(num_elites=20, max_std=2.0, temperature=0.005, exec_noise=False),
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
        std = c["max_std"] * torch.ones(plan_length, self.action_dim, device=self.device)
        for _ in range(self.n_iters):
            actions = mean.unsqueeze(1) + std.unsqueeze(1) * torch.randn(
                plan_length, self.num_samples, self.action_dim, device=self.device)
            cost = self.cost_function(actions, z_init).unsqueeze(1)          # [B, 1]
            elite_idxs = torch.topk(-cost.squeeze(1), c["num_elites"], dim=0).indices
            elite_loss, elite_actions = cost[elite_idxs], actions[:, elite_idxs]
            min_cost = cost.min(0)[0]
            score = torch.exp(c["temperature"] * (min_cost - elite_loss[:, 0]))
            score /= score.sum(0)
            mean = torch.sum(score.unsqueeze(0).unsqueeze(2) * elite_actions, dim=1) / (score.sum(0) + 1e-9)
            std = torch.sqrt(torch.sum(score.unsqueeze(0).unsqueeze(2)
                                       * (elite_actions - mean.unsqueeze(1)) ** 2, dim=1) / (score.sum(0) + 1e-9))
        p = score.cpu().numpy().astype(np.float64)
        p = p / p.sum()
        chosen = elite_actions[:, np.random.choice(np.arange(p.shape[0]), p=p)].clone()   # [T, A]
        if c["exec_noise"]:
            m = self.num_act_stepped
            chosen[:m] = chosen[:m] + std[:m] * torch.randn(self.action_dim, device=std.device)
        return PlanningResult(actions=chosen)
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 83, "end_line": 103, "content": _CLASS},
]
