"""DIAL-MPC -- diffusion-inspired annealing for sampling-based MPC (Xue et al., ICRA 2025,
arXiv:2409.15610; LeCAR-Lab/dial-mpc @ 871c84f1).

Port of Algorithm 1 / eq. (7) and of dial_mpc/core/dial_core.py (MBDPI.reverse_once and the
receding-horizon loop of main()):

* every plan() runs n_diffuse annealing iterations (Ndiffuse = 2; Ndiffuse_init = 10 on the
  first plan of an episode and whenever the previous plan was executed in full, i.e. when
  there is no warm start). Iteration i samples
  Y = Ybar + sigma_i,h * eps with the dual-loop kernel
  sigma_i,h = traj_diffuse_factor ** i * horizon_diffuse_factor ** (Hnode * (1 - h / (H - 1)))
  (outer trajectory-level annealing: 1, 0.5, 0.25, ...; inner action-level annealing over the
  horizon, eq. (7): the nearest action gets the smallest kernel);
* the current mean Ybar is evaluated together with the samples; the update is the MPPI
  softmax of the reward normalised by its standard deviation,
  w = softmax((R - R(Ybar)) / std(R) / temp_sample), Ybar <- sum_n w_n Y_n (R = -cost);
* receding horizon: after the first m actions are executed the mean is shifted by m and
  the tail filled with zeros (shift_Y_from_u).

Hyper-parameters: dial_mpc/examples/unitree_go2_trot.yaml (Ndiffuse 2, Ndiffuse_init 10,
temp_sample 0.05, horizon_diffuse_factor 0.9, traj_diffuse_factor 0.5, update_method mppi,
sigma_scale 1, Hnode 4).

Deviations: (1) actions are optimised per step instead of through
the code's quadratic-spline control nodes (Hnode + 1 nodes interpolated over Hsample steps,
a torque-smoothing device with no configuration for these horizons); the node-indexed
action-level kernel is kept by mapping step h to node position Hnode * h / (H - 1).
(2) The code freezes the first node (it is being executed while the robot re-plans); the
harness executes plan() synchronously, so every action is optimised. (3) The code's
clip to [-1, 1] is replaced by each environment's own action set (two-rooms: the 2.45 step
norm ball, as the reference CEM; DINO-WM: unbounded normalised actions). (4) Nsample is
sized to the counted budget per call: (N * J) // n_diffuse - 1 samples plus the mean, evaluated
in chunks (memory only, the same predictions).
"""

_FILE = "jepa-wms/custom_planner.py"

_CLASS = '''\
class CustomPlanner(Planner):
    """DIAL-MPC (Xue et al., ICRA 2025): dual-loop annealed MPPI with a receding-horizon warm start."""

    N_DIFFUSE = 2
    N_DIFFUSE_INIT = 10
    TEMP_SAMPLE = 0.05
    HORIZON_DIFFUSE_FACTOR = 0.9
    TRAJ_DIFFUSE_FACTOR = 0.5
    SIGMA_SCALE = 1.0
    H_NODE = 4
    CHUNK = {"two-rooms": 4000, "pusht": 300, "wall": 300}

    def __init__(self, unroll, action_dim, horizon, num_samples, n_iters,
                 num_act_stepped=1, action_bound=None, env_name="", **kwargs):
        super().__init__(unroll)
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_samples = num_samples
        self.n_iters = n_iters
        self.num_act_stepped = num_act_stepped
        self.action_bound = action_bound
        self.chunk = self.CHUNK.get(env_name, 300)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ybar = None

    def set_objective(self, objective):
        super().set_objective(objective)
        self.ybar = None                      # new episode: no warm start

    def _project(self, a):
        if self.action_bound is None:
            return a
        n = a.norm(dim=-1, keepdim=True)
        return a * torch.clamp(self.action_bound / (n + 1e-6), max=1.0)

    def _cost(self, actions, z_init):
        costs = []
        for s in range(0, actions.shape[1], self.chunk):
            costs.append(self.cost_function(actions[:, s:s + self.chunk], z_init))
        return torch.cat(costs)

    @torch.no_grad()
    def plan(self, z_init, steps_left=None):
        H = min(self.horizon, steps_left) if steps_left else self.horizon
        if self.ybar is None:
            ybar = torch.zeros(H, self.action_dim, device=self.device)
            n_diffuse = self.N_DIFFUSE_INIT
        else:
            ybar = self.ybar[:H]
            if ybar.shape[0] < H:
                ybar = torch.cat([ybar, torch.zeros(H - ybar.shape[0], self.action_dim, device=self.device)])
            n_diffuse = self.N_DIFFUSE
        n_sample = (self.num_samples * self.n_iters) // n_diffuse - 1
        h = torch.arange(H, device=self.device, dtype=torch.float32)
        node_pos = self.H_NODE * h / max(H - 1, 1)
        sigma_h = self.SIGMA_SCALE * self.HORIZON_DIFFUSE_FACTOR ** (self.H_NODE - node_pos)
        for i in range(n_diffuse):
            sigma = sigma_h * self.TRAJ_DIFFUSE_FACTOR ** i                     # [H]
            eps = torch.randn(H, n_sample, self.action_dim, device=self.device)
            Y = ybar.unsqueeze(1) + sigma.view(H, 1, 1) * eps
            Y = torch.cat([Y, ybar.unsqueeze(1)], dim=1)                       # mean evaluated last
            Y = self._project(Y)
            rews = -self._cost(Y, z_init)                                       # [n_sample + 1]
            logp0 = (rews - rews[-1]) / rews.std(unbiased=False) / self.TEMP_SAMPLE
            w = torch.softmax(logp0, dim=0)
            ybar = torch.einsum("n,tna->ta", w, Y)
        m = self.num_act_stepped
        # receding horizon: shift by the executed actions; if nothing is carried over (m >= H)
        # the next plan starts from zeros again, i.e. like the first plan (Ndiffuse_init)
        self.ybar = None if m >= H else torch.cat([ybar[m:], torch.zeros(m, self.action_dim, device=self.device)])
        return PlanningResult(actions=ybar)
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 83, "end_line": 103, "content": _CLASS},
]
