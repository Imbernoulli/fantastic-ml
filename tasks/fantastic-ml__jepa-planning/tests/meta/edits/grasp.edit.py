"""GRASP -- parallel stochastic gradient-based planning with virtual latent states
(Psenka, Rabbat, Krishnapriyan, LeCun & Bar, arXiv:2602.00475).

Paper algorithm (Alg. 1, eqs. 8-15): virtual latent states s_1..s_{T-1} between the current latent
s_0 and the goal latent g are optimised jointly with the actions on the lifted loss
  sum_t ||F(sg(s_t), a_t) - s_{t+1}||^2  +  goal shaping  sum_t ||F(sg(s_t), a_t) - g||^2
(stop-gradient on the state inputs, s_T = g), with Gaussian noise on the virtual states after
every step and a periodic "sync" of the actions on the full-rollout objective ||s_T(a) - g||^2.

The paper's own planner (michael-psenka/grasp planning/grasp.py) executes its current plan in the
simulator every 10 optimisation steps and stops at the first success. Here a planner returns one
plan and never sees the environment, so both branches are the authors' implementations of that
form, which run a fixed number of steps and return the output of the last sync:

* pusht / pusht-d50 / wall: the authors' adapter for the JEPA-WMs codebase,
  michael-psenka/jepa-wms-grasp @ 2d81ea8d (CC-BY-NC 4.0, as JEPA-WMs itself),
  evals/simu_env_planning/planning/planning/planner.py ``GRASPPlanner`` (plan() :950-1057,
  _compute_grasp_loss() :833-867, _cem_sync_step() :889-948), with the sync the authors use for
  Push-T, michael-psenka/le-wm-grasp @ 94be3c42 (MIT) config/eval/solver/grasp_cem_sync.yaml:
  750 steps, Adam (states lr_s, actions lr_a), states initialised on the line s_0 -> g, actions
  at zero, state noise after every step; every 50 steps a CEM sync of the actions on the
  terminal latent distance sum (s_T(a) - g)^2: 5 iterations x 64 samples, 8 elites, the first
  iteration's per-step variance = the mean squared gap between the rolled-out and the virtual
  states (+ 0.01), later ones the elite variance averaged over the action dimensions (+ 0.01).
  The plan length is the remaining goal distance ``steps_left`` (the paper plans over the whole
  goal distance, plan.py:180-181; the harness executes the first ``num_act_stepped`` actions).
* two-rooms (EB-JEPA): the authors' LeWM adapter le-wm-grasp grasp_solver.py ``GRASPSolver``
  with its TwoRoom solver config config/eval/solver/grasp.yaml: 750 steps, lr_s 0.1, lr_a 0.005,
  state noise 0.005, GD sync every 50 steps x 10 Adam steps lr 0.05, mean-squared losses.

Deviations:
(1) The number of sync periods is the configured one (15) unless the counted rollout budget of
    the setting allows fewer: per period 50 lifted steps (T predicted steps each) + one rollout
    of the current actions + 5 x 64 sampled rollouts, i.e. 371 * T; N * J * H = 54,000 gives 15
    periods up to T = 9 and 14 at T = 10.
(2) The virtual states are the visual latent; the checkpoints carry proprioception as separate
    tokens the planner does not hold, so the proprio context of every prediction is the current
    observation's (the adapter's _make_context does the same).
(3) The T one-step predictions of an optimisation step are one batched predictor call, and the
    64 sampled rollouts of a CEM iteration are one batched call (the adapter loops over them;
    same predicted steps, same values).
"""

_FILE = "jepa-wms/custom_planner.py"

_CLASS = '''\
class CustomPlanner(Planner):
    """GRASP (Psenka et al., 2026): lifted virtual-state gradient planning with stochastic state
    updates and periodic full-rollout syncs (the authors' JEPA-WMs adapter with the CEM sync on
    the Push-T / Wall settings, their LeWM TwoRoom adapter on two-rooms)."""

    DWM = dict(opt_steps=750, lr_s=0.1, lr_a=0.005, state_noise_scale=0.005,
               schedule_decay=False, init_noise_scale=0.1, min_noise_scale=0.0,
               init_goal_weight=1.0, min_goal_weight=0.0,
               gd_interval=50, gd_opt_steps=5, cem_sync_samples=64, cem_sync_topk=8,
               cem_sync_var_scale=1.0, cem_sync_var_min=0.01)
    TWO_ROOMS = dict(opt_steps=750, lr_s=0.1, lr_a=0.005, state_noise_scale=0.005,
                     gd_interval=50, gd_opt_steps=10, gd_lr=0.05)

    def __init__(self, unroll, action_dim, horizon, num_samples, n_iters,
                 num_act_stepped=1, action_bound=None, env_name="", **kwargs):
        super().__init__(unroll)
        self.action_dim = action_dim
        self.horizon = horizon
        self.budget = num_samples * n_iters * horizon
        self.num_act_stepped = num_act_stepped
        self.env_name = env_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def plan(self, z_init, steps_left=None):
        with torch.enable_grad():
            if self.env_name == "two-rooms":
                T = min(self.horizon, steps_left) if steps_left else self.horizon
                a = self._plan_adapter(z_init, T)
            else:
                a = self._plan_cem_sync(z_init, steps_left if steps_left else self.horizon)
        return PlanningResult(actions=a.detach())

    # ---- LeWM adapter (grasp_solver.py GRASPSolver), two-rooms ----------------------------
    def _plan_adapter(self, z_init, T):
        c = self.TWO_ROOMS
        s0 = self.unroll.latent(z_init).to(self.device).float()               # [1, D]
        g = self.objective.goal.to(self.device).float()                       # [1, D]
        nv = T - 1
        if nv > 0:
            tt = torch.linspace(0, 1, nv + 2, device=self.device)[1:-1].view(-1, 1)
            s = (s0 + tt * (g - s0)).clone().detach().requires_grad_(True)  # [T-1, D]
        else:
            s = torch.zeros(0, s0.shape[1], device=self.device)
        a = torch.zeros(T, self.action_dim, device=self.device, requires_grad=True)

        def make_opt(a):
            groups = [{"params": [s], "lr": c["lr_s"]}] if nv > 0 else []
            return torch.optim.Adam(groups + [{"params": [a], "lr": c["lr_a"]}])

        opt = make_opt(a)
        for k in range(c["opt_steps"]):
            opt.zero_grad()
            s_full = torch.cat([s0, s, g], dim=0)                              # [T+1, D]
            pred = self.unroll.predict(z_init, s_full[:T].detach(), a.unsqueeze(0))[1]
            loss = ((pred - s_full[1:]) ** 2).mean(dim=-1).sum() + ((pred - g) ** 2).mean(dim=-1).sum()
            loss.backward()
            opt.step()
            if nv > 0:
                with torch.no_grad():
                    s.add_(c["state_noise_scale"] * torch.randn_like(s))
            if (k + 1) % c["gd_interval"] == 0 and k > 0:
                a_sync = a.detach().clone().requires_grad_(True)
                sync = torch.optim.Adam([a_sync], lr=c["gd_lr"])
                for _ in range(c["gd_opt_steps"]):
                    sync.zero_grad()
                    traj = self.unroll.predict(z_init, s0, a_sync.unsqueeze(1))
                    ((traj[-1] - g) ** 2).mean().backward()
                    sync.step()
                a = a_sync.detach().clone().requires_grad_(True)
                opt = make_opt(a)
        return a

    # ---- JEPA-WMs adapter (GRASPPlanner, sync_mode cem), Push-T / Wall settings ------------
    def _sync_periods(self, T):
        c = self.DWM
        per_period = (c["gd_interval"] + 1 + c["gd_opt_steps"] * c["cem_sync_samples"]) * T
        return min(c["opt_steps"] // c["gd_interval"], self.budget // per_period)

    def _plan_cem_sync(self, z_init, T):
        c = self.DWM
        if self._sync_periods(T) < 1:
            T = min(T, self.horizon)
        s0 = self.unroll.latent(z_init).to(self.device).float()               # [1, D]
        g = self.objective.goal.to(self.device).float()                       # [1, D]
        nv = T - 1
        if nv > 0:
            tt = torch.linspace(0, 1, nv + 2, device=self.device)[1:-1].view(-1, 1)
            s = (s0 + tt * (g - s0)).clone().detach().requires_grad_(True)  # [T-1, D]
        else:
            s = torch.zeros(0, s0.shape[1], device=self.device)
        a = torch.zeros(T, self.action_dim, device=self.device, requires_grad=True)

        def make_opt(a):
            groups = [{"params": [a], "lr": c["lr_a"]}]
            if nv > 0:
                groups.append({"params": [s], "lr": c["lr_s"]})
            return torch.optim.Adam(groups)

        opt = make_opt(a)
        K = c["gd_interval"]
        for k in range(self._sync_periods(T) * K):
            if c["schedule_decay"]:
                frac = (k % K) / max(K - 1, 1)
                noise = c["init_noise_scale"] + (c["min_noise_scale"] - c["init_noise_scale"]) * frac
                goal_w = c["init_goal_weight"] + (c["min_goal_weight"] - c["init_goal_weight"]) * frac
            else:
                noise, goal_w = c["state_noise_scale"], 1.0
            opt.zero_grad()
            s_full = torch.cat([s0, s, g], dim=0)                              # [T+1, D]
            pred = self.unroll.predict(z_init, s_full[:T].detach(), a.unsqueeze(0))[1]   # [T, D]
            loss = ((pred - s_full[1:]) ** 2).mean(dim=-1).sum() \\
                + goal_w * ((pred - g) ** 2).mean(dim=-1).sum()
            loss.backward()
            opt.step()
            if nv > 0 and noise > 0:
                with torch.no_grad():
                    s.add_(noise * torch.randn_like(s))
            if (k + 1) % K == 0:
                a = self._cem_sync(z_init, s0, g, a, s).requires_grad_(True)
                opt = make_opt(a)
        return a

    @torch.no_grad()
    def _cem_sync(self, z_init, s0, g, a, s):
        c = self.DWM
        T, N = a.shape[0], c["cem_sync_samples"]
        mean = a.detach().clone()                                             # [T, A]
        traj = self.unroll.predict(z_init, s0, mean.unsqueeze(1))[:, 0]       # [T+1, D]
        if s.shape[0] > 0:
            dev = ((traj[1:-1] - s.detach()) ** 2).mean(dim=-1)               # [T-1]
            var = c["cem_sync_var_scale"] * torch.cat([dev.mean().view(1), dev]) + c["cem_sync_var_min"]
        else:
            var = c["cem_sync_var_scale"] * ((traj[-1] - g[0]) ** 2).mean().view(1) + c["cem_sync_var_min"]
        var = var.view(T, 1)                                                  # per step, all action dims
        for _ in range(c["gd_opt_steps"]):
            samples = mean.unsqueeze(1) + var.sqrt().unsqueeze(1) * torch.randn(
                T, N, self.action_dim, device=self.device)                    # [T, N, A]
            s_T = self.unroll.predict(z_init, s0.expand(N, -1), samples)[-1]  # [N, D]
            cost = ((s_T - g) ** 2).sum(dim=-1)
            elite = samples[:, torch.topk(cost, c["cem_sync_topk"], largest=False).indices]   # [T, E, A]
            mean = elite.mean(dim=1)
            var = elite.var(dim=1).mean(dim=-1, keepdim=True) + c["cem_sync_var_min"]
        return mean
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 83, "end_line": 103, "content": _CLASS},
]
