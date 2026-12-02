"""iCEM -- improved cross-entropy method (Pinneri et al., CoRL 2020, arXiv:2008.06389,
"Sample-efficient Cross-Entropy Method for Real-time Planning"; reference code
martius-lab/iCEM icem/controllers/icem.py).

Mechanisms (paper Alg. 1 / Suppl. E.1, reference code): colored 1/f^beta action noise
(rFFT, as colorednoise.powerlaw_psd_gaussian, incl. its sqrt(2) DC/Nyquist correction),
normalised to unit variance per step (see the deviation below),
beta = 2.5 (the learned-model PlaNet setting); sample-count decay by gamma = 1.25 per
iteration floored at 2K; K = 10 elites, the paper's fixed elite-set size for every experiment
and budget (Table S5; reference icem/settings/defaults/i-cem-blitz.json "elites_size": 10,
icem.py num_elites = min(elites_size, N // 2)); a fraction 0.3 of the elites carried to the next
iteration (their costs are cached, not re-evaluated) and, shifted by one step, to the next
environment step; momentum alpha = 0.1 on mean and std; best-so-far memory; the executed
sequence is the best-so-far unless the final mean scores lower. The shift is reset at the
start of every episode (set_objective is called once per episode).

Budget: the paper compares planners at equal numbers of evaluated trajectories (Table S4
"4000-budget": 900 samples x 10 iterations). Here 10 iterations are kept and the initial
sample count N0 is the largest that fits the harness budget num_samples * n_iters
trajectories (incl. the re-evaluated shifted elites and the final-mean check): 897 for
two-rooms (200 x 20 = 4000; the paper's own 4000-budget row is 10 iterations / N 900), 2018 for
the DINO-WM envs (300 x 30 = 9000).
Initial std / action limit per env = the reference CEM of each codebase (two-rooms: 1.5
with the 2.45 norm projection; DINO-WM: 1.0, no projection).

Deviation (noise scale): colorednoise.powerlaw_psd_gaussian divides by a sigma that leaves the
DC component out of the sum while the DC component stays in the signal, so its output has a
per-step standard deviation of 1.15-1.20 for these horizons (1.197 at 6 steps, beta 2.5), not 1.
The reference code multiplies that noise by the fitted std and clips to the environment's action
box (icem.py sample_action_sequences); the Push-T / Wall settings have no action bound (the
reference CEM configuration), so the factor would widen the sampling distribution again at every
iteration. Here the sequence is divided by its exact standard deviation (DC and Nyquist terms
included), i.e. unit-variance colored noise with the same spectrum; unit scale is also what
stable-worldmodel's ICEMSolver uses (each colored sequence divided by its own std).
"""

_FILE = "jepa-wms/custom_planner.py"

_CLASS = '''\
class CustomPlanner(Planner):
    """iCEM (Pinneri et al. 2020): colored noise, sample decay, elite reuse, shift, momentum."""

    CONFIGS = {
        "two-rooms": dict(std=1.5, max_norm=2.45),
        "pusht": dict(std=1.0, max_norm=None),
        "wall": dict(std=1.0, max_norm=None),
    }
    ICEM_ITERS = 10
    GAMMA = 1.25
    ELITES = 10
    REUSE = 0.3
    ALPHA = 0.1
    BETA = 2.5

    def __init__(self, unroll, action_dim, horizon, num_samples, n_iters,
                 num_act_stepped=1, action_bound=None, env_name="", **kwargs):
        super().__init__(unroll)
        self.action_dim = action_dim
        self.horizon = horizon
        self.cfg = self.CONFIGS.get(env_name, self.CONFIGS["pusht"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        budget = int(num_samples) * int(n_iters)
        n0 = budget
        while n0 > 10 and self._traj_count(n0) > budget:
            n0 -= 1
        self.n0 = n0
        self.chunk = int(num_samples)          # evaluate in batches no larger than the reference N
        self.elites = self._elites(n0)
        self._reset_shift()

    def _elites(self, n0):
        return max(2, min(self.ELITES, n0 // 2))

    def _schedule(self, n0):
        k = self._elites(n0)
        ns, n = [], n0
        for i in range(self.ICEM_ITERS):
            if i > 0:
                n = max(2 * k, int(n / self.GAMMA))
            ns.append(n)
        return ns, k

    def _traj_count(self, n0):
        ns, k = self._schedule(n0)
        return sum(ns) + int(k * self.REUSE) + 1      # + shifted elites (iter 0) + final-mean check

    def _reset_shift(self):
        self._mean = None
        self._std = None
        self._kept = None

    def set_objective(self, objective):
        super().set_objective(objective)
        self._reset_shift()                             # new episode

    def _colored_noise(self, T, N, A):
        if T <= 1:
            return torch.randn(T, N, A, device=self.device)
        f = torch.fft.rfftfreq(T, device=self.device).clone()
        f[0] = 1.0 / T
        s = f ** (-self.BETA / 2.0)
        # exact std of the synthesised sequence: DC (x sqrt 2), interior bins, Nyquist (x sqrt 2)
        v = 2.0 * s[0] ** 2 + 4.0 * (s[1:] ** 2).sum()
        if T % 2 == 0:
            v = v - 2.0 * s[-1] ** 2
        sigma = torch.sqrt(v) / T
        sr = torch.randn(N, A, s.shape[0], device=self.device) * s
        si = torch.randn(N, A, s.shape[0], device=self.device) * s
        si[..., 0] = 0.0
        sr[..., 0] = sr[..., 0] * (2 ** 0.5)
        if T % 2 == 0:
            si[..., -1] = 0.0
            sr[..., -1] = sr[..., -1] * (2 ** 0.5)
        x = torch.fft.irfft(torch.complex(sr, si), n=T, dim=-1) / sigma
        return x.permute(2, 0, 1)                       # [T, N, A]

    def _cost(self, acts, z_init):
        # memory only: the sequences are scored in chunks of at most N (same model calls)
        return torch.cat([self.cost_function(acts[:, i:i + self.chunk], z_init)
                          for i in range(0, acts.shape[1], self.chunk)], dim=0)

    def _project(self, a):
        if self.cfg["max_norm"] is None:
            return a
        n = a.norm(dim=-1, keepdim=True)
        return a * (self.cfg["max_norm"] / n.clamp(min=1e-6)).clamp(max=1.0)

    @torch.no_grad()
    def plan(self, z_init, steps_left=None):
        T = min(self.horizon, steps_left) if steps_left else self.horizon
        std0 = self.cfg["std"]
        if self._mean is None or self._mean.shape[0] != T:
            mean = torch.zeros(T, self.action_dim, device=self.device)
            std = std0 * torch.ones(T, self.action_dim, device=self.device)
            prev = None
        else:
            mean = torch.empty_like(self._mean)
            mean[:-1] = self._mean[1:]
            mean[-1] = self._mean[-1]
            std = std0 * torch.ones_like(self._std)
            prev = None
            if self._kept is not None:
                ke = torch.zeros_like(self._kept)
                ke[:-1] = self._kept[1:]
                ke[-1] = mean[-1] + std[-1] * self._colored_noise(1, ke.shape[1], self.action_dim)[0]
                prev = ke
        ns, K = self._schedule(self.n0)
        n_reuse = int(K * self.REUSE)
        best_cost, best = float("inf"), None
        it_elites, it_cost = None, None
        for i, n in enumerate(ns):
            acts = mean.unsqueeze(1) + std.unsqueeze(1) * self._colored_noise(T, n, self.action_dim)
            acts = self._project(acts)
            if i == 0 and prev is not None and n_reuse > 0:
                acts = torch.cat([acts, self._project(prev[:, :n_reuse])], dim=1)
                cost = self._cost(acts, z_init)
            elif i > 0 and it_elites is not None and n_reuse > 0:
                fresh = self._cost(acts, z_init)
                acts = torch.cat([acts, it_elites[:, :n_reuse]], dim=1)
                cost = torch.cat([fresh, it_cost[:n_reuse]], dim=0)
            else:
                cost = self._cost(acts, z_init)
            j = int(cost.argmin())
            if float(cost[j]) < best_cost:
                best_cost, best = float(cost[j]), acts[:, j].clone()
            idx = torch.topk(-cost, K, dim=0).indices
            el, elc = acts[:, idx], cost[idx]
            mean = (1.0 - self.ALPHA) * el.mean(dim=1) + self.ALPHA * mean
            std = (1.0 - self.ALPHA) * el.std(dim=1) + self.ALPHA * std
            it_elites, it_cost = el, elc
        mean_cost = float(self._cost(self._project(mean.unsqueeze(1)), z_init)[0])
        out = best if best_cost < mean_cost else self._project(mean.unsqueeze(1))[:, 0]
        self._mean, self._std, self._kept = mean, std, it_elites
        return PlanningResult(actions=out)
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 83, "end_line": 103, "content": _CLASS},
]
