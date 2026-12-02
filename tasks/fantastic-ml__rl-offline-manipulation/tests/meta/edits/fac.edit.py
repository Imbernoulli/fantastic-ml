"""FAC (Flow Actor-Critic) baseline -- rigorous codebase edit ops.

Paper: Chae et al., "Flow Actor-Critic for Offline Reinforcement Learning", ICLR 2026,
arXiv:2602.18015.
Official code: github.com/JongseongChae/FAC @ c05939f1c21fa6bba7a5225e1845cbcc407ba559
(JAX/Flax). Port of agents/fac.py (FACAgent.critic_loss with the offline batch-adaptive
threshold, actor_loss, bc_loss, update / target_update, sample_actions,
compute_flow_actions, make_divergence_hutchinson + logprob_given_actions, create,
get_config), main.py (flow-proxy pre-training: 250 epochs at the size-dependent BC
batch, then log-density of every dataset transition, then 1M actor-critic steps),
utils/datasets.py (compute_and_attach_estimated_logp), utils/networks.py (MLP, Value,
ActorVectorField, default_init) and envs/env_utils.py + envs/d4rl_utils.py (data).

Hyperparameters (paper App. G.3, Tab. 7 p.33 and Tab. 8(d) p.34; get_config; README
"FAC on D4RL" Adroit commands):
  lr 3e-4 (actor-critic Adam over critic + one-step actor), lr_bc 3e-4 (separate Adam
  for the flow behaviour proxy), batch 256, 4x512 MLPs, GELU (tanh approximation, flax
  default), critic LayerNorm, no actor / proxy LayerNorm, discount 0.995, tau 0.005,
  2 critics with q_agg = min (D4RL), 10 Euler steps, Q-normalised actor loss,
  distillation loss on, linear weight w = clip(1 - exp(logp_pi - logp_beta), 0, 1),
  batch-adaptive threshold (D4RL default), log-density by Hutchinson's estimator with
  8 Rademacher probes ('hutch-rade', Adroit), flow proxy 250 epochs with BC batch
  256 x (1 if |D| < 1e5, 4 if |D| < 5e5, else 16) (main.py), 1M actor-critic steps.
  Per dataset (alpha = critic penalty, lambda = actor regularisation), Tab. 8(d):
    pen-human-v1 (10.0, 0.3), pen-cloned-v1 (1.0, 0.1), door-cloned-v1 (5.0, 10.0)
    [also door-human (1.0, 3.0), hammer-human (0.5, 0.03), hammer-cloned (0.5, 1.0),
    relocate-human / -cloned (5.0, 10.0)].
  OGBench single-task (main.tex l.1329-1344, l.1375-1378): (alpha, lambda) = (1.0, 1.0)
  cube-double / (5.0, 0.3) puzzle-4x4, q_agg mean, exact log-density (trace of the
  Jacobian), discount 0.995, 1M steps, 250 proxy epochs -- the same code path otherwise.
Data: d4rl.qlearning_dataset transitions (= this task's buffer), dataset actions clipped
to [-1+1e-5, 1-1e-5] before the proxy, the log-densities and the critic use them,
mask = 1 - terminal, raw rewards, no state normalisation.
Evaluation: the one-step policy with a fresh N(0, I) noise per action, clipped to
[-1, 1] (FACAgent.sample_actions; evaluate() passes temperature 0, which
sample_actions ignores).

Provenance: faithful, with ONE hyperparameter fill-in (paper gives no config for this dataset):
  * pen-expert-v1 is not in FAC's evaluation (Tab. 8(d) lists only human / cloned).
    The paper's only rule for unlisted tasks (App. F.1, p.27) is OGBench-specific:
    "For each task category, we select the best hyperparameters on its default task
    and evaluate the remaining tasks with the same ones"; D4RL Adroit has no default
    task. Used here: the pen-cloned values (alpha 1.0, lambda 0.1) -- the listed pen
    dataset of the same kind (~5e5 transitions of policy rollouts, same BC batch
    4 x 256 and proxy length) as pen-expert, rather than pen-human (5k teleoperation
    transitions).
Mechanics of the port:
  * The first train() call runs the official pre-training phase (flow proxy for 250
    epochs on its own uniform batches, then the log-density of every transition, in
    chunks of the BC batch, as compute_and_attach_estimated_logp); every call then does
    one actor-critic update, so the fixed loop's 1M calls are FAC's 1M AC steps.
    Batches are drawn by the algorithm (uniform with replacement, as Dataset.sample)
    because the critic needs the per-transition log-density of the sampled indices.
  * Gradient routing equals jax.grad of critic_loss + actor_loss w.r.t. the
    actor-critic params: the penalty / next actions come from the pre-update one-step
    actor without gradient, the log-densities are stop-gradient, the actor's Q term
    uses the critic without gradient to it, the distillation target is the frozen
    proxy's Euler solution.
  * The target critic is soft-updated from the POST-update critic params
    (FACAgent.target_update reads the new network's params, unlike FQL).
  * Hutchinson: e^T J e per sample is computed for all 8 probes at once as one
    vector-Jacobian product over the probe-replicated batch (rows are independent, so
    this equals the per-sample jax.vjp); probes are drawn i.i.d. per (step, sample).
  * Module check vs the official Flax code (jax 0.5.3 / flax 0.10.4, float32, same
    weights, the official RNG draws reproduced from its key splitting and injected):
    critic / one-step actor / proxy forwards and compute_flow_actions <= 1e-6 relative;
    the Hutchinson log-density 1e-7 relative (|logp| ~ 28), and the exact-trace density
    the same; one BC update (loss, every gradient, Adam step) and four consecutive
    actor-critic updates from identical states incl. Adam moments (losses, every
    gradient <= 1.1e-5 relative, Adam step, post-update target critic) agree; the only
    post-Adam differences > 1e-6 are elements whose gradient is ~1e-7 of the largest
    (sign of Adam's first normalised step).
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_FAC_ALGORITHM = """\
class _EnsembleDense(nn.Module):
    \"\"\"n independent Dense layers (flax nn.vmap'ed Dense), kernel (n, in, out).\"\"\"

    def __init__(self, n: int, in_dim: int, out_dim: int):
        super().__init__()
        # flax default_init(): variance_scaling(1.0, 'fan_avg', 'uniform') = xavier uniform
        bound = float(np.sqrt(6.0 / (in_dim + out_dim)))
        self.weight = nn.Parameter(torch.empty(n, in_dim, out_dim).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(n, 1, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class _FlaxMLP(nn.Module):
    \"\"\"utils/networks.py MLP (Dense -> gelu -> [LayerNorm]) for an ensemble of n members.

    Input (B, in) or (n, B, in); output (n, B, out).\"\"\"

    def __init__(self, n: int, in_dim: int, hidden_dims, out_dim: int, layer_norm: bool):
        super().__init__()
        self.n = n
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        self.layers = nn.ModuleList(
            [_EnsembleDense(n, dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.layer_norm = layer_norm
        if layer_norm:
            self.ln_scale = nn.ParameterList(
                [nn.Parameter(torch.ones(n, 1, h)) for h in hidden_dims])
            self.ln_bias = nn.ParameterList(
                [nn.Parameter(torch.zeros(n, 1, h)) for h in hidden_dims])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.n, -1, -1)
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < last:
                x = F.gelu(x, approximate="tanh")
                if self.layer_norm:
                    x = F.layer_norm(x, (x.shape[-1],), eps=1e-6)
                    x = x * self.ln_scale[i] + self.ln_bias[i]
        return x


class FlowValue(nn.Module):
    \"\"\"networks.Value: ensemble critic Q(s, a) -> (n, B).\"\"\"

    def __init__(self, in_dim: int, hidden_dims=(512, 512, 512, 512), n: int = 2,
                 layer_norm: bool = True):
        super().__init__()
        self.net = _FlaxMLP(n, in_dim, hidden_dims, 1, layer_norm)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat(inputs, dim=-1)).squeeze(-1)


class ActorVectorField(nn.Module):
    \"\"\"networks.ActorVectorField: v(s, x[, t]) -> (B, action_dim).\"\"\"

    def __init__(self, in_dim: int, action_dim: int, hidden_dims=(512, 512, 512, 512),
                 layer_norm: bool = False):
        super().__init__()
        self.net = _FlaxMLP(1, in_dim, hidden_dims, action_dim, layer_norm)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat(inputs, dim=-1))[0]


class OneStepFlowActor(nn.Module):
    \"\"\"FAC one-step flow policy a(s, z), z ~ N(0, I); eval_action = sample_actions.\"\"\"

    def __init__(self, state_dim: int, action_dim: int, max_action: float):
        super().__init__()
        self.action_dim = action_dim
        self.max_action = max_action
        self.field = ActorVectorField(state_dim + action_dim, action_dim)

    def forward(self, state: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self.field(state, noise)

    @torch.no_grad()
    def eval_action(self, state: torch.Tensor) -> torch.Tensor:
        noise = torch.randn(state.shape[0], self.action_dim, dtype=state.dtype,
                            device=state.device)
        return self.max_action * torch.clamp(self.field(state, noise), -1.0, 1.0)


class OfflineAlgorithm:
    \"\"\"FAC: flow behaviour proxy (pre-trained) -> density-weighted critic penalty +
    one-step flow actor distilled from the proxy and trained on the normalised Q.\"\"\"

    # (fac_alpha, fac_lambda) per dataset: paper Tab. 8(d) / README "FAC on D4RL".
    # pen-expert-v1 is not in the paper: pen-cloned's values (see the edit docstring).
    _HP = {
        "pen-human-v1": (10.0, 0.3), "pen-cloned-v1": (1.0, 0.1),
        "door-human-v1": (1.0, 3.0), "door-cloned-v1": (5.0, 10.0),
        "hammer-human-v1": (0.5, 0.03), "hammer-cloned-v1": (0.5, 1.0),
        "relocate-human-v1": (5.0, 10.0), "relocate-cloned-v1": (5.0, 10.0),
        "pen-expert-v1": (1.0, 0.1),
        # OGBench single-task defaults: paper Tab. 8 (main.tex l.1375 / l.1378), README
        "cube-double-play-singletask-task2-v0": (1.0, 1.0),
        "puzzle-4x4-play-singletask-task4-v0": (5.0, 0.3),
    }

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        replay_buffer=None,
        discount: float = 0.99,
        tau: float = 5e-3,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        orthogonal_init: bool = True,
        device: str = "cuda",
    ):
        self.device = device
        self.max_action = max_action
        self.action_dim = action_dim
        self.replay_buffer = replay_buffer
        self.total_it = 0
        self.discount = 0.995
        self.tau = 0.005
        self.batch_size = 256
        self.flow_steps = 10
        self.hutch_probes = 8
        self.epoch_flow_proxy = 250
        self.num_updates = 1_000_000      # offline_steps
        self.action_clip_eps = 1e-5
        self.fac_alpha, self.fac_lambda = self._HP.get(os.environ.get("ENV", ""), (1.0, 0.1))
        # OGBench: q_agg mean on the default tasks (main.tex l.1340-1341; README l.107 / l.127)
        # and the exact log-density (logp_method 'exact', get_config default; Hutchinson is the
        # Adroit / humanoidmaze choice, main.tex l.1342-1344)
        self.og = "singletask" in os.environ.get("ENV", "").split("-")
        self.q_agg_mean = self.og
        self.logp_exact = self.og
        self._pretrained = False

        self.critic = FlowValue(state_dim + action_dim).to(device)
        self.target_critic = deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
        self.actor = OneStepFlowActor(state_dim, action_dim, max_action).to(device)
        self.bc_flow = ActorVectorField(state_dim + action_dim + 1, action_dim).to(device)
        self.ac_optimizer = torch.optim.Adam(
            list(self.critic.parameters()) + list(self.actor.parameters()), lr=3e-4)
        self.bc_optimizer = torch.optim.Adam(self.bc_flow.parameters(), lr=3e-4)

    # -- random draws (in one place so the module check can replay reference draws)
    def _randn(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, device=self.device)

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, device=self.device)

    def _rademacher(self, *shape) -> torch.Tensor:
        return torch.randint(0, 2, shape, device=self.device).float() * 2.0 - 1.0

    def _indices(self, n: int, size: int) -> torch.Tensor:
        return torch.randint(0, n, (size,), device=self.device)

    # -- dataset (d4rl.qlearning_dataset transitions, actions clipped)
    def _dataset(self):
        rb = self.replay_buffer
        n = rb._size
        self._n = n
        self._obs = rb._states[:n].to(self.device)
        self._act = rb._actions[:n].to(self.device).clamp(
            -1.0 + self.action_clip_eps, 1.0 - self.action_clip_eps)
        self._rew = rb._rewards[:n, 0].to(self.device)
        self._next_obs = rb._next_states[:n].to(self.device)
        self._mask = 1.0 - rb._dones[:n, 0].to(self.device)

    @torch.no_grad()
    def compute_flow_actions(self, states: torch.Tensor, noises: torch.Tensor) -> torch.Tensor:
        actions = noises
        for i in range(self.flow_steps):
            t = torch.full((states.shape[0], 1), i / self.flow_steps, device=states.device)
            actions = actions + self.bc_flow(states, actions, t) / self.flow_steps
        return actions.clamp(-1.0, 1.0)

    def logprob(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        \"\"\"FACAgent.logprob_given_actions, mode 'hutch-rade' (stop-gradient).

        Reverse Euler from t=1 to 0; divergence by Hutchinson with Rademacher probes.\"\"\"
        n_steps = self.flow_steps
        dt = 1.0 / n_steps
        b, a_dim = actions.shape
        p = a_dim if self.logp_exact else self.hutch_probes
        obs_rep = obs.detach().repeat(p, 1)
        a_cur = actions.detach()
        logp_div = torch.zeros(b, device=actions.device, dtype=actions.dtype)
        for k in range(n_steps):
            t_k = (n_steps - k) / n_steps
            if self.logp_exact:
                # make_divergence_exact: trace of the (A, A) Jacobian = sum_i e_i^T J e_i
                eye = torch.eye(a_dim, device=actions.device, dtype=actions.dtype)
                eps = eye.unsqueeze(1).expand(a_dim, b, a_dim).reshape(p * b, a_dim)
            else:
                eps = self._rademacher(b, p, a_dim).transpose(0, 1).reshape(p * b, a_dim)
            a_req = a_cur.repeat(p, 1).requires_grad_(True)
            t_col = torch.full((p * b, 1), t_k, device=actions.device, dtype=actions.dtype)
            with torch.enable_grad():
                v = self.bc_flow(obs_rep, a_req, t_col)
                (vjp,) = torch.autograd.grad(v, a_req, grad_outputs=eps)
            divs = (vjp * eps).sum(-1).reshape(p, b)
            divs = divs.sum(0) if self.logp_exact else divs.mean(0)
            vels = v.detach()[:b]
            logp_div = logp_div + divs * dt
            a_cur = a_cur - vels * dt
        base_logp = -0.5 * (a_cur ** 2).sum(-1) - 0.5 * a_dim * float(np.log(2.0 * np.pi))
        return base_logp - logp_div

    def bc_update(self, idx: torch.Tensor) -> float:
        \"\"\"FACAgent.bc_loss + update(mode='train_bc').\"\"\"
        obs, x_1 = self._obs[idx], self._act[idx]
        x_0 = self._randn(*x_1.shape)
        t = self._rand(x_1.shape[0], 1)
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0
        pred = self.bc_flow(obs, x_t, t)
        bc_flow_loss = (pred - vel).pow(2).mean()
        self.bc_optimizer.zero_grad(set_to_none=True)
        bc_flow_loss.backward()
        self.bc_optimizer.step()
        return float(bc_flow_loss.detach())

    def pretrain(self) -> None:
        \"\"\"main.py: train the flow proxy, then attach log beta(a|s) to every transition.\"\"\"
        self._dataset()
        n = self._n
        bc_batch = self.batch_size * (1 if n < 100000 else 4 if n < 500000 else 16)
        iters = self.epoch_flow_proxy * ((n + bc_batch - 1) // bc_batch)
        loss = 0.0
        for _ in range(iters):
            loss = self.bc_update(self._indices(n, bc_batch))
        for p in self.bc_flow.parameters():
            p.requires_grad_(False)
        logp = torch.empty(n, device=self.device)
        for start in range(0, n, bc_batch):
            end = min(start + bc_batch, n)
            logp[start:end] = self.logprob(self._obs[start:end], self._act[start:end])
        self._logp = logp
        self._pretrained = True
        print(f"FAC flow proxy: {iters} steps at batch {bc_batch}, final loss {loss:.4f}; "
              f"dataset logp mean {logp.mean().item():.2f} min {logp.min().item():.2f}",
              flush=True)

    def ac_update(self, idx: torch.Tensor) -> Dict[str, float]:
        \"\"\"FACAgent.total_loss(mode='train_ac', use_cp=True) + update + target_update.\"\"\"
        obs, actions = self._obs[idx], self._act[idx]
        rewards, masks, next_obs = self._rew[idx], self._mask[idx], self._next_obs[idx]
        logp_beta = self._logp[idx]
        b, a_dim = actions.shape

        # ---- critic loss: Bellman backup
        with torch.no_grad():
            next_actions = self.actor(next_obs, self._randn(b, a_dim)).clamp(-1.0, 1.0)
            next_qs = self.target_critic(next_obs, next_actions)
            next_q = next_qs.mean(0) if self.q_agg_mean else next_qs.min(0)[0]
            target_q = rewards + self.discount * masks * next_q
        q_pred = self.critic(obs, actions)
        td_loss = (q_pred - target_q).pow(2).mean()
        # ---- flow-based conservative penalty (batch-adaptive threshold)
        with torch.no_grad():
            penalty_actions = self.actor(obs, self._randn(b, a_dim)).clamp(-1.0, 1.0)
        qs_penalty = self.critic(obs, penalty_actions)
        logp_pi = self.logprob(obs, penalty_actions)
        diff_logp = logp_pi - logp_beta
        weight = (1.0 - torch.exp(diff_logp)).clamp(0.0, 1.0)
        critic_penalty = (self.fac_alpha * (weight * qs_penalty)).mean()
        critic_loss = td_loss + critic_penalty

        # ---- actor loss
        noises = self._randn(b, a_dim)
        target_flow_actions = self.compute_flow_actions(obs, noises)
        actor_actions = self.actor(obs, noises)
        distill_loss = (actor_actions - target_flow_actions).pow(2).mean()
        actor_actions = actor_actions.clamp(-1.0, 1.0)
        for p in self.critic.parameters():
            p.requires_grad_(False)
        qs = self.critic(obs, actor_actions)
        for p in self.critic.parameters():
            p.requires_grad_(True)
        q = qs.mean(0)
        q_loss = -q.mean()
        lam = (1.0 / q.abs().mean()).detach()
        q_loss = lam * q_loss
        actor_loss = self.fac_lambda * distill_loss + q_loss

        self.ac_optimizer.zero_grad(set_to_none=True)
        (critic_loss + actor_loss).backward()
        self.ac_optimizer.step()
        # FACAgent.target_update on the updated network: target <- tau * new + (1 - tau) * target
        soft_update(self.target_critic, self.critic, self.tau)
        return {
            "critic_loss": critic_loss, "td_loss": td_loss, "penalty": critic_penalty,
            "diff_logp": diff_logp.mean(), "distill_loss": distill_loss, "q_loss": q_loss,
            "q": q_pred.mean(),
        }

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        self.total_it += 1
        if self.total_it > self.num_updates:
            return {}
        if not self._pretrained:
            self.pretrain()
        info = self.ac_update(self._indices(self._n, self.batch_size))
        if self.total_it % 1000 == 0:
            return {k: float(v.detach()) for k, v in info.items()}
        return {}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 319, "end_line": 416, "content": _FAC_ALGORITHM},
]
