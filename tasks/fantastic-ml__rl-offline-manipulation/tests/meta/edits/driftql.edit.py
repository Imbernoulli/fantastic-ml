"""DriftQL (Drift Q-Learning) baseline -- rigorous codebase edit ops.

Paper: Houssaini, Danesh, Abyaneh, Fujimoto, Lin, Meger, "Drift Q-Learning", arXiv:2606.00350.
Official code: github.com/anashoussaini/driftql @ 1bd5b8169715e840e99bd671aa90da40e6cdfca0
(JAX/Flax, built on the FQL code base). Port of agents/driftql.py (_pairwise_l2,
_compute_drift, _compute_drift_batched, DriftQLAgent.critic_loss / drifting_bc_loss /
actor_loss / total_loss / target_update / update / sample_actions / create, get_config),
utils/networks.py (MLP, Value, ActorVectorField, default_init) and envs/env_utils.py +
envs/d4rl_utils.py (data).

Hyperparameters (README "D4RL - Adroit" commands; any flag not shown keeps get_config()):
  pen-human-v1   drift_temp 0.05, alpha 2000, discount 0.995, q_agg mean, kernel laplace
  pen-cloned-v1  drift_temp 0.05, alpha 1500, discount 0.995, q_agg min,  kernel gaussian
  pen-expert-v1  drift_temp 0.9,  alpha 2000, discount 0.99,  q_agg min,  kernel laplace
  door-cloned-v1 drift_temp 0.2,  alpha 4500, discount 0.995, q_agg min,  kernel laplace
  get_config(): lr 3e-4 (one Adam over all modules), batch 256, 4x512 MLPs, GELU (tanh
  approximation, flax default), critic LayerNorm, no actor LayerNorm, tau 0.005, 2 critics,
  q_agg_actor mean, normalize_q_loss False, noise_dim = action_dim, dim_scale True,
  drift_ngen 32, drift_eta 1.0, drift_normalize False, drift_batch_size 256 (= the batch, so
  no subsampling), drift_eps 1e-12.
  Training length: 500k gradient steps on D4RL (paper Sec. 5.1, "500K steps on D4RL tasks";
  the README commands leave --offline_steps at main.py's default, the paper states 500K and
  reports the last iterate).
Data: dataset actions clipped to [-1+1e-5, 1-1e-5] (make_env_and_datasets action_clip_eps),
mask = 1 - terminal, raw rewards, no state normalisation (= the FQL data path).
Evaluation: the one-step generator with a fresh N(0, I) noise per action, clipped to [-1, 1],
NaN -> 0 (DriftQLAgent.sample_actions).

Provenance: faithful, no deviations. Mechanics of the port:
  * The fixed loop calls train() 1M times; train() stops updating after 500k calls (the final
    policy is the 500k-step policy).
  * Gradient routing equals jax.grad of critic_loss + actor_loss w.r.t. the online params: the
    Bellman target uses the target critic and the current generator without gradient; the
    drift target clip(gen + eta * V) is stop-gradient, so the drift loss reaches the generator
    only through gen (and is zero where gen is clipped); the actor's Q term uses the online
    critic without gradient to it.
  * Drift field per state: one positive (the dataset action, so its softmax weight is 1),
    Ngen = 32 negatives (the other generated samples; the self term is masked with distance
    1e6), separate softmax normalisation of the attraction and repulsion weights, distances
    sqrt(max(|a|^2 + |b|^2 - 2 a.b, 0) + eps) divided by sqrt(action_dim).
  * The target critic is soft-updated from the critic params BEFORE this step's Adam update
    (DriftQLAgent.update / target_update read self.network.params, as FQL).
  * Module check vs the official Flax code (same weights, injected random draws, float32):
    critic, generator, the drift field for both kernels at the four temperatures, every loss
    term, the gradients of every module (<= 1e-6 relative), the first Adam step, the target
    update, five chained updates and the evaluation action: 20/20 on each of the four settings.
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_DRIFTQL_ALGORITHM = """\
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


class DriftGenerator(nn.Module):
    \"\"\"actor_bc_drift = networks.ActorVectorField(s, z) -> action; eval = sample_actions.\"\"\"

    def __init__(self, state_dim: int, action_dim: int, max_action: float,
                 hidden_dims=(512, 512, 512, 512), noise_dim: int = 0):
        super().__init__()
        self.action_dim = action_dim
        self.noise_dim = noise_dim if noise_dim > 0 else action_dim   # _resolve_noise_dim
        self.max_action = max_action
        self.net = _FlaxMLP(1, state_dim + self.noise_dim, hidden_dims, action_dim, False)

    def forward(self, state: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, noise], dim=-1))[0]

    @torch.no_grad()
    def eval_action(self, state: torch.Tensor) -> torch.Tensor:
        noise = torch.randn(state.shape[0], self.noise_dim, dtype=state.dtype,
                            device=state.device)
        a = torch.clamp(self(state, noise), -1.0, 1.0)
        a = torch.where(torch.isnan(a), torch.zeros_like(a), a)
        return self.max_action * a


def _drift_pairwise_l2(a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    \"\"\"_pairwise_l2, batched: a [B, N, F], b [B, M, F] -> [B, N, M].\"\"\"
    a2 = (a * a).sum(-1, keepdim=True)
    b2 = (b * b).sum(-1, keepdim=True)
    dist2 = a2 + b2.transpose(1, 2) - 2.0 * torch.bmm(a, b.transpose(1, 2))
    return torch.sqrt(torch.clamp(dist2, min=0.0) + eps)


def _drift_field(gen_a: torch.Tensor, pos_a: torch.Tensor, temp: float, kernel: str,
                 eps: float) -> torch.Tensor:
    \"\"\"_compute_drift_batched (dim_scale True, drift_normalize False): V = V_attract - V_repel.\"\"\"
    B, n_gen, A = gen_a.shape
    dist_pos = _drift_pairwise_l2(gen_a, pos_a, eps)            # [B, Ngen, Npos]
    dist_neg = _drift_pairwise_l2(gen_a, gen_a, eps)            # [B, Ngen, Ngen]
    eye = torch.eye(n_gen, dtype=torch.bool, device=gen_a.device).unsqueeze(0)
    dist_neg = dist_neg.masked_fill(eye, 1e6)
    dim_factor = float(np.sqrt(A))
    if kernel == "gaussian":
        logit_pos = -((dist_pos / dim_factor) ** 2) / (2.0 * temp * temp)
        logit_neg = -((dist_neg / dim_factor) ** 2) / (2.0 * temp * temp)
    else:
        logit_pos = -(dist_pos / dim_factor) / temp
        logit_neg = -(dist_neg / dim_factor) / temp
    w_pos = torch.softmax(logit_pos, dim=-1)
    w_neg = torch.softmax(logit_neg, dim=-1)
    v_attract = (w_pos.unsqueeze(-1) * (pos_a.unsqueeze(1) - gen_a.unsqueeze(2))).sum(2)
    v_repel = (w_neg.unsqueeze(-1) * (gen_a.unsqueeze(1) - gen_a.unsqueeze(2))).sum(2)
    return v_attract - v_repel


class OfflineAlgorithm:
    \"\"\"DriftQL: one-step generator trained by a drifting BC objective + Q maximisation.\"\"\"

    # (drift_temp, alpha, discount, q_agg, kernel) per dataset: README "D4RL - Adroit".
    _HP = {
        "pen-human-v1": (0.05, 2000.0, 0.995, "mean", "laplace"),
        "pen-cloned-v1": (0.05, 1500.0, 0.995, "min", "gaussian"),
        "pen-expert-v1": (0.9, 2000.0, 0.99, "min", "laplace"),
        "door-human-v1": (0.2, 4500.0, 0.995, "mean", "laplace"),
        "door-cloned-v1": (0.2, 4500.0, 0.995, "min", "laplace"),
        "door-expert-v1": (0.2, 4500.0, 0.995, "mean", "laplace"),
        "hammer-human-v1": (0.05, 2500.0, 0.995, "mean", "laplace"),
        "hammer-cloned-v1": (0.05, 2500.0, 0.99, "mean", "laplace"),
        "hammer-expert-v1": (0.05, 2500.0, 0.995, "min", "laplace"),
        "relocate-human-v1": (0.2, 5000.0, 0.995, "min", "laplace"),
        "relocate-cloned-v1": (0.2, 5000.0, 0.995, "min", "laplace"),
        "relocate-expert-v1": (0.2, 5000.0, 0.995, "min", "laplace"),
        # OGBench single-task (README cube-double / puzzle-4x4 commands; appendix l.387 / l.390)
        "cube-double-play-singletask-task2-v0": (0.2, 100.0, 0.99, "mean", "gaussian"),
        "puzzle-4x4-play-singletask-task4-v0": (0.8, 300.0, 0.99, "mean", "gaussian"),
    }
    # README cube-double command: --agent.drift_ngen=4 --agent.noise_dim=8 (defaults elsewhere:
    # drift_ngen 32, noise_dim 0 = action_dim)
    _GEN = {"cube-double-play-singletask-task4-v0": (4, 8), "cube-double-play-singletask-task2-v0": (4, 8)}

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
        self.total_it = 0
        self.tau = 0.005
        self.num_updates = 500_000    # paper Sec. 5.1: 500K steps on D4RL
        self.action_clip_eps = 1e-5
        self.n_gen, noise_dim = self._GEN.get(os.environ.get("ENV", ""), (32, 0))
        if "singletask" in os.environ.get("ENV", "").split("-"):
            self.num_updates = 1_000_000   # OGBench: 1M offline steps (main.py default)
        self.drift_eta = 1.0
        self.drift_eps = 1e-12
        (self.drift_temp, self.alpha, self.discount, self.q_agg,
         self.kernel) = self._HP.get(os.environ.get("ENV", ""), self._HP["pen-human-v1"])

        self.critic = FlowValue(state_dim + action_dim).to(device)
        self.target_critic = deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
        self.actor = DriftGenerator(state_dim, action_dim, max_action, noise_dim=noise_dim).to(device)
        self.noise_dim = self.actor.noise_dim
        self.optimizer = torch.optim.Adam(
            list(self.critic.parameters()) + list(self.actor.parameters()), lr=3e-4)

    @torch.no_grad()
    def _sample_actions(self, states: torch.Tensor) -> torch.Tensor:
        noise = torch.randn(states.shape[0], self.noise_dim, device=states.device)
        a = torch.clamp(self.actor(states, noise), -1.0, 1.0)
        return torch.where(torch.isnan(a), torch.zeros_like(a), a)

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        self.total_it += 1
        if self.total_it > self.num_updates:
            return {}
        states, actions, rewards, next_states, dones, _ = batch
        actions = actions.clamp(-1.0 + self.action_clip_eps, 1.0 - self.action_clip_eps)
        rewards = rewards.squeeze(-1)
        masks = 1.0 - dones.squeeze(-1)
        B, A = actions.shape

        # ---- critic loss
        with torch.no_grad():
            next_actions = self._sample_actions(next_states)
            next_qs = self.target_critic(next_states, next_actions)
            next_q = next_qs.min(0)[0] if self.q_agg == "min" else next_qs.mean(0)
            target_q = rewards + self.discount * masks * next_q
        q = self.critic(states, actions)
        critic_loss = (q - target_q).pow(2).mean()

        # ---- drifting BC loss
        pos_a = actions.unsqueeze(1).clamp(-1.0, 1.0)                       # [B, 1, A]
        noises = torch.randn(B * self.n_gen, self.noise_dim, device=states.device)
        obs_rep = states.repeat_interleave(self.n_gen, dim=0)
        gen_a = self.actor(obs_rep, noises).reshape(B, self.n_gen, A).clamp(-1.0, 1.0)
        with torch.no_grad():
            v = _drift_field(gen_a.detach(), pos_a, self.drift_temp, self.kernel, self.drift_eps)
            target = (gen_a.detach() + self.drift_eta * v).clamp(-1.0, 1.0)
        bc_drift_loss = (gen_a - target).pow(2).mean()

        # ---- Q loss (q_agg_actor = mean, not normalised)
        noises = torch.randn(B, self.noise_dim, device=states.device)
        actor_actions = self.actor(states, noises).clamp(-1.0, 1.0)
        for p in self.critic.parameters():
            p.requires_grad_(False)
        qs = self.critic(states, actor_actions)
        for p in self.critic.parameters():
            p.requires_grad_(True)
        q_loss = -qs.mean(0).mean()
        actor_loss = self.alpha * bc_drift_loss + q_loss

        self.optimizer.zero_grad(set_to_none=True)
        (critic_loss + actor_loss).backward()
        # DriftQLAgent.update: target <- tau * (pre-update critic) + (1 - tau) * target
        soft_update(self.target_critic, self.critic, self.tau)
        self.optimizer.step()

        if self.total_it % 1000 == 0:
            return {
                "critic_loss": critic_loss.item(), "bc_drift_loss": bc_drift_loss.item(),
                "q_loss": q_loss.item(), "q": q.mean().item(),
            }
        return {}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 319, "end_line": 416, "content": _DRIFTQL_ALGORITHM},
]
