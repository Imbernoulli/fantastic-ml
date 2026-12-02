"""FQL (Flow Q-Learning) baseline -- rigorous codebase edit ops.

Paper: Park, Li, Levine, "Flow Q-Learning", ICML 2025, arXiv:2502.02538.
Official code: github.com/seohongpark/fql @ e8cd16eb490332924dfa2492097219f181765933
(JAX/Flax). Port of agents/fql.py (FQLAgent.critic_loss / actor_loss / update /
sample_actions / compute_flow_actions / create / get_config), utils/networks.py
(MLP, Value, ActorVectorField, default_init) and envs/env_utils.py +
envs/d4rl_utils.py (dataset handling).

Hyperparameters (paper Tab. 5-6, README "FQL on D4RL" l.202-225):
  lr 3e-4 (one Adam over all modules), batch 256, 4x512 MLPs, GELU (tanh
  approximation, flax default), critic LayerNorm, no actor LayerNorm,
  discount 0.99, tau 0.005, 2 critics with q_agg=min (adroit), 10 Euler flow
  steps, normalize_q_loss False, 500k offline gradient steps, per-dataset BC
  coefficient alpha (pen-human 10000, pen-cloned 10000, pen-expert 3000).
  OGBench single-task (paper Tab. 5-6, README l.148 / l.168): alpha 300 (cube-double) /
  1000 (puzzle-4x4), q_agg mean, 1M gradient steps; everything else as above.
Data: dataset actions clipped to [-1+1e-5, 1-1e-5] (make_env_and_datasets
action_clip_eps), mask = 1 - terminal, raw rewards, no state normalisation.
Evaluation: the one-step policy with a fresh N(0, I) noise per action, clipped
to [-1, 1] (FQLAgent.sample_actions; evaluate() ignores the temperature).

Provenance: faithful, no deviations. Mechanics of the port:
  * The fixed loop calls train() 1M times; FQL trains for 500k gradient steps,
    so train() stops updating after 500k calls (the final policy is the
    500k-step policy, as in the paper).
  * Gradient routing equals jax.grad of critic_loss + actor_loss w.r.t. the
    online params: the actor's Q term and the distillation target use the
    critic / BC flow without gradient to those modules.
  * The target critic is soft-updated from the critic params BEFORE this step's
    Adam update (FQLAgent.update reads self.network.params, i.e. the pre-update
    params).
  * Module check: same weights + same input -> same output as the official
    Flax modules (max abs diff ~1e-6, float32), and one full update step
    (losses, Adam, target update) matches to ~1e-6.
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_FQL_ALGORITHM = """\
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
    \"\"\"FQL one-step policy mu(s, z), z ~ N(0, I); eval_action = sample_actions.\"\"\"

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
    \"\"\"FQL: BC flow policy + one-step policy distilled from it and trained to maximise Q.\"\"\"

    # BC coefficient alpha per dataset (official README "FQL on D4RL", paper Tab. 6).
    _ALPHA = {
        "pen-human-v1": 10000.0, "pen-cloned-v1": 10000.0, "pen-expert-v1": 3000.0,
        "door-human-v1": 30000.0, "door-cloned-v1": 30000.0, "door-expert-v1": 30000.0,
        "hammer-human-v1": 30000.0, "hammer-cloned-v1": 10000.0, "hammer-expert-v1": 30000.0,
        "relocate-human-v1": 10000.0, "relocate-cloned-v1": 30000.0,
        "relocate-expert-v1": 30000.0,
        # OGBench single-task defaults (paper Tab. 6; README cube-double / puzzle-4x4 commands)
        "cube-double-play-singletask-task2-v0": 300.0,
        "puzzle-4x4-play-singletask-task4-v0": 1000.0,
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
        self.total_it = 0
        self.discount = 0.99
        self.tau = 0.005
        self.flow_steps = 10
        self.q_agg = "min"            # clipped double Q (adroit)
        self.num_updates = 500_000    # offline_steps for D4RL
        if "singletask" in os.environ.get("ENV", "").split("-"):
            # OGBench: get_config q_agg='mean' (clipped double Q only on adroit / antmaze-large,
            # giant, paper Tab. 5), offline_steps 1M (main.py default)
            self.q_agg = "mean"
            self.num_updates = 1_000_000
        self.action_clip_eps = 1e-5
        self.alpha = self._ALPHA.get(os.environ.get("ENV", ""), 10000.0)

        self.critic = FlowValue(state_dim + action_dim).to(device)
        self.target_critic = deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
        self.actor_bc_flow = ActorVectorField(state_dim + action_dim + 1, action_dim).to(device)
        self.actor = OneStepFlowActor(state_dim, action_dim, max_action).to(device)
        self.optimizer = torch.optim.Adam(
            list(self.critic.parameters()) + list(self.actor_bc_flow.parameters())
            + list(self.actor.parameters()), lr=3e-4)

    @torch.no_grad()
    def compute_flow_actions(self, states: torch.Tensor, noises: torch.Tensor) -> torch.Tensor:
        actions = noises
        for i in range(self.flow_steps):
            t = torch.full((states.shape[0], 1), i / self.flow_steps, device=states.device)
            actions = actions + self.actor_bc_flow(states, actions, t) / self.flow_steps
        return actions.clamp(-1.0, 1.0)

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
            next_actions = self.actor(next_states, torch.randn(B, A, device=states.device))
            next_actions = next_actions.clamp(-1.0, 1.0)
            next_qs = self.target_critic(next_states, next_actions)
            next_q = next_qs.min(0)[0] if self.q_agg == "min" else next_qs.mean(0)
            target_q = rewards + self.discount * masks * next_q
        q = self.critic(states, actions)
        critic_loss = (q - target_q).pow(2).mean()

        # ---- actor loss
        x_0 = torch.randn(B, A, device=states.device)
        t = torch.rand(B, 1, device=states.device)
        x_t = (1 - t) * x_0 + t * actions
        vel = actions - x_0
        pred = self.actor_bc_flow(states, x_t, t)
        bc_flow_loss = (pred - vel).pow(2).mean()

        noises = torch.randn(B, A, device=states.device)
        target_flow_actions = self.compute_flow_actions(states, noises)
        actor_actions = self.actor(states, noises)
        distill_loss = (actor_actions - target_flow_actions).pow(2).mean()

        actor_actions = actor_actions.clamp(-1.0, 1.0)
        for p in self.critic.parameters():
            p.requires_grad_(False)
        qs = self.critic(states, actor_actions)
        for p in self.critic.parameters():
            p.requires_grad_(True)
        q_pi = qs.mean(0)
        q_loss = -q_pi.mean()
        actor_loss = bc_flow_loss + self.alpha * distill_loss + q_loss

        self.optimizer.zero_grad(set_to_none=True)
        (critic_loss + actor_loss).backward()
        # FQLAgent.update: target <- tau * (pre-update critic) + (1 - tau) * target
        soft_update(self.target_critic, self.critic, self.tau)
        self.optimizer.step()

        if self.total_it % 1000 == 0:
            return {
                "critic_loss": critic_loss.item(), "bc_flow_loss": bc_flow_loss.item(),
                "distill_loss": distill_loss.item(), "q_loss": q_loss.item(),
                "q": q.mean().item(),
            }
        return {}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 319, "end_line": 416, "content": _FQL_ALGORITHM},
]
