"""FAN (Flow-Anchored Noise-conditioned Q-learning) baseline -- rigorous codebase edit ops.

Paper: Lee, Kim, Balachandar, Mustafaoglu, Pingali, "Towards Efficient and
Expressive Offline RL via Flow-Anchored Noise-conditioned Q-Learning", ICML 2026,
arXiv:2605.01663.
Official code: github.com/brianlsy98/FAN @ 0917d0d29a743b4865d073c1b5b28a5a85d4b343
(JAX/Flax). Port of agents/fan.py (FANAgent.critic_loss / actor_loss /
expectile_loss / update / sample_actions / create / get_config),
utils/networks.py (MLP, Value with the noise input, ActorVectorField) and
envs/env_utils.py + envs/d4rl_utils.py (dataset handling).

Hyperparameters (paper Tab. 3 "shared", Tab. 4 per task, App. C.2):
  lr 3e-4 (one Adam over all modules), batch 256, 4x512 MLPs, GELU (tanh
  approximation, flax default), critic LayerNorm, no actor LayerNorm,
  discount 0.99 (D4RL), tau 0.005, expectile 0.9, 2 Q (noise-conditioned)
  and 2 Z critics, target value aggregation min (D4RL), 500k gradient steps
  (D4RL), normalize_value_loss False, per-dataset (alpha1, alpha2):
  pen-human (1000, 1), pen-cloned (1000, 0), pen-expert (1000, 0).
  OGBench single-task (appendix l.974-987, l.1039-1041): discount 0.995, aggregation mean,
  1M gradient steps, (alpha1, alpha2) = (100, 0) cube-double / (100, 3) puzzle-4x4.
Data: dataset actions clipped to [-1+1e-5, 1-1e-5], mask = 1 - terminal, raw
rewards, no state normalisation. Evaluation: the one-step policy with a fresh
N(0, I) noise per action, clipped to [-1, 1] (FANAgent.sample_actions via
utils/evaluation.py evaluate()).

Provenance: faithful, no deviations. Mechanics of the port:
  * D4RL Adroit datasets are the v1 ones named in the paper (App. C.1, Tab. 4/7);
    the repo's bash_scripts/d4rl-adroit/fan.sh loops over "-v0" names, the paper
    reports v1, and this task's data are v1.
  * The fixed loop calls train() 1M times; FAN trains 500k gradient steps on
    D4RL, so train() stops updating after 500k calls.
  * Gradient routing equals jax.grad of critic_loss + actor_loss w.r.t. the
    online params: in the actor loss the Q / Z critics and the BC flow inside the
    flow-anchoring target carry no gradient to their own params (only to the
    one-step actor through their inputs); in the critic loss next-state terms use
    the current params without gradient and the Z target the target Q critic.
  * The target Q critic is soft-updated from the PRE-update critic params, as in
    FANAgent.update.
  * Module check: same weights + same input -> same output as the official
    Flax modules, and the gradients of one full update (official RNG draws
    injected) match to ~1e-6 relative.
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_FAN_ALGORITHM = """\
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
    \"\"\"One-step flow policy mu(s, z), z ~ N(0, I); eval_action = FANAgent.sample_actions.\"\"\"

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
    \"\"\"FAN: flow-anchored one-step flow policy + noise-conditioned Q and expectile Z critics.\"\"\"

    # (alpha1, alpha2) per dataset, paper Tab. 4.
    _ALPHAS = {
        "pen-human-v1": (1000.0, 1.0), "pen-cloned-v1": (1000.0, 0.0),
        "pen-expert-v1": (1000.0, 0.0),
        "door-human-v1": (10000.0, 10.0), "door-cloned-v1": (3000.0, 10.0),
        "door-expert-v1": (3000.0, 10.0),
        "hammer-human-v1": (10000.0, 1.0), "hammer-cloned-v1": (10000.0, 0.3),
        "hammer-expert-v1": (10000.0, 1.0),
        "relocate-human-v1": (10000.0, 10.0), "relocate-cloned-v1": (10000.0, 10.0),
        "relocate-expert-v1": (30000.0, 10.0),
        # OGBench single-task defaults (appendix Tab. per task l.1039 / l.1041;
        # bash_scripts/{cube-double,puzzle4x4}/fan.sh)
        "cube-double-play-singletask-task2-v0": (100.0, 0.0),
        "puzzle-4x4-play-singletask-task4-v0": (100.0, 3.0),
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
        self.expectile = 0.9
        self.z_agg = "min"
        self.num_updates = 500_000
        self.action_clip_eps = 1e-5
        self.alpha1, self.alpha2 = self._ALPHAS.get(os.environ.get("ENV", ""), (1000.0, 0.0))
        if "singletask" in os.environ.get("ENV", "").split("-"):
            # OGBench: discount 0.995 and target aggregation mean are the defaults (0.99 / min
            # are the D4RL settings, appendix l.982 / l.987), 1M gradient steps (l.974)
            self.discount = 0.995
            self.z_agg = "mean"
            self.num_updates = 1_000_000

        self.critic_z = FlowValue(state_dim + action_dim).to(device)
        self.critic = FlowValue(state_dim + 2 * action_dim).to(device)   # Q(s, a, noise)
        self.target_critic = deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
        self.actor_bc_flow = ActorVectorField(state_dim + action_dim + 1, action_dim).to(device)
        self.actor = OneStepFlowActor(state_dim, action_dim, max_action).to(device)
        self.optimizer = torch.optim.Adam(
            list(self.critic_z.parameters()) + list(self.critic.parameters())
            + list(self.actor_bc_flow.parameters()) + list(self.actor.parameters()), lr=3e-4)

    @staticmethod
    def _set_grad(module: nn.Module, flag: bool):
        for p in module.parameters():
            p.requires_grad_(flag)

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        self.total_it += 1
        if self.total_it > self.num_updates:
            return {}
        states, actions, rewards, next_states, dones, _ = batch
        actions = actions.clamp(-1.0 + self.action_clip_eps, 1.0 - self.action_clip_eps)
        rewards = rewards.squeeze(-1)
        masks = 1.0 - dones.squeeze(-1)
        B, A = actions.shape
        dev = states.device

        # ---- critic loss (Q: noise-conditioned TD with flow anchoring; Z: expectile)
        noises = torch.randn(B, A, device=dev)
        with torch.no_grad():
            actor_next_actions = self.actor(next_states, noises).clamp(-1.0, 1.0)
            times = torch.rand(B, 1, device=dev)
            anat = (1 - times) * noises + times * actor_next_actions
            target_flow = self.actor_bc_flow(next_states, anat, times)
            br_mse = (actor_next_actions - noises - target_flow).pow(2).sum(-1)
            next_zs = self.critic_z(next_states, actor_next_actions)
            next_z = next_zs.min(0)[0] if self.z_agg == "min" else next_zs.mean(0)
            target_q = rewards + self.discount * masks * (next_z - self.alpha2 * br_mse)
        q = self.critic(states, actions, noises)
        q_loss = (q - target_q).pow(2).mean()
        z = self.critic_z(states, actions)
        n = torch.randn(B, A, device=dev)
        with torch.no_grad():
            target_z = self.target_critic(states, actions, n).mean(0)
        diff = target_z - z
        weight = torch.where(diff >= 0, self.expectile, 1.0 - self.expectile)
        z_loss = (weight * diff.pow(2)).mean()
        critic_loss = q_loss + z_loss

        # ---- actor loss
        x_0 = torch.randn(B, A, device=dev)
        t = torch.rand(B, 1, device=dev)
        x_t = (1 - t) * x_0 + t * actions
        pred = self.actor_bc_flow(states, x_t, t)
        bc_flow_loss = (pred - (actions - x_0)).pow(2).mean()

        a_noises = torch.randn(B, A, device=dev)
        a_times = torch.rand(B, 1, device=dev)
        actor_actions = self.actor(states, a_noises)
        aat = (1 - a_times) * a_noises + a_times * actor_actions
        self._set_grad(self.actor_bc_flow, False)
        target_flow_actions = self.actor_bc_flow(states, aat, a_times)
        self._set_grad(self.actor_bc_flow, True)
        br_loss = (actor_actions - a_noises - target_flow_actions).pow(2).mean()

        actor_actions = actor_actions.clamp(-1.0, 1.0)
        a_n = torch.randn(B, A, device=dev)
        self._set_grad(self.critic, False)
        self._set_grad(self.critic_z, False)
        q_pi = self.critic(states, actor_actions, a_n).mean(0)
        z_pi = self.critic_z(states, actor_actions).mean(0)
        self._set_grad(self.critic, True)
        self._set_grad(self.critic_z, True)
        actor_loss = bc_flow_loss + self.alpha1 * br_loss - q_pi.mean() - z_pi.mean()

        self.optimizer.zero_grad(set_to_none=True)
        (critic_loss + actor_loss).backward()
        soft_update(self.target_critic, self.critic, self.tau)   # pre-update params
        self.optimizer.step()

        if self.total_it % 1000 == 0:
            return {
                "q_loss": q_loss.item(), "z_loss": z_loss.item(),
                "bc_flow_loss": bc_flow_loss.item(), "br_loss": br_loss.item(),
                "q": q_pi.mean().item(), "z": z_pi.mean().item(),
            }
        return {}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 319, "end_line": 416, "content": _FAN_ALGORITHM},
]
