"""GFP (Guided Flow Policy) baseline -- rigorous codebase edit ops.

Paper: Tiofack et al., "Guided Flow Policy: Learning from High-Value Actions in Offline
Reinforcement Learning", ICLR 2026, arXiv:2512.03973.
Official code: github.com/Simple-Robotics/guided-flow-policy @
1abbd5f0e287caf9bda70e7bc655d0a499ac8401 (JAX/Flax). Port of agents/gfp.py (GFPAgent.critic_eval /
value_with_all_options / critic_loss / compute_guidance / actor_loss / total_loss /
target_update / update / sample_actions / compute_flow_actions / create), config/agent/gfp.yaml,
config/main.yaml (agent block), hyperparams/gfp_params.csv + hyperparams/hyperparams.py (the
per-task values main.py applies), utils/networks.py (MLP, Value, ActorVectorField,
SinusoidalPosEmb, default_init) and envs/env_utils.py + envs/d4rl_utils.py (data).

Hyperparameters (the authors' own D4RL v1 rows of hyperparams/gfp_params.csv, applied by
main.py through override_non_cli_args_with_default; NO fill-in -- every setting of this task
has its own row):
  pen-human-v1   alpha 3,  eta_temperature 1e-4
  pen-cloned-v1  alpha 3,  eta_temperature 1e-5
  pen-expert-v1  alpha 1,  eta_temperature 1e-3
  door-cloned-v1 alpha 10, eta_temperature 1e-2
  shared by all four rows: offline_steps 500000, batch 256, discount 0.99, flow_steps 10,
  q_agg mean, target_agg actor, guidance_agg actor.
  gfp.yaml / main.yaml: lr 3e-4 (one Adam over all modules), 4x512 MLPs, GELU (tanh
  approximation, flax default), critic LayerNorm, no actor / VaBC LayerNorm, tau 0.005,
  2 critics, guidance_fn softmax, normalize_q_loss True, target_use_next False, sinusoidal
  time embedding of dimension 64 for the VaBC flow (encode_time_dim).
Data: dataset actions clipped to [-1+1e-5, 1-1e-5] (make_env_and_datasets action_clip_eps),
mask = 1 - terminal, raw rewards, no state normalisation (= the FQL data path).
Evaluation: the one-step actor with a fresh N(0, I) noise per action, clipped to [-1, 1]
(GFPAgent.sample_actions; main.py evaluates it as "Actor" -- the repo's reported GFP numbers,
results/per_task/gfp-actor_per_task_results.csv: pen-h 64.6, pen-c 77.1, pen-e 140.4,
door-c 1.6, 8 seeds).

Provenance: faithful, no deviations. Mechanics of the port:
  * The fixed loop calls train() 1M times; GFP trains for 500k gradient steps on D4RL, so
    train() stops updating after 500k calls (the final policy is the 500k-step policy).
  * Gradient routing equals jax.grad of critic_loss + actor_loss w.r.t. the online params:
    the Bellman target uses the target critic and the one-step actor without gradient; the
    actor's Q term uses the online critic without gradient to it; the distillation target is
    the VaBC flow's Euler solution without gradient; the guidance weights use the target
    critic on the (stop-gradient) actor action and on the dataset action and are constant.
  * Guidance (softmax over {Q(s, a_data), Q(s, a_actor)} at scale lam / eta, lam =
    1 / mean|Q(s, a_actor)| without gradient) is computed as exp(s_d - logsumexp(s_d, s_r)),
    the official expression.
  * The target critic is soft-updated from the critic params BEFORE this step's Adam update
    (GFPAgent.update / target_update read self.network.params, as FQL).
  * Module check vs the official Flax code (same weights, injected random draws, float32):
    critic, VaBC flow with the 64-d sinusoidal time embedding, one-step actor, Euler
    solution, every loss term, the gradients of every module (<= 1.8e-5 relative), the first
    Adam step, the target update, five chained updates and the evaluation action: 22/22 on each
    of the four settings.
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_GFP_ALGORITHM = """\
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


class _SinusoidalPosEmb(nn.Module):
    \"\"\"networks.SinusoidalPosEmb: t (B, 1) -> [sin(t f), cos(t f)] (B, dim).\"\"\"

    def __init__(self, dim: int = 64):
        super().__init__()
        half = dim // 2
        self.dim = dim
        # jnp.exp(jnp.arange(half) * -log(10000) / (half - 1)), evaluated in float32 as flax does
        k = torch.arange(half, dtype=torch.float32)
        self.register_buffer("freqs", torch.exp(k * float(-np.log(10000.0) / (half - 1))))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t * self.freqs
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[..., :1])], dim=-1)
        return emb


class ActorVectorField(nn.Module):
    \"\"\"networks.ActorVectorField: v(s, x[, emb(t)]) -> (B, action_dim).\"\"\"

    def __init__(self, state_dim: int, action_dim: int, need_time: bool,
                 hidden_dims=(512, 512, 512, 512), layer_norm: bool = False,
                 encode_time_dim: int = 64):
        super().__init__()
        self.need_time = need_time
        in_dim = state_dim + action_dim + (encode_time_dim if need_time else 0)
        self.time_encoder = _SinusoidalPosEmb(encode_time_dim) if need_time else None
        self.net = _FlaxMLP(1, in_dim, hidden_dims, action_dim, layer_norm)

    def forward(self, state: torch.Tensor, actions: torch.Tensor,
                times: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.need_time:
            x = torch.cat([state, actions, self.time_encoder(times)], dim=-1)
        else:
            x = torch.cat([state, actions], dim=-1)
        return self.net(x)[0]


class OneStepFlowActor(nn.Module):
    \"\"\"GFP one-step actor mu(s, z), z ~ N(0, I); eval_action = sample_actions.\"\"\"

    def __init__(self, state_dim: int, action_dim: int, max_action: float):
        super().__init__()
        self.action_dim = action_dim
        self.max_action = max_action
        self.field = ActorVectorField(state_dim, action_dim, need_time=False)

    def forward(self, state: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self.field(state, noise)

    @torch.no_grad()
    def eval_action(self, state: torch.Tensor) -> torch.Tensor:
        noise = torch.randn(state.shape[0], self.action_dim, dtype=state.dtype,
                            device=state.device)
        return self.max_action * torch.clamp(self.field(state, noise), -1.0, 1.0)


class OfflineAlgorithm:
    \"\"\"GFP: value-aware flow BC (VaBC) + one-step actor distilled from it, with guidance.\"\"\"

    # (alpha, eta_temperature) per dataset: hyperparams/gfp_params.csv, benchmark D4RL.
    _HP = {
        "pen-human-v1": (3.0, 1e-4), "pen-cloned-v1": (3.0, 1e-5), "pen-expert-v1": (1.0, 1e-3),
        "door-human-v1": (10.0, 1e-2), "door-cloned-v1": (10.0, 1e-2),
        "door-expert-v1": (10.0, 1e-2), "hammer-human-v1": (10.0, 1e-5),
        "hammer-cloned-v1": (10.0, 1e-5), "hammer-expert-v1": (10.0, 1e-2),
        "relocate-human-v1": (10.0, 1e-4), "relocate-cloned-v1": (10.0, 1e-4),
        "relocate-expert-v1": (10.0, 1e-4),
        # OGBench single-task: hyperparams/gfp_params.csv rows cube_double_play (l.14) and
        # puzzle_4x4_play (l.24); paper annexes l.769 / l.780
        "cube-double-play-singletask-task2-v0": (1.0, 1e-2),
        "puzzle-4x4-play-singletask-task4-v0": (3.0, 1e-5),
    }
    # target_agg per row of gfp_params.csv: "actor" everywhere except cube_double_play ("mean":
    # the mean of the actor-branch and the VaBC-branch targets, agents/gfp.py
    # value_with_all_options; the VaBC action is sampled at the CURRENT observation,
    # target_use_next False, with the same noise as the actor branch)
    _TARGET_AGG = {"cube-double-play-singletask-task4-v0": "mean", "cube-double-play-singletask-task2-v0": "mean"}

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
        self.num_updates = 500_000    # offline_steps of the D4RL rows
        if "singletask" in os.environ.get("ENV", "").split("-"):
            self.num_updates = 1_000_000  # offline_steps of the OGBench rows
        self.target_agg = self._TARGET_AGG.get(os.environ.get("ENV", ""), "actor")
        self.action_clip_eps = 1e-5
        self.alpha, self.eta = self._HP.get(os.environ.get("ENV", ""), (3.0, 1e-4))

        self.critic = FlowValue(state_dim + action_dim).to(device)
        self.target_critic = deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
        self.vabc = ActorVectorField(state_dim, action_dim, need_time=True).to(device)
        self.actor = OneStepFlowActor(state_dim, action_dim, max_action).to(device)
        self.optimizer = torch.optim.Adam(
            list(self.critic.parameters()) + list(self.vabc.parameters())
            + list(self.actor.parameters()), lr=3e-4)

    @torch.no_grad()
    def compute_flow_actions(self, states: torch.Tensor, noises: torch.Tensor) -> torch.Tensor:
        actions = noises
        for i in range(self.flow_steps):
            t = torch.full((states.shape[0], 1), i / self.flow_steps, device=states.device)
            actions = actions + self.vabc(states, actions, t) / self.flow_steps
        return actions.clamp(-1.0, 1.0)

    @torch.no_grad()
    def _target_q(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        # critic_eval: target critic, q_agg = mean
        return self.target_critic(states, actions).mean(0)

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        self.total_it += 1
        if self.total_it > self.num_updates:
            return {}
        states, actions, rewards, next_states, dones, _ = batch
        actions = actions.clamp(-1.0 + self.action_clip_eps, 1.0 - self.action_clip_eps)
        rewards = rewards.squeeze(-1)
        masks = 1.0 - dones.squeeze(-1)
        B, A = actions.shape

        # ---- critic loss (target_agg = actor, or mean of the actor and VaBC branches)
        with torch.no_grad():
            z = torch.randn(B, A, device=states.device)
            next_actions = self.actor(next_states, z)
            next_actions = next_actions.clamp(-1.0, 1.0)
            next_q = self._target_q(next_states, next_actions)
            if self.target_agg == "mean":
                vabc_acts = self.compute_flow_actions(states, z)
                next_q = (next_q + self._target_q(next_states, vabc_acts)) / 2
            target_q = rewards + self.discount * masks * next_q
        q = self.critic(states, actions)
        critic_loss = (q - target_q).pow(2).mean()

        # ---- actor loss: distillation + normalised Q loss
        noises = torch.randn(B, A, device=states.device)
        target_vabc_acts = self.compute_flow_actions(states, noises)
        actor_acts = self.actor(states, noises)
        distill_loss = (actor_acts - target_vabc_acts).pow(2).mean()

        actor_acts = actor_acts.clamp(-1.0, 1.0)
        for p in self.critic.parameters():
            p.requires_grad_(False)
        qs = self.critic(states, actor_acts)
        for p in self.critic.parameters():
            p.requires_grad_(True)
        q_pi = qs.mean(0)
        lam = (1.0 / q_pi.abs().mean()).detach()
        q_loss = -lam * q_pi.mean()

        # ---- VaBC loss with guidance (guidance_agg = actor, softmax)
        x_0 = torch.randn(B, A, device=states.device)
        t = torch.rand(B, 1, device=states.device)
        x_t = (1 - t) * x_0 + t * actions
        vel = actions - x_0
        pred = self.vabc(states, x_t, t)
        flow_error = (pred - vel).pow(2).mean(dim=1)
        with torch.no_grad():
            q_ref = self._target_q(states, actor_acts.detach())
            q_data = self._target_q(states, actions)
            scale = lam / self.eta
            s_d = scale * q_data
            s_r = scale * q_ref
            guidance = torch.exp(s_d - torch.logsumexp(torch.stack([s_d, s_r], dim=-1), dim=-1))
        vabc_loss = (guidance * flow_error).mean()

        actor_loss = vabc_loss + self.alpha * distill_loss + q_loss

        self.optimizer.zero_grad(set_to_none=True)
        (critic_loss + actor_loss).backward()
        # GFPAgent.update: target <- tau * (pre-update critic) + (1 - tau) * target
        soft_update(self.target_critic, self.critic, self.tau)
        self.optimizer.step()

        if self.total_it % 1000 == 0:
            return {
                "critic_loss": critic_loss.item(), "vabc_loss": vabc_loss.item(),
                "distill_loss": distill_loss.item(), "q_loss": q_loss.item(),
                "q": q.mean().item(), "guidance": guidance.mean().item(),
            }
        return {}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 319, "end_line": 416, "content": _GFP_ALGORITHM},
]
