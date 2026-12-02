"""PARS (Penalizing infeasible Actions and Reward Scaling) baseline -- rigorous codebase edit ops.

Paper: Kim, Shin, Jung, Hong, Yoon, Sung, Lee, Lim, "Penalizing Infeasible Actions and
Reward Scaling in Reinforcement Learning with Offline Data", ICML 2025, arXiv:2507.08761.
Official code: github.com/LGAI-Research/pars @ 1205a3f65fcb1848bbeb77cef559aa90331999e1
(JAX/Flax 0.5.2 + optax 0.1.7). Port of PARS.py (Actor, Critic, EnsembleCritic,
uniform_init, cosine_annealing_lr_schedule, PARS.__init__ / _critic_loss / _critic_step
/ _actor_loss / _actor_step_scheduling / _update_target_params / train / select_action),
main.py (TrainConfig defaults, Q_min map, offline loop) and utils.py (ReplayBuffer
convert_D4RL / sample), with the offline part of the released Adroit configs
configs/offline_to_online/adroit/{pen,door}_cloned.yaml and
configs/offline/adroit_expert/pen_expert.yaml.

Hyperparameters (main.py TrainConfig + configs; paper App. F.3, Tab. 8-10, p.19):
  TD3+BC backbone, batch 256, Adam 3e-4 for actor and critic, actor lr cosine-annealed
  to 0 over scheduler_steps / policy_freq = 1.5M actor steps (actor_cosine_scheduler,
  "True on Adroit"), discount 0.99, tau 0.005, policy_freq 2 (the targets of actor and
  critic are updated on actor steps), target policy noise 0 (TrainConfig policy_noise
  0.0; noise_clip 0.5), 10 critics (2 hidden layers of 256, Dense -> LayerNorm -> ReLU,
  he_uniform kernels / bias 0.1, output layer U(+-3e-3)), target = min over a random
  subset of 2 target critics, actor 2x256 ReLU + tanh (flax default init), actor loss
  beta * ||pi(s) - a||^2 - lambda * min_k Q_k(s, pi(s)) with lambda = 1 / mean|min_k Q_k|,
  infeasible actions uniform on [-200, -100] u [100, 200] per dimension (ood weight 100,
  "infeasible region distance 100 on others") regressed to Q_min with weight alpha,
  Q_min pen -715 / door -42 / hammer -348 / relocate 0 (Tab. 8), reward scale 10
  (c_reward, Adroit), no state normalisation, 3M gradient steps (TrainConfig
  pretrain_steps = scheduler_steps = 3e6; no Adroit config overrides them; the paper
  gives no step count).
  Per dataset (beta, alpha), Tab. 10 / the configs:
    pen-cloned-v1 (0.01, 0.01), pen-expert-v1 (0.01, 0.01), door-cloned-v1 (0.01, 0.01)
    [also door-expert (0.1, 0.001), hammer-cloned (0.1, 0.001), hammer-expert
    (0.01, 0.001), relocate-cloned (0.01, 0.01), relocate-expert (0.1, 0.001)].
Data: d4rl.qlearning_dataset transitions (= this task's buffer), raw (unclipped) actions,
not_done = 1 - terminal, rewards x 10. Evaluation: the deterministic actor
(select_action).

Provenance: faithful, with TWO flagged points:
  * Hyperparameter fill-in (paper gives no config for this dataset): pen-human-v1 is not in PARS's
    evaluation (Adroit = cloned + expert, App. F.1) and the paper states no rule for
    unlisted datasets. Used: (beta 0.01, alpha 0.01) -- the value PARS uses on BOTH pen
    datasets (pen-cloned and pen-expert), and the most common Adroit setting
    (4 of 8 datasets). Everything else on pen-human is the Adroit-wide configuration
    (c_reward 10, Q_min -715, cosine actor schedule).
  * Training length: PARS's 3M gradient steps exceed the fixed loop's 1M calls, so each
    train() call performs three consecutive official PARS iterations (each with its own
    uniform batch of 256 drawn from the replay buffer, total_it counted per iteration,
    actor + target updates every 2nd iteration); 1M calls = 3M iterations, the scored
    policy is the 3M-iteration policy, as in the paper.
Mechanics of the port:
  * Random draws as in _critic_loss: target-policy noise N(0, 1) * policy_noise from the
    step key, the target-critic subset and the infeasible actions from its split (the
    noise is zero-scaled on Adroit).
  * The actor step uses the critic AFTER this iteration's critic update (as train()).
  * Module check vs the official Flax code (flax 0.5.2 / optax 0.1.7, float32, same
    weights, the official RNG draws injected, 16 iterations from identical states incl.
    both Adam states, a shortened cosine schedule, policy noise 0 and 0.2): forwards
    <= 5e-7 relative, losses <= 3e-7, every critic / actor gradient <= 3e-6 relative,
    Adam steps, target updates and the scheduled actor lr agree. One iteration differed
    in float32 (critic gradient 3e-2 relative): a ReLU input at 7e-10 rounds to the other
    sign in float32 at an infeasible action; recomputed in float64 both implementations
    agree to 5e-16 (inherent float32 round-off, not a port difference).
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_PARS_ALGORITHM = """\
class PARSActor(nn.Module):
    \"\"\"PARS.Actor: 2x256 ReLU -> tanh, flax default init (lecun_normal kernel, zero bias).\"\"\"

    def __init__(self, state_dim: int, action_dim: int, max_action: float):
        super().__init__()
        self.max_action = max_action
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, action_dim)
        for layer in (self.l1, self.l2, self.l3):
            # variance_scaling(1.0, 'fan_in', 'truncated_normal'): N(0, s^2) cut at +-2s,
            # s = sqrt(1 / fan_in) / .87962566103423978
            std = float(np.sqrt(1.0 / layer.in_features)) / 0.87962566103423978
            nn.init.trunc_normal_(layer.weight, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
            nn.init.zeros_(layer.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        return self.max_action * torch.tanh(self.l3(a))

    @torch.no_grad()
    def eval_action(self, state: torch.Tensor) -> torch.Tensor:
        return self(state)


class PARSEnsembleCritic(nn.Module):
    \"\"\"PARS.EnsembleCritic: n critics, each [Dense -> LayerNorm -> ReLU] x L -> Dense(1).

    Kernels stored (n, in, out) like the vmapped flax params; output (n, B).\"\"\"

    def __init__(self, in_dim: int, n: int = 10, hidden_dim: int = 256,
                 num_hidden_layers: int = 2, layer_norm: bool = True):
        super().__init__()
        self.n = n
        self.layer_norm = layer_norm
        dims = [in_dim] + [hidden_dim] * num_hidden_layers
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for i in range(num_hidden_layers):
            # he_uniform = variance_scaling(2.0, 'fan_in', 'uniform'); bias constant 0.1
            bound = float(np.sqrt(6.0 / dims[i]))
            self.weights.append(nn.Parameter(torch.empty(n, dims[i], dims[i + 1]).uniform_(-bound, bound)))
            self.biases.append(nn.Parameter(torch.full((n, 1, dims[i + 1]), 0.1)))
        self.ln_scale = nn.ParameterList(
            [nn.Parameter(torch.ones(n, 1, hidden_dim)) for _ in range(num_hidden_layers)])
        self.ln_bias = nn.ParameterList(
            [nn.Parameter(torch.zeros(n, 1, hidden_dim)) for _ in range(num_hidden_layers)])
        self.out_w = nn.Parameter(torch.empty(n, hidden_dim, 1).uniform_(-3e-3, 3e-3))
        self.out_b = nn.Parameter(torch.empty(n, 1, 1).uniform_(-3e-3, 3e-3))

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, action], dim=-1).unsqueeze(0).expand(self.n, -1, -1)
        for i in range(len(self.weights)):
            x = torch.baddbmm(self.biases[i], x, self.weights[i])
            if self.layer_norm:
                x = F.layer_norm(x, (x.shape[-1],), eps=1e-6)
                x = x * self.ln_scale[i] + self.ln_bias[i]
            x = F.relu(x)
        return torch.baddbmm(self.out_b, x, self.out_w).squeeze(-1)


class OfflineAlgorithm:
    \"\"\"PARS: TD3+BC with reward scaling + LayerNorm critics, a critic ensemble and a
    penalty pulling Q on infeasible (far out-of-range) actions down to Q_min.\"\"\"

    # (beta, alpha) per dataset: paper Tab. 10 / configs. The *-human datasets are not in the
    # paper: each uses the value PARS uses on that environment's cloned dataset.
    _HP = {
        "pen-cloned-v1": (0.01, 0.01), "door-cloned-v1": (0.01, 0.01),
        "hammer-cloned-v1": (0.1, 0.001), "relocate-cloned-v1": (0.01, 0.01),
        "pen-expert-v1": (0.01, 0.01), "door-expert-v1": (0.1, 0.001),
        "hammer-expert-v1": (0.01, 0.001), "relocate-expert-v1": (0.1, 0.001),
        "pen-human-v1": (0.01, 0.01), "door-human-v1": (0.01, 0.01), "hammer-human-v1": (0.1, 0.001), "relocate-human-v1": (0.01, 0.01),
    }
    # main.py min_q_map (paper Tab. 8)
    _QMIN = {"pen": -715.0, "door": -42.0, "hammer": -348.0, "relocate": 0.0}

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
        env = os.environ.get("ENV", "")
        self.device = device
        self.max_action = max_action
        self.replay_buffer = replay_buffer
        self.total_it = 0
        self.discount = 0.99
        self.tau = 0.005
        self.batch_size = 256
        self.policy_noise = 0.0 * max_action
        self.noise_clip = 0.5 * max_action
        self.policy_freq = 2
        self.num_ensemble = 10
        self.num_sample_ensemble = 2
        self.ood_action_weight = 100.0
        self.reward_scale = 10.0
        self.beta, self.alpha = self._HP.get(env, (0.01, 0.01))
        self.min_q = self._QMIN.get(env.split("-")[0], 0.0)
        if "singletask" in env.split("-"):
            # No PARS configuration for these datasets: TrainConfig defaults reward_scale 1 and
            # the repo's rule for a dataset outside min_q_map, dataset_min_q
            # (min_q = min reward / (1 - discount), main.py l.128-129); (beta, alpha) keep the
            # fill-in above.
            self.reward_scale = 1.0
            if replay_buffer is not None and replay_buffer._size > 0:
                r_min = float(replay_buffer._rewards[:replay_buffer._size].min()) * self.reward_scale
                self.min_q = r_min / (1.0 - self.discount)
        self.num_iterations = 3_000_000           # pretrain_steps
        self.iters_per_call = 3                   # 1M loop calls x 3 = 3M iterations
        self.base_lr, self.min_lr = 3e-4, 0.0
        self.scheduler_total = int(3_000_000 / self.policy_freq)   # cosine over actor steps
        self.actor_steps = 0

        self.actor = PARSActor(state_dim, action_dim, max_action).to(device)
        self.actor_target = deepcopy(self.actor)
        self.critic = PARSEnsembleCritic(state_dim + action_dim, n=self.num_ensemble).to(device)
        self.critic_target = deepcopy(self.critic)
        for p in list(self.actor_target.parameters()) + list(self.critic_target.parameters()):
            p.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.base_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        self._data_ready = False

    # -- random draws (in one place so the module check can replay reference draws)
    def _randn(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, device=self.device)

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, device=self.device)

    def _subset(self) -> torch.Tensor:
        return torch.randperm(self.num_ensemble, device=self.device)[: self.num_sample_ensemble]

    def _indices(self, n: int, size: int) -> torch.Tensor:
        return torch.randint(0, n, (size,), device=self.device)

    def _dataset(self):
        rb = self.replay_buffer
        n = rb._size
        self._n = n
        self._obs = rb._states[:n].to(self.device)
        self._act = rb._actions[:n].to(self.device)
        self._rew = rb._rewards[:n].to(self.device) * self.reward_scale
        self._next_obs = rb._next_states[:n].to(self.device)
        self._not_done = 1.0 - rb._dones[:n].to(self.device)
        self._data_ready = True

    def lr_at(self, step: int) -> float:
        \"\"\"cosine_annealing_lr_schedule, evaluated at optax's update count.\"\"\"
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
            1.0 + float(np.cos(np.pi * step / self.scheduler_total)))

    def iteration(self, state, action, next_state, reward, not_done) -> Dict[str, torch.Tensor]:
        \"\"\"One PARS.train() iteration on a given batch (reward already scaled).\"\"\"
        self.total_it += 1
        with torch.no_grad():
            noise = (self._randn(*action.shape) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)
            target_q = self.critic_target(next_state, next_action)
            if self.num_ensemble != self.num_sample_ensemble:
                target_q = target_q[self._subset()]
            target_q = reward + not_done * self.discount * target_q.min(0)[0].unsqueeze(-1)
        current_q = self.critic(state, action)
        q_loss = (current_q - target_q[:, 0].unsqueeze(0)).pow(2).mean()
        if self.alpha > 0:
            base = 2.0 * self._rand(*action.shape) - 1.0
            ood_action = torch.where(base < 0, base - 1.0, base + 1.0) * self.ood_action_weight
            current_q_ood = self.critic(state, ood_action)
            q_loss_ood = (current_q_ood - self.min_q).pow(2).mean()
        else:
            q_loss_ood = torch.zeros((), device=state.device)
        critic_loss = q_loss + self.alpha * q_loss_ood
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        info = {"q_loss": q_loss, "q_loss_ood": q_loss_ood, "q": current_q[0].mean()}
        if self.total_it % self.policy_freq == 0:
            for g in self.actor_optimizer.param_groups:
                g["lr"] = self.lr_at(self.actor_steps)
            pi = self.actor(state)
            for p in self.critic.parameters():
                p.requires_grad_(False)
            q_val = self.critic(state, pi)
            for p in self.critic.parameters():
                p.requires_grad_(True)
            q_min = q_val.min(0)[0]
            bc_penalty = (pi - action).pow(2).sum(-1)
            lmbda = (1.0 / q_min.abs().mean()).detach()
            actor_loss = (self.beta * bc_penalty - lmbda * q_min).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            self.actor_steps += 1
            # optax.incremental_update(new, old, tau) for actor and critic
            soft_update(self.actor_target, self.actor, self.tau)
            soft_update(self.critic_target, self.critic, self.tau)
            info["actor_loss"] = actor_loss
        return info

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        if self.total_it >= self.num_iterations:
            return {}
        if not self._data_ready:
            self._dataset()
        info = {}
        for _ in range(self.iters_per_call):
            if self.total_it >= self.num_iterations:
                break
            idx = self._indices(self._n, self.batch_size)
            info = self.iteration(self._obs[idx], self._act[idx], self._next_obs[idx],
                                  self._rew[idx], self._not_done[idx])
        if self.total_it % 3000 == 0:
            return {k: float(v.detach()) for k, v in info.items()}
        return {}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 319, "end_line": 416, "content": _PARS_ALGORITHM},
]
