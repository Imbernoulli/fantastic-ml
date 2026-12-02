"""MAC (Model-Based RL with Action Chunks) baseline -- rigorous codebase edit ops.

Paper: Park, Park, Lee, Levine, "Scalable Offline Model-Based RL with Action Chunks",
ICLR 2026, arXiv:2512.08108.
Official code: github.com/kwanyoungpark/MAC @ 150099d235f3667b17baad0b7a321145bd7797bd
(JAX/Flax). Port of agents/mac.py (MACAgent.dynamics_loss / success_loss / reward_loss /
bc_actor_loss / rollout / compute_gae / value_loss / critic_loss / total_loss / update /
target_update / sample_actions / sample_flow_actions / create / get_config),
utils/networks.py (MLP, default_init, GCValue, ActorVectorField, Dynamics),
utils/datasets.py (normalize, ACDataset.sample) and envs/env_utils.py (action clipping).

Hyperparameters: the paper's shared reward-based settings (Appendix, "Shared hyperparameters
for reward-based benchmark tasks": 1M gradient steps, lr 3e-4, Adam, batch 256, MLP
[512, 512, 512, 512]) and MAC's own table (GELU, layer norm in every network, target update
rate 0.005, discount 0.999, 10 flow steps, N_train 8, N_test 32, rollout length H 10, action
chunk n 10), the same for every setting (the paper uses one configuration for all tasks
except puzzle-4x5; no sweep). get_config(): value loss 'squared', GAE lambda 1.0, target
value network on, rollout batch = the whole batch (rollout_batch_size 1024 > batch 256).

Mechanics of the port (no algorithmic deviation):
  * Data = ACDataset.sample: a chunk start t is valid when t < (last transition of its
    trajectory) - n; the batch holds s_t (observations), the concatenated chunk
    a_{t:t+n-1} (actions, n * action_dim), s_{t+n} (next_observations) and
    rewards = MEAN over the chunk of gamma^i r_{t+i} (np.mean, as the code does, i.e. the
    paper's discounted chunk reward / n), masks = 1 (ACDataset sets them to ones, so the
    success head is trained toward 0 and the rollouts never terminate; kept as in the code).
    Sampled from replay_buffer.trajectories with the global torch RNG; the fixed loop's
    one-step batch is not used.
  * Observations: utils/datasets.normalize, (x - (max + min) / 2) / ((max - min) / 2 + 1e-3)
    with per-dimension min / max. Upstream reads them from the validation split; the fixed
    loop exposes the training split only, so they come from the training observations
    (CONFIG_OVERRIDES keeps the fixed loop's own normalisation off). The same map is part of
    the exported policy.
  * Dataset actions clipped to [-1 + 1e-5, 1 - 1e-5] (env_utils.make_env_and_datasets).
  * One Adam over every module except the target value (TrainState over the ModuleDict);
    total loss = dynamics + bc_actor (flow + distillation) + value + critic + success +
    reward, gradients routed as jax.grad over grad_params: the distillation target (10
    Euler steps of the BC flow), the model rollout (one-step actor + critic rejection
    sampling with N_train samples, dynamics, success and reward heads), the GAE targets
    (target value) and the critic target (online value) carry no gradient.
  * Target value <- tau * (pre-update value) + (1 - tau) * target, as target_update reads
    self.network (the pre-update params) -- done before the Adam step.
  * Evaluation = sample_actions(mode='test'): N_test one-step chunk samples with fresh
    N(0, I) noise, clipped to [-1, 1], the chunk with the highest critic value, and its
    FIRST action only (get_config action_chunking_test = 1; evaluate() executes the
    returned actions, so the policy re-plans every environment step). Stateless.
  * Flax defaults reproduced: Dense kernels variance_scaling(1, fan_avg, uniform) (= Xavier
    uniform), zero biases, gelu = tanh approximation, LayerNorm(eps=1e-6) after the
    activation of every hidden layer, Dynamics predicts the delta (delta_pred=True).
  * IN_TRAINING_EVAL_EVERY = 0: no periodic in-training evaluation (information only; the
    scored policy is the final one either way).
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_MAC_HEADER = """IN_TRAINING_EVAL_EVERY = 0"""

_MAC_ALGORITHM = """\
class _MacMLP(nn.Module):
    \"\"\"utils/networks.py MLP: Dense -> gelu -> LayerNorm on every hidden layer, linear head.\"\"\"

    def __init__(self, in_dim: int, out_dim: int, hidden_dims=(512, 512, 512, 512),
                 layer_norm: bool = True):
        super().__init__()
        dims = [in_dim] + list(hidden_dims)
        self.hidden = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden_dims))])
        self.norms = nn.ModuleList([nn.LayerNorm(h, eps=1e-6) for h in hidden_dims]) if layer_norm else None
        self.head = nn.Linear(dims[-1], out_dim)
        for layer in list(self.hidden) + [self.head]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.hidden):
            x = F.gelu(layer(x), approximate="tanh")
            if self.norms is not None:
                x = self.norms[i](x)
        return self.head(x)


class MacPolicy(nn.Module):
    \"\"\"MACAgent.sample_actions(mode='test'): rejection sampling over N_test one-step chunk
    samples by the chunk critic; returns the first action of the best chunk.\"\"\"

    def __init__(self, onestep: nn.Module, critic: nn.Module, obs_lo: torch.Tensor,
                 obs_hi: torch.Tensor, action_dim: int, chunk: int, n_test: int, max_action: float):
        super().__init__()
        self.onestep = onestep
        self.critic = critic
        self.register_buffer("obs_center", (obs_hi + obs_lo) / 2)
        self.register_buffer("obs_scale", (obs_hi - obs_lo) / 2 + 1e-3)
        self.action_dim = action_dim
        self.chunk_dim = action_dim * chunk
        self.n_test = n_test
        self.max_action = max_action

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.obs_center) / self.obs_scale

    def select(self, obs_n: torch.Tensor, n: int) -> torch.Tensor:
        \"\"\"Best of n one-step chunk samples per (normalised) observation, (B, chunk_dim).\"\"\"
        b = obs_n.shape[0]
        s = obs_n.unsqueeze(0).expand(n, b, obs_n.shape[-1])
        z = torch.randn(n, b, self.chunk_dim, dtype=obs_n.dtype, device=obs_n.device)
        a = self.onestep(torch.cat([s, z], dim=-1)).clamp(-1.0, 1.0)
        q = self.critic(torch.cat([s, a], dim=-1)).squeeze(-1)
        idx = q.argmax(dim=0)
        return a.gather(0, idx.view(1, b, 1).expand(1, b, self.chunk_dim)).squeeze(0)

    @torch.no_grad()
    def eval_action(self, state: torch.Tensor) -> torch.Tensor:
        chunk = self.select(self.normalize(state), self.n_test)
        return self.max_action * chunk[:, : self.action_dim]


class OfflineAlgorithm:
    \"\"\"MAC: action-chunk model + flow BC chunk policy with rejection sampling + model-based
    on-policy value learning (GAE over H model steps) and a chunk critic.\"\"\"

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
        self.total_it = 0
        self.discount = 0.999
        self.tau = 0.005
        self.chunk = 10                 # action chunk n
        self.horizon = 10               # rollout length H
        self.lam = 1.0                  # GAE lambda
        self.flow_steps = 10
        self.n_train = 8
        self.n_test = 32
        self.batch_size = 256
        self.action_dim = action_dim
        self.chunk_dim = action_dim * self.chunk
        hid = (512, 512, 512, 512)

        # ---- ACDataset over the trajectories (flat arrays, valid chunk starts)
        obs, act, rew, valid, off = [], [], [], [], 0
        for tr in replay_buffer.trajectories:
            o = np.asarray(tr["observations"], dtype=np.float32)
            n_tr = o.shape[0]
            obs.append(o)
            act.append(np.clip(np.asarray(tr["actions"], dtype=np.float32), -1 + 1e-5, 1 - 1e-5))
            rew.append(np.asarray(tr["rewards"], dtype=np.float32).reshape(-1))
            if n_tr - 1 - self.chunk > 0:
                valid.append(off + np.arange(n_tr - 1 - self.chunk))
            off += n_tr
        # host-side numpy arrays, as upstream's Dataset; a batch is moved to the device per step
        obs = np.concatenate(obs, axis=0)
        lo, hi = obs.min(axis=0), obs.max(axis=0)
        self._obs = ((obs - (hi + lo) / 2) / ((hi - lo) / 2 + 1e-3)).astype(np.float32)
        self._act = np.concatenate(act, axis=0)
        self._rew = np.concatenate(rew, axis=0)
        self._valid = np.concatenate(valid)
        self._steps = np.arange(self.chunk)
        self._rew_disc = (self.discount ** self._steps).astype(np.float32)
        obs_lo = torch.as_tensor(lo, device=device)
        obs_hi = torch.as_tensor(hi, device=device)

        # ---- networks (MACAgent.create)
        s, c = state_dim, self.chunk_dim
        self.dynamics = _MacMLP(s + c, s, hid).to(device)
        self.value = _MacMLP(s, 1, hid).to(device)
        self.target_value = deepcopy(self.value)
        for p in self.target_value.parameters():
            p.requires_grad_(False)
        self.critic = _MacMLP(s + c, 1, hid).to(device)
        self.actor_flow = _MacMLP(s + c + 1, c, hid).to(device)
        self.actor_onestep = _MacMLP(s + c, c, hid).to(device)
        self.success = _MacMLP(s + c, 1, hid).to(device)
        self.reward = _MacMLP(s + c, 1, hid).to(device)
        self.actor = MacPolicy(self.actor_onestep, self.critic, obs_lo, obs_hi, action_dim,
                               self.chunk, self.n_test, max_action).to(device)
        self._trained = [self.dynamics, self.value, self.critic, self.actor_flow,
                         self.actor_onestep, self.success, self.reward]
        self.optimizer = torch.optim.Adam([p for m in self._trained for p in m.parameters()], lr=3e-4)

    def _sample(self):
        \"\"\"ACDataset.sample: (s_t, a_{t:t+n-1}, mean_i gamma^i r_{t+i}, s_{t+n}).\"\"\"
        i = self._valid[np.random.randint(len(self._valid), size=self.batch_size)]
        idx = i[:, None] + self._steps[None, :]
        out = (self._obs[i], self._act[idx].reshape(self.batch_size, self.chunk_dim),
               (self._rew[idx] * self._rew_disc).mean(axis=1), self._obs[i + self.chunk])
        return [torch.as_tensor(x, device=self.device) for x in out]

    @torch.no_grad()
    def _flow_actions(self, obs: torch.Tensor, noises: torch.Tensor) -> torch.Tensor:
        a = noises
        for k in range(self.flow_steps):
            t = torch.full((obs.shape[0], 1), k / self.flow_steps, device=obs.device)
            a = a + self.actor_flow(torch.cat([obs, a, t], dim=-1)) / self.flow_steps
        return a.clamp(-1.0, 1.0)

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        self.total_it += 1
        obs, actions, rewards, next_obs = self._sample()
        B, C = actions.shape
        sa = torch.cat([obs, actions], dim=-1)

        # dynamics: delta prediction of s_{t+n}
        dyn_loss = (obs + self.dynamics(sa) - next_obs).pow(2).mean()

        # BC flow + one-step distillation
        x_0 = torch.randn(B, C, device=obs.device)
        t = torch.rand(B, 1, device=obs.device)
        x_t = (1 - t) * x_0 + t * actions
        flow_loss = (self.actor_flow(torch.cat([obs, x_t, t], dim=-1)) - (actions - x_0)).pow(2).mean()
        noises = torch.randn(B, C, device=obs.device)
        target_flow = self._flow_actions(obs, noises)
        distill_loss = (self.actor_onestep(torch.cat([obs, noises], dim=-1)) - target_flow).pow(2).mean()

        # model rollout (no gradient), GAE targets, critic target
        disc = self.discount ** self.chunk
        with torch.no_grad():
            ob = obs
            r_obs, r_act, r_next = [], [], []
            for _ in range(self.horizon):
                a = self.actor.select(ob, self.n_train)
                nob = ob + self.dynamics(torch.cat([ob, a], dim=-1))
                r_obs.append(ob)
                r_act.append(a)
                r_next.append(nob)
                ob = nob
            r_obs, r_act, r_next = torch.stack(r_obs), torch.stack(r_act), torch.stack(r_next)
            r_sa = torch.cat([r_obs, r_act], dim=-1)
            succ = (torch.sigmoid(self.success(r_sa).squeeze(-1)) > 0.5).float()
            r_rew = self.reward(r_sa).squeeze(-1)
            r_mask = 1.0 - succ
            values = self.target_value(r_obs).squeeze(-1)
            next_values = self.target_value(r_next).squeeze(-1)
            advs = torch.zeros_like(values)
            last = torch.zeros_like(values[0])
            for k in reversed(range(self.horizon)):
                delta = r_rew[k] + r_mask[k] * disc * next_values[k] - values[k]
                last = delta + r_mask[k] * disc * self.lam * last
                advs[k] = last
            returns = values + advs
            q_target = r_rew[0] + disc * r_mask[0] * self.value(r_next[0]).squeeze(-1)

        value_loss = (self.value(r_obs).squeeze(-1) - returns).pow(2).mean()
        q = self.critic(torch.cat([r_obs[0], r_act[0]], dim=-1)).squeeze(-1)
        critic_loss = (q - q_target).pow(2).mean()
        # success head: target 1 - masks with ACDataset's masks = 1
        succ_logit = self.success(sa).squeeze(-1)
        success_loss = F.binary_cross_entropy_with_logits(succ_logit, torch.zeros_like(succ_logit))
        reward_loss = (self.reward(sa).squeeze(-1) - rewards).pow(2).mean()

        loss = dyn_loss + (flow_loss + distill_loss) + value_loss + critic_loss + success_loss + reward_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # target_update reads the pre-update value params
        soft_update(self.target_value, self.value, self.tau)
        self.optimizer.step()

        if self.total_it % 1000 == 0:
            return {
                "dynamics_loss": dyn_loss.item(), "flow_loss": flow_loss.item(),
                "distill_loss": distill_loss.item(), "value_loss": value_loss.item(),
                "critic_loss": critic_loss.item(), "reward_loss": reward_loss.item(),
                "q": q.mean().item(), "return": returns.mean().item(),
            }
        return {}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 319, "end_line": 416, "content": _MAC_ALGORITHM},
    {"op": "replace", "file": _FILE, "start_line": 214, "end_line": 214,
     "content": "CONFIG_OVERRIDES: Dict[str, Any] = {}\n" + _MAC_HEADER},
]
