"""MOBILE baseline -- rigorous codebase edit ops.

Paper: Sun, Zhang, Jia, Lin, Ye, Yu, "Model-Bellman Inconsistency for Model-based Offline
Reinforcement Learning", ICML 2023 (PMLR 202). Adroit results: Table 8 (D4RL v1, 4 seeds):
pen-human 30.1 +- 14.6, pen-cloned 69.0 +- 9.3, door-cloned 24.0 +- 22.8 (pen-expert not
reported).
Code: github.com/yihaosun1124/mobile @ 4882dce (MIT): train.py, policies/mobile.py,
dynamics/ensemble_dynamics.py, models/{nets,dynamics_model,actor_critic,dist}.py,
utils/{policy_trainer,scaler,termination_fns,buffer}.py, configs/adroit/*.py.

Hyperparameters (configs/adroit/default.py, shared): SAC actor 3x256 (Tanh-Gaussian, state-
conditioned sigma, log-sigma clamped to [-5, 2]) lr 3e-5; 10 critics 3x256 lr 3e-4 + target
copies, tau 0.005, gamma 0.99; auto entropy (target -action_dim, alpha lr 3e-5, alpha clamped
to [0, 1]); deterministic backup; reward normalisation (r - mean) / (std + 1e-3); dynamics: 7
Gaussian members 4x400 Swish (weight decays 2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4), 5 elites,
lr 3e-4, batch 256, holdout min(20 %, 1000), stop after max_epochs_since_update epochs without
a > 1 % holdout improvement; rollouts every 1000 steps from 50,000 dataset states, model buffer
keeps 5 rollout rounds; penalty from 10 next-state samples per elite; batch 256; 200 epochs x
1000 steps = 200,000 gradient steps (the paper's Adroit early stop, Appendix D.1).
Per dataset (keyed on ENV):
  pen-human  (configs/adroit/pen_human.py):  rollout 1, penalty 1.0, real ratio 0.8,
             max-Q backup off, max_epochs_since_update 20
  pen-cloned (configs/adroit/pen_cloned.py): rollout 1, penalty 0.5, real ratio 0.5,
             max-Q backup on, max_epochs_since_update 10
  door-cloned (no repo config; paper Table 4): rollout 3, penalty 0.5, repo defaults
             otherwise (real ratio 0.05, max-Q backup on, max_epochs_since_update 10)
  pen-expert (NOT PUBLISHED -- neither the paper nor the repo has it): pen-cloned's config.
Note on pen-cloned: the repo's default.py spells the penalty key "penalty-coef"; train.py adds
an argparse flag per key, both flags share dest penalty_coef and argparse keeps the FIRST
default, so `python train.py --task pen-cloned-v1` as shipped runs with penalty 1.0. The
config file and the paper (Table 4) both say 0.5; this port uses 0.5.

Deviations forced by the fixed loop: the loop always runs 1M train()
calls and exports the final policy; MOBILE updates for the first 200,000 calls and train() is a
no-op afterwards, so the exported policy is the 200k-step policy. The dynamics ensemble is
trained in the constructor (as train.py does before policy training) on the fixed loop's
dataset (= d4rl.qlearning_dataset transitions). The per-member early-stopping snapshot
(EnsembleLinear.saved_weight / saved_bias, registered as parameters upstream but never trained)
is a temporary copy here, deleted once the elites are restored. Real samples are the first
int(256 * real_ratio) rows of the fixed loop's uniform batch (upstream draws them uniformly from
its own copy of the dataset); the model-rollout buffer is a numpy ring buffer, as upstream.
Device-side ports of upstream numpy steps (scaler, model step, minibatch gathering) compute
the same quantities.
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_MOBILE_ALGORITHM = """\
_MOBILE_DEFAULT = {"rollout_length": 1, "penalty_coef": 1.0, "real_ratio": 0.05,
                   "max_q_backup": True, "max_epochs_since_update": 10}
_MOBILE_PER_ENV = {
    "pen-human-v1": {"rollout_length": 1, "penalty_coef": 1.0, "real_ratio": 0.8,
                     "max_q_backup": False, "max_epochs_since_update": 20},
    "pen-cloned-v1": {"rollout_length": 1, "penalty_coef": 0.5, "real_ratio": 0.5},
    # not published (paper / repo): pen-cloned's configuration
    "pen-expert-v1": {"rollout_length": 1, "penalty_coef": 0.5, "real_ratio": 0.5},
    "door-cloned-v1": {"rollout_length": 3, "penalty_coef": 0.5},
}


class _MobileMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims):
        super().__init__()
        dims = [input_dim] + list(hidden_dims)
        layers = []
        for i, o in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(i, o), nn.ReLU()]
        self.model = nn.Sequential(*layers)
        self.output_dim = dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _MobileActor(nn.Module):
    \"\"\"ActorProb + TanhDiagGaussian(unbounded=True, conditioned_sigma=True).\"\"\"

    def __init__(self, state_dim: int, action_dim: int, max_action: float):
        super().__init__()
        self.max_action = max_action
        self.backbone = _MobileMLP(state_dim, [256, 256, 256])
        self.mu = nn.Linear(256, action_dim)
        self.sigma = nn.Linear(256, action_dim)

    def _params(self, obs: torch.Tensor):
        h = self.backbone(obs)
        mu = self.mu(h)
        sigma = torch.clamp(self.sigma(h), min=-5.0, max=2.0).exp()
        return mu, sigma

    def rsample(self, obs: torch.Tensor):
        mu, sigma = self._params(obs)
        raw = mu + sigma * torch.randn_like(mu)
        action = torch.tanh(raw)
        log_prob = Normal(mu, sigma).log_prob(raw).sum(-1, keepdim=True)
        log_prob = log_prob - torch.log((1 - action.pow(2)) + 1e-6).sum(-1, keepdim=True)
        return action, log_prob

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.eval_action(obs)

    @torch.no_grad()
    def eval_action(self, state: torch.Tensor) -> torch.Tensor:
        \"\"\"Deterministic evaluation action (the mode: tanh of the mean).\"\"\"
        h = self.backbone(state)
        return self.max_action * torch.tanh(self.mu(h))


class _MobileCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.backbone = _MobileMLP(state_dim + action_dim, [256, 256, 256])
        self.last = nn.Linear(256, 1)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.last(self.backbone(torch.cat([obs, actions], dim=1)))


class _EnsembleLinear(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, num_ensemble: int, weight_decay: float):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(num_ensemble, input_dim, output_dim))
        self.bias = nn.Parameter(torch.zeros(num_ensemble, 1, output_dim))
        nn.init.trunc_normal_(self.weight, std=1 / (2 * input_dim ** 0.5))
        self.weight_decay = weight_decay

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = torch.einsum("ij,bjk->bik", x, self.weight)
        else:
            x = torch.einsum("bij,bjk->bik", x, self.weight)
        return x + self.bias

    def decay_loss(self) -> torch.Tensor:
        return self.weight_decay * (0.5 * (self.weight ** 2).sum())


class _EnsembleDynamicsModel(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims, num_ensemble: int,
                 num_elites: int, weight_decays):
        super().__init__()
        self.num_ensemble = num_ensemble
        self.num_elites = num_elites
        dims = [obs_dim + action_dim] + list(hidden_dims)
        self.backbones = nn.ModuleList([
            _EnsembleLinear(i, o, num_ensemble, wd)
            for i, o, wd in zip(dims[:-1], dims[1:], weight_decays[:-1])])
        self.output_layer = _EnsembleLinear(dims[-1], 2 * (obs_dim + 1), num_ensemble,
                                            weight_decays[-1])
        self.max_logvar = nn.Parameter(torch.ones(obs_dim + 1) * 0.5)
        self.min_logvar = nn.Parameter(torch.ones(obs_dim + 1) * -10)
        self.register_buffer("elites", torch.arange(num_elites))

    def forward(self, x: torch.Tensor):
        out = x
        for layer in self.backbones:
            out = layer(out)
            out = out * torch.sigmoid(out)          # Swish
        mean, logvar = torch.chunk(self.output_layer(out), 2, dim=-1)
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)   # soft_clamp
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return mean, logvar

    def layers(self):
        return list(self.backbones) + [self.output_layer]

    def decay_loss(self) -> torch.Tensor:
        return sum(layer.decay_loss() for layer in self.layers())


class OfflineAlgorithm:
    \"\"\"MOBILE: Model-Bellman inconsistency penalised model-based offline RL (SAC-N backbone).\"\"\"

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
        cfg = dict(_MOBILE_DEFAULT)
        cfg.update(_MOBILE_PER_ENV.get(os.environ.get("ENV", ""), {}))
        self.device = device
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.replay_buffer = replay_buffer
        self.total_it = 0
        self.num_updates = 200 * 1000           # epoch 200 x step_per_epoch 1000
        self.gamma = 0.99
        self.tau = 0.005
        self.rollout_freq = 1000
        self.rollout_batch_size = 50000
        self.rollout_length = int(cfg["rollout_length"])
        self.model_retain_epochs = 5
        self.real_ratio = float(cfg["real_ratio"])
        self.penalty_coef = float(cfg["penalty_coef"])
        self.num_samples = 10
        self.max_q_backup = bool(cfg["max_q_backup"])
        self.deterministic_backup = True
        self.max_epochs_since_update = int(cfg["max_epochs_since_update"])
        self.batch_size = 256

        self.actor = _MobileActor(state_dim, action_dim, max_action).to(device)
        self.critics = nn.ModuleList(
            [_MobileCritic(state_dim, action_dim) for _ in range(10)]).to(device)
        self.critics_old = deepcopy(self.critics)
        self.critics_old.eval()
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=3e-5)
        self.critics_optim = torch.optim.Adam(self.critics.parameters(), lr=3e-4)
        self.target_entropy = -float(action_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=3e-5)
        self.alpha = self.log_alpha.detach().exp()

        self.dynamics = _EnsembleDynamicsModel(
            state_dim, action_dim, [400, 400, 400, 400], num_ensemble=7, num_elites=5,
            weight_decays=[2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4]).to(device)
        self.dynamics_optim = torch.optim.Adam(self.dynamics.parameters(), lr=3e-4)
        self.scaler_mu = torch.zeros(1, state_dim + action_dim, device=device)
        self.scaler_std = torch.ones(1, state_dim + action_dim, device=device)
        self.r_mean = 0.0
        self.r_std = 1.0

        # model-rollout buffer (numpy, as upstream utils/buffer.py)
        m = self.rollout_batch_size * self.rollout_length * self.model_retain_epochs
        self.fake_obs = np.zeros((m, state_dim), dtype=np.float32)
        self.fake_next_obs = np.zeros((m, state_dim), dtype=np.float32)
        self.fake_actions = np.zeros((m, action_dim), dtype=np.float32)
        self.fake_rewards = np.zeros((m, 1), dtype=np.float32)
        self.fake_terminals = np.zeros((m, 1), dtype=np.float32)
        self.fake_ptr = 0
        self.fake_size = 0
        self.fake_max = m
        self.is_pen = os.environ.get("ENV", "").startswith("pen")

        if replay_buffer is not None and int(replay_buffer._size) > 0:
            n = int(replay_buffer._size)
            r = replay_buffer._rewards[:n]
            self.r_mean = float(r.mean())
            self.r_std = float(r.std(unbiased=False))
            self._train_dynamics(replay_buffer)

    # ---------------------------------------------------------------- dynamics
    def _norm_reward(self, r: torch.Tensor) -> torch.Tensor:
        return (r - self.r_mean) / (self.r_std + 1e-3)

    def _scale(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.scaler_mu) / self.scaler_std

    def _train_dynamics(self, rb):
        model = self.dynamics
        n = int(rb._size)
        obs = rb._states[:n]
        act = rb._actions[:n]
        inputs = torch.cat([obs, act], dim=-1)
        targets = torch.cat([rb._next_states[:n] - obs, self._norm_reward(rb._rewards[:n])], dim=-1)
        holdout_size = min(int(n * 0.2), 1000)
        train_size = n - holdout_size
        perm = torch.as_tensor(np.random.permutation(n), device=inputs.device)
        tr, ho = perm[:train_size], perm[train_size:]
        train_inputs, train_targets = inputs[tr], targets[tr]
        holdout_inputs, holdout_targets = inputs[ho], targets[ho]
        del inputs, targets
        self.scaler_mu = train_inputs.mean(0, keepdim=True)
        std = train_inputs.std(0, unbiased=False, keepdim=True)
        std[std < 1e-12] = 1.0
        self.scaler_std = std
        train_inputs = self._scale(train_inputs)
        holdout_inputs = self._scale(holdout_inputs)

        E = model.num_ensemble
        holdout_losses = [1e10 for _ in range(E)]
        data_idxes = torch.as_tensor(np.random.randint(train_size, size=[E, train_size]),
                                     device=train_inputs.device)
        saved = [(layer.weight.detach().clone(), layer.bias.detach().clone())
                 for layer in model.layers()]           # early-stopping snapshot (temporary)
        epoch, cnt, bs = 0, 0, 256
        while True:
            epoch += 1
            model.train()
            for b in range(int(np.ceil(train_size / bs))):
                idx = data_idxes[:, b * bs:(b + 1) * bs]
                mean, logvar = model(train_inputs[idx])
                inv_var = torch.exp(-logvar)
                mse_loss_inv = (torch.pow(mean - train_targets[idx], 2) * inv_var).mean(dim=(1, 2))
                var_loss = logvar.mean(dim=(1, 2))
                loss = mse_loss_inv.sum() + var_loss.sum() + model.decay_loss()
                loss = loss + 0.01 * model.max_logvar.sum() - 0.01 * model.min_logvar.sum()
                self.dynamics_optim.zero_grad()
                loss.backward()
                self.dynamics_optim.step()
            model.eval()
            with torch.no_grad():
                mean, _ = model(holdout_inputs)
                new_losses = ((mean - holdout_targets) ** 2).mean(dim=(1, 2)).cpu().numpy().tolist()
            # shuffle each member's bootstrap indices
            order = torch.argsort(torch.rand(data_idxes.shape, device=data_idxes.device), dim=-1)
            data_idxes = torch.gather(data_idxes, 1, order)
            improved = []
            for i in range(E):
                if (holdout_losses[i] - new_losses[i]) / holdout_losses[i] > 0.01:
                    improved.append(i)
                    holdout_losses[i] = new_losses[i]
            if improved:
                with torch.no_grad():
                    for (sw, sb), layer in zip(saved, model.layers()):
                        sw[improved] = layer.weight.detach()[improved]
                        sb[improved] = layer.bias.detach()[improved]
                cnt = 0
            else:
                cnt += 1
            if cnt >= self.max_epochs_since_update:
                break
        elites = sorted(range(E), key=lambda i: holdout_losses[i])[:model.num_elites]
        with torch.no_grad():
            model.elites.copy_(torch.as_tensor(elites, device=model.elites.device))
            for (sw, sb), layer in zip(saved, model.layers()):
                layer.weight.copy_(sw)
                layer.bias.copy_(sb)
        del saved, train_inputs, train_targets, holdout_inputs, holdout_targets, data_idxes
        model.eval()
        print(f"MOBILE dynamics: {epoch} epochs, elites {elites}, holdout loss "
              f"{float(np.mean(sorted(holdout_losses)[:model.num_elites])):.6f}", flush=True)

    @torch.no_grad()
    def _model_step(self, obs: torch.Tensor, action: torch.Tensor):
        mean, logvar = self.dynamics(self._scale(torch.cat([obs, action], dim=-1)))
        mean[..., :-1] += obs
        std = torch.sqrt(torch.exp(logvar))
        samples = mean + torch.randn_like(mean) * std
        b = obs.shape[0]
        elites = self.dynamics.elites.cpu().numpy()
        model_idxs = torch.as_tensor(np.random.choice(elites, size=b), device=obs.device)
        s = samples[model_idxs, torch.arange(b, device=obs.device)]
        next_obs, reward = s[:, :-1], s[:, -1:]
        if self.is_pen:
            terminal = (next_obs[:, 26] < 0.075).unsqueeze(-1)    # termination_fn_pen
        else:
            terminal = torch.zeros(b, 1, dtype=torch.bool, device=obs.device)
        return next_obs, reward, terminal

    @torch.no_grad()
    def _rollout(self):
        rb = self.replay_buffer
        n = int(rb._size)
        idx = torch.as_tensor(np.random.randint(0, n, size=self.rollout_batch_size),
                              device=rb._states.device)
        observations = rb._states[idx].to(self.device)
        parts = {"obs": [], "next_obs": [], "actions": [], "rewards": [], "terminals": []}
        for _ in range(self.rollout_length):
            actions, _ = self.actor.rsample(observations)
            next_obs, rewards, terminals = self._model_step(observations, actions)
            parts["obs"].append(observations.cpu().numpy())
            parts["next_obs"].append(next_obs.cpu().numpy())
            parts["actions"].append(actions.cpu().numpy())
            parts["rewards"].append(rewards.cpu().numpy())
            parts["terminals"].append(terminals.float().cpu().numpy())
            nonterm = ~terminals.flatten()
            if int(nonterm.sum()) == 0:
                break
            observations = next_obs[nonterm]
        data = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
        b = len(data["obs"])
        where = np.arange(self.fake_ptr, self.fake_ptr + b) % self.fake_max
        self.fake_obs[where] = data["obs"]
        self.fake_next_obs[where] = data["next_obs"]
        self.fake_actions[where] = data["actions"]
        self.fake_rewards[where] = data["rewards"]
        self.fake_terminals[where] = data["terminals"]
        self.fake_ptr = (self.fake_ptr + b) % self.fake_max
        self.fake_size = min(self.fake_size + b, self.fake_max)

    # ---------------------------------------------------------------- policy
    @torch.no_grad()
    def _compute_lcb(self, obss: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        mean, logvar = self.dynamics(self._scale(torch.cat([obss, actions], dim=-1)))
        mean[..., :-1] += obss
        std = torch.sqrt(torch.exp(logvar))
        el = self.dynamics.elites
        mean, std = mean[el], std[el]
        samples = torch.stack([mean + torch.randn_like(std) * std
                               for _ in range(self.num_samples)], 0)
        pred_next_obss = samples[..., :-1]
        ns, ne, b, d = pred_next_obss.shape
        pred_next_obss = pred_next_obss.reshape(-1, d)
        pred_next_actions, _ = self.actor.rsample(pred_next_obss)
        qs = torch.cat([c(pred_next_obss, pred_next_actions) for c in self.critics_old], 1)
        qs = torch.min(qs, 1)[0].reshape(ns, ne, b, 1)
        return qs.mean(0).std(0)

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        self.total_it += 1
        if self.total_it > self.num_updates:
            return {"frozen": 1.0}
        if (self.total_it - 1) % self.rollout_freq == 0:
            self._rollout()
        states, actions, rewards, next_states, dones, _ = batch
        real_n = int(self.batch_size * self.real_ratio)
        fake_n = self.batch_size - real_n
        fi = np.random.randint(0, self.fake_size, size=fake_n)
        dev = states.device

        def _t(a):
            return torch.as_tensor(a[fi], device=dev)

        obss = torch.cat([states[:real_n], _t(self.fake_obs)], 0)
        acts = torch.cat([actions[:real_n], _t(self.fake_actions)], 0)
        next_obss = torch.cat([next_states[:real_n], _t(self.fake_next_obs)], 0)
        rews = torch.cat([self._norm_reward(rewards[:real_n]), _t(self.fake_rewards)], 0)
        terms = torch.cat([dones[:real_n], _t(self.fake_terminals)], 0)
        bsz = obss.shape[0]

        qs = torch.stack([c(obss, acts) for c in self.critics], 0)
        with torch.no_grad():
            penalty = self._compute_lcb(obss, acts)
            penalty[:real_n] = 0.0
            if self.max_q_backup:
                tmp_next_obss = next_obss.unsqueeze(1).repeat(1, 10, 1).view(bsz * 10, -1)
                tmp_next_actions, _ = self.actor.rsample(tmp_next_obss)
                tmp_next_qs = torch.cat([c(tmp_next_obss, tmp_next_actions)
                                         for c in self.critics_old], 1)
                tmp_next_qs = tmp_next_qs.view(bsz, 10, len(self.critics_old)).max(1)[0]
                next_q = torch.min(tmp_next_qs, 1)[0].reshape(-1, 1)
            else:
                next_actions, next_log_probs = self.actor.rsample(next_obss)
                next_qs = torch.cat([c(next_obss, next_actions) for c in self.critics_old], 1)
                next_q = torch.min(next_qs, 1)[0].reshape(-1, 1)
                if not self.deterministic_backup:
                    next_q = next_q - self.alpha * next_log_probs
            target_q = (rews - self.penalty_coef * penalty) + self.gamma * (1 - terms) * next_q
            target_q = torch.clamp(target_q, 0, None)

        critic_loss = ((qs - target_q) ** 2).mean()
        self.critics_optim.zero_grad()
        critic_loss.backward()
        self.critics_optim.step()

        a, log_probs = self.actor.rsample(obss)
        qas = torch.cat([c(obss, a) for c in self.critics], 1)
        actor_loss = -torch.min(qas, 1)[0].mean() + self.alpha * log_probs.mean()
        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        lp = log_probs.detach() + self.target_entropy
        alpha_loss = -(self.log_alpha * lp).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()
        self.alpha = torch.clamp(self.log_alpha.detach().exp(), 0.0, 1.0)

        soft_update(self.critics_old, self.critics, self.tau)

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "alpha": float(self.alpha.item()),
            "penalty": float(penalty[real_n:].mean().item()) if fake_n else 0.0,
        }
"""

# Ordered bottom-to-top so line numbers remain stable across ops.
OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 319,
        "end_line": 416,
        "content": _MOBILE_ALGORITHM,
    },
]
