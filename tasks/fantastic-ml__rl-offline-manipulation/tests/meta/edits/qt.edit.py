"""QT (Q-value regularized Transformer) baseline -- rigorous codebase edit ops.

Paper: Hu, Fan, Huang, Shen, Zhang, Wang, Tao, "Q-value Regularized Transformer for Offline
Reinforcement Learning", ICML 2024, arXiv:2405.17098.
Official code: github.com/charleshsc/QT @ cb9e1a4 (PyTorch). Port of experiment.py (data,
get_batch, model / critic / trainer construction, the training length), decision_transformer/
models/ql_DT.py (DecisionTransformer, Critic, get_action), models/trajectory_gpt2.py (the
position-embedding-free GPT-2 of decision-transformer, transformers 4.5.1 blocks),
training/ql_trainer.py (Trainer.train_step, EMA, schedules) and evaluation/evaluate_episodes.py
(evaluate_episode_rtg: the return-to-go bookkeeping of an episode).

Hyperparameters (run.sh, experiment.py defaults):
  K 20, embed 256, 4 layers, 4 heads, n_inner 1024, ReLU, dropout 0.1 (embedding / attention /
  residual), max_ep_len 1000; batch 256; Adam lr 3e-4 weight decay 1e-4 for the transformer,
  Adam 3e-4 for the twin critic (3 x 256 Mish MLPs); both cosine-annealed per 1000-step
  iteration with T_max = max_iters = 500 (lr_decay); gradient-norm clip 9.0; discount 0.99;
  tau 0.005; EMA of the transformer (0.995, every 5 steps after 1000) supplies the bootstrap
  action; k_rewards + use_discount critic target; eta (Q weight) pen 0.1, door-cloned 0.001;
  eta2 1.0 (lambda 1.0); state normalisation by the trajectories' mean / std (+1e-6); reward
  scale 1000 (pen) / 100 (door); evaluation targets [12000, 6000] (pen) / [2000, 1000, 500]
  (door) with 50 candidate return-to-go rows, the last one set from the critic, the action
  drawn by softmax over the critic's Q of the 50 candidate actions.
  Training length = the reported runs' (--early_stop): iterations 0..early_epoch, i.e.
  101 x 1000 steps for pen (early_epoch 100, the default) and 61 x 1000 for door-cloned
  (--early_epoch 60).
  Hyperparameter fill-in (paper gives no config for this dataset): pen-expert has no command
  in run.sh; it takes the pen configuration (pen-human = pen-cloned there: eta 0.1, grad_norm
  9.0, same length).
Data: replay_buffer.trajectories (the D4RL episodes split at terminals / timeouts, exactly
D4RL/create_dataset.py's pkl), segments sampled with probability proportional to episode length
and a uniform start (get_batch).
Evaluation: the online transformer with the TARGET critic (Trainer.train_iteration passes
critic_target to the eval function), a stateful policy: the carry holds the last K normalised
states, actions, rewards, per-target returns-to-go and timesteps (left zero padding as in
get_action), and the return-to-go of each target drops by reward / scale after every step.

Provenance: faithful, no deviations in the method (one hyperparameter fill-in, above). Mechanics of the port:
  * GPT-2: plain torch modules with the transformers 4.5.1 numerics (Conv1D as Linear, causal
    mask -1e4, additive padding mask (1 - m) * -1e4, scale by sqrt(head dim), LayerNorm eps
    1e-5, N(0, 0.02) init of the GPT-2 linears / embedding, zero biases); the causal mask is
    computed instead of held as a 1024 x 1024 buffer; the unused token embedding (vocab 1) and
    reward head are kept for an identical parameter set.
  * IN_TRAINING_EVAL_EVERY = 0: no periodic in-training evaluation (information only; the scored
    policy is the final one under the trusted evaluator). QT's evaluation draws from the global
    torch RNG (candidate multinomial, door return-to-go noise), so the training trajectory is
    equally distributed as, but not bit-identical to, a run evaluating every 5k steps.
  * The fixed loop calls train() 1M times; QT trains for its own step count, then train() stops
    updating (the final policy is the step-101k / 61k policy; the paper reports the best
    evaluation over training, the task scores the final policy).
  * The bootstrap action of the critic target is computed without gradient (the official code
    builds and then detaches that graph: same numbers, same random draws).
  * Evaluation on door-cloned (3 targets) adds two N(0, 1) return-to-go rows; the official code
    draws them over the whole history and keeps the last K, the port draws the last K directly
    (the same distribution; pen has no such rows).
  * Module check vs the official modules (same weights, same inputs): transformer forward in
    eval and train mode (same dropout draws), critic, one full train_step (losses, both
    optimiser steps, EMA / target updates) and a 30-step evaluation episode of get_action with
    its return-to-go bookkeeping.
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_QT_ALGORITHM = r'''
# The periodic in-training evaluation is information only (the score is the final policy under
# the trusted evaluator); QT's 50-candidate stateful evaluation made it ~half the wall clock.
IN_TRAINING_EVAL_EVERY = 0

class _GPT2Attention(nn.Module):
    """transformers 4.5.1 GPT-2 Attention (scale=True), Conv1D as Linear."""

    def __init__(self, n_embd: int, n_head: int, pdrop: float):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(pdrop)
        self.resid_dropout = nn.Dropout(pdrop)

    def forward(self, x: torch.Tensor, add_mask: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        hd = C // self.n_head
        q = q.view(B, L, self.n_head, hd).permute(0, 2, 1, 3)
        k = k.view(B, L, self.n_head, hd).permute(0, 2, 3, 1)
        v = v.view(B, L, self.n_head, hd).permute(0, 2, 1, 3)
        w = torch.matmul(q, k) / (float(hd) ** 0.5)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=x.device)).view(1, 1, L, L)
        w = torch.where(causal, w, torch.full_like(w, -1e4))
        w = w + add_mask
        w = torch.softmax(w, dim=-1)
        w = self.attn_dropout(w)
        a = torch.matmul(w, v).permute(0, 2, 1, 3).contiguous().view(B, L, C)
        return self.resid_dropout(self.c_proj(a))


class _GPT2Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_inner: int, pdrop: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd, eps=1e-5)
        self.attn = _GPT2Attention(n_embd, n_head, pdrop)
        self.ln_2 = nn.LayerNorm(n_embd, eps=1e-5)
        self.c_fc = nn.Linear(n_embd, n_inner)
        self.c_proj = nn.Linear(n_inner, n_embd)
        self.mlp_dropout = nn.Dropout(pdrop)

    def forward(self, x: torch.Tensor, add_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), add_mask)
        h = self.c_proj(F.relu(self.c_fc(self.ln_2(x))))
        return x + self.mlp_dropout(h)


class _GPT2(nn.Module):
    """decision-transformer's trajectory_gpt2.GPT2Model (no position embeddings)."""

    def __init__(self, n_embd: int, n_layer: int, n_head: int, n_inner: int, pdrop: float):
        super().__init__()
        self.wte = nn.Embedding(1, n_embd)             # unused (vocab_size=1), as in the reference
        self.drop = nn.Dropout(pdrop)
        self.h = nn.ModuleList([_GPT2Block(n_embd, n_head, n_inner, pdrop) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd, eps=1e-5)
        for m in self.modules():                         # GPT2PreTrainedModel._init_weights
            if isinstance(m, (nn.Linear, nn.Embedding)):
                m.weight.data.normal_(mean=0.0, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.LayerNorm):
                m.bias.data.zero_()
                m.weight.data.fill_(1.0)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        add_mask = (1.0 - attention_mask.to(x.dtype))[:, None, None, :] * -10000.0
        x = self.drop(x)
        for blk in self.h:
            x = blk(x, add_mask)
        return self.ln_f(x)


class QTCritic(nn.Module):
    """ql_DT.Critic: twin 3 x 256 Mish MLPs (PyTorch default init)."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()

        def mlp():
            return nn.Sequential(nn.Linear(state_dim + action_dim, hidden_dim), nn.Mish(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.Mish(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.Mish(),
                                 nn.Linear(hidden_dim, 1))
        self.q1_model = mlp()
        self.q2_model = mlp()

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x), self.q2_model(x)

    def q_min(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)


class QTDecisionTransformer(nn.Module):
    """ql_DT.DecisionTransformer (sar=False): tokens (R_t, s_t, a_t)."""

    def __init__(self, state_dim: int, act_dim: int, hidden_size: int = 256, n_layer: int = 4,
                 n_head: int = 4, pdrop: float = 0.1, max_ep_len: int = 1000, scale: float = 1000.0):
        super().__init__()
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.hidden_size = hidden_size
        self.scale = scale
        self.transformer = _GPT2(hidden_size, n_layer, n_head, 4 * hidden_size, pdrop)
        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_return = nn.Linear(1, hidden_size)
        self.embed_rewards = nn.Linear(1, hidden_size)
        self.embed_state = nn.Linear(state_dim, hidden_size)
        self.embed_action = nn.Linear(act_dim, hidden_size)
        self.embed_ln = nn.LayerNorm(hidden_size)
        self.predict_state = nn.Linear(hidden_size, state_dim)
        self.predict_action = nn.Sequential(nn.Linear(hidden_size, act_dim), nn.Tanh())
        self.predict_rewards = nn.Linear(hidden_size, 1)

    def forward(self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor,
                returns_to_go: torch.Tensor, timesteps: torch.Tensor,
                attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = states.shape[0], states.shape[1]
        time_embeddings = self.embed_timestep(timesteps)
        state_embeddings = self.embed_state(states) + time_embeddings
        action_embeddings = self.embed_action(actions) + time_embeddings
        returns_embeddings = self.embed_return(returns_to_go) + time_embeddings
        stacked = torch.stack((returns_embeddings, state_embeddings, action_embeddings), dim=1)
        stacked = stacked.permute(0, 2, 1, 3).reshape(B, 3 * L, self.hidden_size)
        stacked = self.embed_ln(stacked)
        mask = torch.stack((attention_mask, attention_mask, attention_mask), dim=1).permute(0, 2, 1)
        mask = mask.reshape(B, 3 * L)
        x = self.transformer(stacked, mask)
        x = x.reshape(B, L, 3, self.hidden_size).permute(0, 2, 1, 3)
        action_preds = self.predict_action(x[:, 1])
        state_preds = self.predict_state(x[:, 2])
        return state_preds, action_preds


class QTPolicy(nn.Module):
    """The evaluated policy: the online transformer + the target critic, stateful (get_action
    with evaluate_episode_rtg's history and return-to-go bookkeeping in the carry)."""

    def __init__(self, dt: QTDecisionTransformer, critic_target: QTCritic, state_mean: np.ndarray,
                 state_std: np.ndarray, targets, scale: float, K: int, max_action: float):
        super().__init__()
        self.dt = dt
        self.critic_target = critic_target
        self.register_buffer("s_mean", torch.as_tensor(state_mean, dtype=torch.float32))
        self.register_buffer("s_std", torch.as_tensor(state_std, dtype=torch.float32))
        self.register_buffer("targets", torch.as_tensor(
            [float(t) / scale for t in targets], dtype=torch.float32))
        self.n_targets = len(targets)
        self.scale = float(scale)
        self.K = int(K)
        self.action_dim = dt.act_dim
        self.max_action = max_action

    def eval_initial_state(self) -> List[torch.Tensor]:
        K, sd, ad, nt = self.K, self.dt.state_dim, self.dt.act_dim, self.n_targets
        dev = self.s_mean.device
        return [torch.zeros(1, K, sd, device=dev), torch.zeros(1, K, ad, device=dev),
                torch.zeros(1, K, 1, device=dev), torch.zeros(nt, K, device=dev),
                torch.zeros(1, K, dtype=torch.long, device=dev), torch.zeros(1, dtype=torch.long, device=dev)]

    def eval_step(self, obs: torch.Tensor, prev_action: torch.Tensor, prev_reward: torch.Tensor,
                  t: torch.Tensor, carry: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        S, A, R, G, T, n = carry[0], carry[1], carry[2], carry[3], carry[4], carry[5]
        K, nt = self.K, self.n_targets
        started = (n > 0).to(S.dtype)                                 # [1]
        # the previous step's action / reward replace the zero padding of the newest slot
        A = torch.cat([A[:, :-1], (started.view(1, 1, 1) * prev_action.view(1, 1, -1))], dim=1)
        R = torch.cat([R[:, :-1], (started.view(1, 1, 1) * prev_reward.view(1, 1, 1))], dim=1)
        g_next = started.view(1) * (G[:, -1] - prev_reward.view(1) / self.scale) \
            + (1.0 - started.view(1)) * self.targets
        s_new = ((obs.view(1, -1) - self.s_mean) / self.s_std).view(1, 1, -1)
        S = torch.cat([S[:, 1:], s_new], dim=1)
        A = torch.cat([A[:, 1:], torch.zeros_like(A[:, :1])], dim=1)
        R = torch.cat([R[:, 1:], torch.zeros_like(R[:, :1])], dim=1)
        G = torch.cat([G[:, 1:], g_next.view(nt, 1)], dim=1)
        T = torch.cat([T[:, 1:], t.view(1, 1).to(T.dtype)], dim=1)
        n = torch.clamp(n + 1, max=K)
        mask = (torch.arange(K, device=S.device).view(1, K) >= (K - n).view(1, 1)).to(torch.long)
        valid = mask.to(S.dtype).view(1, K, 1)
        # get_action: 50 candidates
        reps = 50 // nt
        rtg = G.view(nt, K, 1).repeat_interleave(reps, dim=0)
        n_noise = 50 - nt * reps
        if n_noise > 0:
            rtg = torch.cat([rtg, torch.randn(n_noise, K, 1, device=S.device) * valid], dim=0)
        rtg_last = rtg[:, -1]
        noise = torch.randn_like(rtg_last[nt:]) * 0.1
        rtg_last = torch.cat([rtg_last[:nt], rtg_last[nt:] + noise], dim=0)
        q_prev = self.critic_target.q_min(S[:, -2], A[:, -2]).view(1, 1) - R[:, -2].view(1, 1) / self.scale
        rtg_last = torch.cat([rtg_last[:-1], q_prev], dim=0)
        rtg = torch.cat([rtg[:, :-1], rtg_last.view(50, 1, 1)], dim=1)
        Sb = S.repeat_interleave(50, dim=0)
        Ab = A.repeat_interleave(50, dim=0)
        Rb = R.repeat_interleave(50, dim=0)
        Tb = T.repeat_interleave(50, dim=0)
        Mb = mask.repeat_interleave(50, dim=0)
        _, action_preds = self.dt(Sb, Ab, Rb, rtg, Tb, Mb)
        action_preds = action_preds[:, -1, :]
        q_value = self.critic_target.q_min(Sb[:, -1], action_preds).flatten()
        idx = torch.multinomial(torch.softmax(q_value, dim=-1), 1)
        action = action_preds[idx].view(1, -1)
        return action, [S, A, R, G, T, n]


_QT_DATASETS = {
    # dataset: (eta, grad_norm, early_epoch, reward scale, evaluation targets)
    "pen-human-v1": (0.1, 9.0, 100, 1000.0, [12000, 6000]),
    "pen-cloned-v1": (0.1, 9.0, 100, 1000.0, [12000, 6000]),
    "pen-expert-v1": (0.1, 9.0, 100, 1000.0, [12000, 6000]),   # pen category (no command of its own)
    "door-cloned-v1": (0.001, 9.0, 60, 100.0, [2000, 1000, 500]),
    # No QT configuration exists for these datasets: experiment.py defaults (eta 1.0, grad_norm
    # 2.0, early_epoch 100 -- every published QT command trains with --early_stop at its
    # early_epoch), scale 1000 (the 1000-step convention of its gym / pen branches) and targets =
    # [0 (the return upper bound), the best trajectory return in the dataset, rounded] --
    # fill-ins, as its antmaze branch conditions on the attainable range.
    "cube-double-play-singletask-task2-v0": (1.0, 2.0, 100, 1000.0, [0.0, -1400.0]),
    "puzzle-4x4-play-singletask-task4-v0": (1.0, 2.0, 100, 1000.0, [0.0, -5600.0]),
}


class OfflineAlgorithm:
    """QT (Hu et al., ICML 2024) -- see the provenance block of qt.edit.py."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        replay_buffer: "ReplayBuffer" = None,
        discount: float = 0.99,
        tau: float = 5e-3,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        orthogonal_init: bool = True,
        device: str = "cuda",
    ):
        env_name = os.environ.get("ENV", "")
        eta, grad_norm, early_epoch, scale, targets = _QT_DATASETS[env_name]
        self.device = device
        self.total_it = 0
        self.K, self.batch_size, self.max_ep_len = 20, 256, 1000
        self.discount, self.tau = 0.99, 0.005
        self.eta, self.eta2, self.grad_norm, self.scale = eta, 1.0, grad_norm, scale
        self.num_steps_per_iter = 1000
        self.n_updates = (early_epoch + 1) * self.num_steps_per_iter
        self.step_start_ema, self.update_ema_every, self.ema_decay = 1000, 5, 0.995
        self.step = 0
        self.state_dim, self.action_dim = state_dim, action_dim

        self.trajectories = replay_buffer.trajectories
        states = np.concatenate([tr["observations"] for tr in self.trajectories], axis=0)
        self.state_mean = np.mean(states, axis=0)
        self.state_std = np.std(states, axis=0) + 1e-6
        traj_lens = np.array([len(tr["observations"]) for tr in self.trajectories])
        # each trajectory's undiscounted return-to-go, computed once (get_batch's
        # discount_cumsum(rewards[si:], 1.0) is the suffix of it, float for float)
        self.traj_rtg = []
        for tr in self.trajectories:
            rew = tr["rewards"]
            cs = np.zeros_like(rew)
            cs[-1] = rew[-1]
            for j in reversed(range(rew.shape[0] - 1)):
                cs[j] = rew[j] + cs[j + 1]
            self.traj_rtg.append(cs)
        torch.set_num_threads(2)   # four runs share a sandbox's CPUs; small CPU tensor ops only
        self.p_sample = traj_lens / traj_lens.sum()
        self.num_trajectories = len(self.trajectories)

        self.dt = QTDecisionTransformer(state_dim, action_dim, 256, 4, 4, 0.1, self.max_ep_len, scale).to(device)
        self.critic = QTCritic(state_dim, action_dim, 256).to(device)
        self.ema_model = deepcopy(self.dt)
        self.critic_target = deepcopy(self.critic)
        self.actor_optimizer = torch.optim.Adam(self.dt.parameters(), lr=3e-4, weight_decay=1e-4)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        self.actor_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.actor_optimizer, T_max=500, eta_min=0.0)
        self.critic_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.critic_optimizer, T_max=500, eta_min=0.0)
        self.actor = QTPolicy(self.dt, self.critic_target, self.state_mean, self.state_std, targets,
                              scale, self.K, max_action).to(device)

    # experiment.get_batch
    def get_batch(self):
        K, sd, ad = self.K, self.state_dim, self.action_dim
        batch_inds = np.random.choice(np.arange(self.num_trajectories), size=self.batch_size,
                                      replace=True, p=self.p_sample)
        s, a, r, d, rtg, timesteps, mask = [], [], [], [], [], [], []
        for i in range(self.batch_size):
            traj = self.trajectories[int(batch_inds[i])]
            si = random.randint(0, traj["rewards"].shape[0] - 1)
            s.append(traj["observations"][si:si + K].reshape(1, -1, sd))
            a.append(traj["actions"][si:si + K].reshape(1, -1, ad))
            d.append(traj["terminals"][si:si + K].reshape(1, -1, 1))
            timesteps.append(np.arange(si, si + s[-1].shape[1]).reshape(1, -1))
            timesteps[-1][timesteps[-1] >= self.max_ep_len] = self.max_ep_len - 1
            r.append(traj["rewards"][si:si + K].reshape(1, -1, 1))
            cs = self.traj_rtg[int(batch_inds[i])][si:]
            rtg.append(cs[:s[-1].shape[1] + 1].reshape(1, -1, 1))
            if rtg[-1].shape[1] <= s[-1].shape[1]:
                rtg[-1] = np.concatenate([rtg[-1], np.zeros((1, 1, 1))], axis=1)
            tlen = s[-1].shape[1]
            s[-1] = np.concatenate([np.zeros((1, K - tlen, sd)), s[-1]], axis=1)
            s[-1] = (s[-1] - self.state_mean) / self.state_std
            a[-1] = np.concatenate([np.zeros((1, K - tlen, ad)), a[-1]], axis=1)
            r[-1] = np.concatenate([np.zeros((1, K - tlen, 1)), r[-1]], axis=1)
            d[-1] = np.concatenate([np.ones((1, K - tlen, 1)), d[-1]], axis=1)
            rtg[-1] = np.concatenate([np.zeros((1, K - tlen, 1)), rtg[-1]], axis=1) / self.scale
            timesteps[-1] = np.concatenate([np.zeros((1, K - tlen)), timesteps[-1]], axis=1)
            mask.append(np.concatenate([np.zeros((1, K - tlen)), np.ones((1, tlen))], axis=1))
        dev = self.device
        s = torch.from_numpy(np.concatenate(s, axis=0)).to(dtype=torch.float32, device=dev)
        a = torch.from_numpy(np.concatenate(a, axis=0)).to(dtype=torch.float32, device=dev)
        r = torch.from_numpy(np.concatenate(r, axis=0)).to(dtype=torch.float32, device=dev)
        d = torch.from_numpy(np.concatenate(d, axis=0)).to(dtype=torch.long, device=dev)
        rtg = torch.from_numpy(np.concatenate(rtg, axis=0)).to(dtype=torch.float32, device=dev)
        timesteps = torch.from_numpy(np.concatenate(timesteps, axis=0)).to(dtype=torch.long, device=dev)
        mask = torch.from_numpy(np.concatenate(mask, axis=0)).to(device=dev)
        return s, a, r, a.clone(), d, rtg, timesteps, mask

    def step_ema(self):
        if self.step > self.step_start_ema and self.step % self.update_ema_every == 0:
            for cur, ma in zip(self.dt.parameters(), self.ema_model.parameters()):
                ma.data = ma.data * self.ema_decay + (1 - self.ema_decay) * cur.data

    # ql_trainer.Trainer.train_step (k_rewards, use_discount, no max_q_backup)
    def train_step(self, states, actions, rewards, action_target, dones, rtg, timesteps, attention_mask):
        batch_size, action_dim = states.shape[0], actions.shape[-1]
        state_dim = states.shape[-1]
        device = states.device
        current_q1, current_q2 = self.critic.forward(states, actions)
        T = current_q1.shape[1]
        with torch.no_grad():
            _, next_action = self.ema_model(states, actions, rewards, rtg[:, :-1], timesteps, attention_mask)
            critic_next_states = states[:, -1]
            next_action = next_action[:, -1]
            target_q1, target_q2 = self.critic_target(critic_next_states, next_action)
            target_q = torch.min(target_q1, target_q2)
            not_done = 1 - dones[:, -1]
            rewards[:, -1] = 0.0
            # the release's per-sample list comprehensions, vectorised (same integer exponents)
            Lm = attention_mask.sum(dim=1).detach().cpu().to(torch.float32).unsqueeze(1)   # [B, 1]
            j = torch.arange(T, dtype=torch.float32).unsqueeze(0)                         # [1, T]
            e1 = torch.where(j < Lm, Lm - 1 - j, torch.zeros(()))                         # [L-1..0, 0...]
            e2 = torch.where(j >= T - Lm, j - (T - Lm), torch.zeros(()))                  # [0..., 0..L-1]
            e3 = torch.where(j >= T - Lm, Lm - 1 - (j - (T - Lm)), torch.zeros(()))       # [0..., L-1..0]
            discount = (self.discount ** e1).unsqueeze(-1).to(device)
            k_rewards = torch.cumsum(rewards.flip(dims=[1]) * discount, dim=1).flip(dims=[1])
            discount = (self.discount ** e2).unsqueeze(-1).to(device)
            k_rewards = k_rewards / discount
            discount = (self.discount ** e3).to(device)
            target_q = (k_rewards + (not_done * discount * target_q).unsqueeze(-1)).detach()
        m = attention_mask[:, :-1] > 0
        critic_loss = F.mse_loss(current_q1[:, :-1][m], target_q[:, :-1][m]) \
            + F.mse_loss(current_q2[:, :-1][m], target_q[:, :-1][m])
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if self.grad_norm > 0:
            nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=self.grad_norm, norm_type=2)
        self.critic_optimizer.step()

        state_preds, action_preds = self.dt.forward(states, actions, rewards, rtg[:, :-1], timesteps, attention_mask)
        flat = attention_mask.reshape(-1) > 0
        action_preds_ = action_preds.reshape(-1, action_dim)[flat]
        action_target_ = action_target.reshape(-1, action_dim)[flat]
        state_preds = state_preds[:, :-1]
        state_target = states[:, 1:]
        states_loss = ((state_preds - state_target) ** 2)[attention_mask[:, :-1] > 0].mean()
        bc_loss = F.mse_loss(action_preds_, action_target_) + states_loss
        actor_states = states.reshape(-1, state_dim)[flat]
        q1_new_action, q2_new_action = self.critic(actor_states, action_preds_)
        if np.random.uniform() > 0.5:
            q_loss = - q1_new_action.mean() / q2_new_action.abs().mean().detach()
        else:
            q_loss = - q2_new_action.mean() / q1_new_action.abs().mean().detach()
        actor_loss = self.eta2 * bc_loss + self.eta * q_loss
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        if self.grad_norm > 0:
            nn.utils.clip_grad_norm_(self.dt.parameters(), max_norm=self.grad_norm, norm_type=2)
        self.actor_optimizer.step()
        self.step_ema()
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        self.step += 1
        return critic_loss, bc_loss, q_loss, actor_loss

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        self.total_it += 1
        if self.step >= self.n_updates:
            return {"qt_updates": float(self.step)}
        self.dt.train()
        self.critic.train()
        critic_loss, bc_loss, q_loss, actor_loss = self.train_step(*self.get_batch())
        if self.step % self.num_steps_per_iter == 0:          # end of a 1000-step iteration
            self.actor_lr_scheduler.step()
            self.critic_lr_scheduler.step()
        return {"critic_loss": float(critic_loss.item()), "bc_loss": float(bc_loss.item()),
                "q_loss": float(q_loss.item()), "actor_loss": float(actor_loss.item())}
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 319, "end_line": 416, "content": _QT_ALGORITHM},
]
