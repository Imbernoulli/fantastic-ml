"""`rma50` baseline: Rapid Motor Adaptation (Kumar, Fu, Pathak, Malik; RSS 2021,
arXiv:2107.04034) with the paper's 50-step adaptation history, ported onto Humanoid-Gym.

Identical to the `rma` arm (same phases, same environment factors e_t = foot friction +
base mass, same encoder mu, base policy pi and privileged critic, same phase-2 regression)
except for the two things a stateless deployment would forbid:

  * the adaptation module phi reads the paper's history: the k = 50 control steps BEFORE
    the current one, z_hat_t = phi(x_{t-50:t-1}, a_{t-51:t-2}) (Sec. III-B; one 47-float
    frame per step, each frame carrying x_j and a_{j-1}), with the paper's 3-layer 1-D CNN
    [32, 32, 8, 4], [32, 32, 5, 1], [32, 32, 5, 1] (Sec. IV-B, p. 5) -- the reference
    StateHistoryEncoder's tsteps == 50 branch -- instead of the 15-frame stack with an
    adapted geometry;
  * the deployed module keeps that 50-frame history in its carry: `initial_state()` = a zero
    [1, 50, 47] buffer, `step(obs_705, carry)` = phi on the buffer, pi on (newest frame,
    z_hat), then the newest frame is appended (oldest dropped). The training rollout keeps
    the same per-env buffer, zeroed at every episode end, exactly as the evaluator resets
    the carry every episode.

Phase 1 PPO uses RMA's own optimisation recipe (permitted for every arm; gamma excepted):
  learning rate 5e-4, constant                 paper Sec. IV-B (p. 5); rl_locomotion
                                               runner.py:161 (the LambdaLR in ppo.py:54-55 is
                                               never stepped by the runner)
  4 mini-batches                               paper Sec. IV-B ("batch size of 80,000 split
                                               into 4 mini-batches"); runner.py:157
  4 epochs, lambda 0.95, in-order mini-batches runner.py:154, 156, 159 (contiguous time
                                               blocks of the time-major rollout)
  clip 0.2, value coef 0.5, entropy 0.0, max grad norm 0.5, clipped value loss
                                               algo/ppo/ppo.py:19-26 defaults (runner does not
                                               override them)
  gamma 0.997 (runner.py:155) -> the task's 0.994.
`RMA_OWN_PPO_RECIPE = False` runs phase 1 on the task's recipe instead (as `rma` does).

Reference implementation: antonilo/rl_locomotion @ f71db819 (the RMA authors' RaisimGymTorch
lineage): raisimGymTorch/algo/ppo/module.py:273-336 (StateHistoryEncoder, tsteps == 50:
Linear(x, 32)+act per frame, Conv1d(32,32,8,4) LeakyReLU, Conv1d(32,32,5,1) LeakyReLU,
Conv1d(32,32,5,1) LeakyReLU, Linear(96, z)+act), env/envs/dagger_a1/Environment.hpp:1154-1164
(observe(): the history is the history_len frames before the current observation, which
is appended separately), env/envs/dagger_a1/cfg.yaml (history_len 50), algo/ppo/dagger.py
(DaggerTrainer), env/envs/rsg_a1_task/runner.py:150-163 + algo/ppo/ppo.py (phase-1 PPO).

Deviations:
  (1) Inherited from `rma`, unchanged: e_t = (friction, mass) only; the reference's
      channel/time `reshape` of the per-frame embeddings replaced by a permute; base policy
      width = the task's [512, 256, 128] instead of RMA's 3 x 128; the stock privileged
      critic; phase 2 = the paper's 1000/16000 share of the budget, Adam 5e-4, mini-batches
      of 20,000, 1 epoch, shuffled.
  (2) History at an episode start: zeros (Humanoid-Gym's own convention for its frame
      stack, and the only initial carry that does not depend on the first observation).
      The reference pre-fills the history by simulating ~100 standstill steps at reset
      (Environment.hpp:842-870).
  (3) phi runs every control step (as in the reference's training and evaluation code);
      the paper's real-robot deployment ran phi asynchronously at 10 Hz.
"""

_ACTOR_CRITIC_FILE = "humanoid-gym/humanoid/algo/ppo/actor_critic_custom.py"
_PPO_FILE = "humanoid-gym/humanoid/algo/ppo/ppo_custom.py"

_ACTOR_CRITIC_CONTENT = '''\
from typing import List, Tuple

RMA_HISTORY_LEN = 50     # k = 50 (paper Sec. III-B; rl_locomotion dagger_a1/cfg.yaml history_len)


class RMAAdaptationModule(nn.Module):
    """phi: the 50 frames before the current step ([B, 50, 47], oldest first) -> z_hat.

    Port of StateHistoryEncoder, tsteps == 50 (rl_locomotion module.py:291-301; paper
    Sec. IV-B): each frame is embedded to 32-d by Linear+activation, three 1-D convolutions
    [32, 32, 8, 4], [32, 32, 5, 1], [32, 32, 5, 1] with LeakyReLU run over time (50 -> 11
    -> 7 -> 3), and Linear+activation maps the flattened 32 x 3 output to the extrinsics.
    """

    def __init__(self, activation, embed_dim=32, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(SINGLE_OBS_DIM, embed_dim), activation)
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=8, stride=4), nn.LeakyReLU(),
            nn.Conv1d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=5, stride=1), nn.LeakyReLU(),
            nn.Conv1d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=5, stride=1), nn.LeakyReLU(),
            nn.Flatten())
        self.linear_output = nn.Sequential(nn.Linear(embed_dim * 3, latent_dim), activation)

    def forward(self, history):
        bs = history.shape[0]
        projection = self.encoder(history.reshape(bs * RMA_HISTORY_LEN, SINGLE_OBS_DIM))
        # (bs, T, C) -> (bs, C, T): channels first for Conv1d over the time axis
        output = self.conv_layers(projection.reshape(bs, RMA_HISTORY_LEN, -1).permute(0, 2, 1))
        return self.linear_output(output)


class RMAStudentPolicy(nn.Module):
    """Deployed RMA policy (stateful): a_t = pi(x_t, phi(previous 50 frames)).
    carry = [history [1, 50, 47]], oldest frame first."""

    def __init__(self, adaptation_module, base_policy):
        super().__init__()
        self.adaptation_module = adaptation_module
        self.base_policy = base_policy

    def initial_state(self) -> List[torch.Tensor]:
        p = self.base_policy[0].weight
        return [torch.zeros(1, RMA_HISTORY_LEN, SINGLE_OBS_DIM, device=p.device, dtype=p.dtype)]

    def policy(self, x_t, history):
        z_hat = self.adaptation_module(history)
        return self.base_policy(torch.cat((x_t, z_hat), dim=-1))

    def step(self, observations: torch.Tensor, carry: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x_t = observations[:, -SINGLE_OBS_DIM:]
        action = self.policy(x_t, carry[0])
        history = torch.cat((carry[0][:, 1:], x_t.unsqueeze(1)), dim=1)
        return action, [history]

    def forward(self, observations):
        """First step of an episode (zero history), for any batch size."""
        history = torch.zeros(observations.shape[0], RMA_HISTORY_LEN, SINGLE_OBS_DIM,
                              device=observations.device, dtype=observations.dtype)
        return self.policy(observations[:, -SINGLE_OBS_DIM:], history)


class ActorCritic(nn.Module):
    """RMA actor-critic: base policy pi, environment encoder mu, adaptation module phi
    over the 50-step history, which the rollout keeps per env (zeroed at episode ends)."""

    # Environment factors e_t: foot friction and base mass (see the `rma` arm).
    EXTRINSICS_SLICES = (PRIV_FRICTION, PRIV_MASS)
    LATENT_DIM = 8

    def __init__(self,  num_actor_obs,
                        num_critic_obs,
                        num_actions,
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        init_noise_std=1.0,
                        activation = nn.ELU(),
                        **kwargs):
        if kwargs:
            print("ActorCritic.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))
        super(ActorCritic, self).__init__()
        assert num_actor_obs == FRAME_STACK * SINGLE_OBS_DIM
        assert num_critic_obs == PRIV_FRAME_STACK * SINGLE_PRIV_DIM

        self.extrinsics_dim = sum(s.stop - s.start for s in self.EXTRINSICS_SLICES)  # 2

        # mu: environmental factor encoder, 3-layer MLP (256, 128) -> z (8) [Sec. IV-B]
        self.env_encoder = nn.Sequential(
            nn.Linear(self.extrinsics_dim, 256), activation,
            nn.Linear(256, 128), activation,
            nn.Linear(128, self.LATENT_DIM), activation)

        # pi: base policy on (x_t, a_{t-1}, z_t); the newest frame carries a_{t-1}
        mlp_input_dim_a = SINGLE_OBS_DIM + self.LATENT_DIM
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                actor_layers.append(activation)
        base_policy = nn.Sequential(*actor_layers)

        # phi: adaptation module; the deployed policy is pi o phi
        self.adaptation_module = RMAAdaptationModule(activation, latent_dim=self.LATENT_DIM)
        self.actor = RMAStudentPolicy(self.adaptation_module, base_policy)

        # Value function: Humanoid-Gym's privileged critic (unchanged)
        mlp_input_dim_c = num_critic_obs
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for l in range(len(critic_hidden_dims)):
            if l == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], critic_hidden_dims[l + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        print(f"Env encoder mu: {self.env_encoder}")
        print(f"Adaptation module phi (50 steps): {self.adaptation_module}")
        print(f"Base policy pi: {base_policy}")
        print(f"Critic MLP: {self.critic}")

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # Phase flag, driven by PPO: False = teacher (z = mu(e_t)), True = student (z_hat = phi)
        self.use_student = False
        # rollout-time history [num_envs, 50, 47] (the frames before the current step);
        # not part of the state dict
        self.history = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    # -- rollout-time history --
    def rollout_history(self, num_envs, device):
        if self.history is None:
            self.history = torch.zeros(num_envs, RMA_HISTORY_LEN, SINGLE_OBS_DIM, device=device)
        return self.history

    def push_history(self, frame):
        self.history = torch.cat((self.history[:, 1:], frame.unsqueeze(1)), dim=1)

    def reset(self, dones=None):
        if self.history is None:
            return
        if dones is None:
            self.history = None
        else:
            self.history[dones.bool()] = 0.0

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def extrinsics(self, critic_observations):
        newest = critic_observations[:, -SINGLE_PRIV_DIM:]
        return torch.cat([newest[:, s] for s in self.EXTRINSICS_SLICES], dim=-1)

    def teacher_mean(self, observations, critic_observations):
        z = self.env_encoder(self.extrinsics(critic_observations))
        x_t = observations[:, -SINGLE_OBS_DIM:]
        return self.actor.base_policy(torch.cat((x_t, z), dim=-1))

    def update_distribution(self, observations, critic_observations=None, history=None):
        if self.use_student or critic_observations is None:
            if history is None:
                mean = self.actor(observations)
            else:
                mean = self.actor.policy(observations[:, -SINGLE_OBS_DIM:], history)
        else:
            mean = self.teacher_mean(observations, critic_observations)
        self.distribution = Normal(mean, mean*0. + self.std)

    def act(self, observations, critic_obs=None, history=None, **kwargs):
        self.update_distribution(observations, critic_obs, history)
        if self.use_student:
            # Phase 2 collects on-policy data with the deterministic student action
            # (DaggerTrainer.observe -> get_student_action, no exploration noise).
            return self.distribution.mean
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value
'''

_PPO_CONTENT = '''\
from .actor_critic_custom import RMA_HISTORY_LEN, SINGLE_OBS_DIM

# Phase-1 PPO: RMA's own recipe (paper Sec. IV-B; rl_locomotion rsg_a1_task/runner.py:150-163
# and algo/ppo/ppo.py defaults). False = the task's recipe, as in the `rma` arm.
RMA_OWN_PPO_RECIPE = True
RMA_PPO_LEARNING_RATE = 5e-4      # constant
RMA_PPO_EPOCHS = 4
RMA_PPO_MINI_BATCHES = 4          # in order (contiguous blocks of the time-major rollout)
RMA_PPO_LAM = 0.95
RMA_PPO_CLIP = 0.2
RMA_PPO_VALUE_COEF = 0.5
RMA_PPO_ENTROPY_COEF = 0.0
RMA_PPO_MAX_GRAD_NORM = 0.5


class PPO:
    """PPO for RMA phase 1 (pi + mu), supervised adaptation-module training in phase 2,
    with the 50-step history kept per env during the rollout."""
    actor_critic: ActorCritic

    # Paper (Sec. IV-B): 15,000 PPO iterations for pi + mu, then 1,000 iterations
    # of supervised training for phi -> phase 2 = 1000 / 16000 of the budget.
    PHASE2_FRACTION = 1000.0 / 16000.0
    ADAPTATION_LR = 5e-4          # Sec. IV-B, "learning rate of 5e-4"
    ADAPTATION_EPOCHS = 1         # DaggerTrainer(num_learning_epochs=1)
    ADAPTATION_MINI_BATCH_SIZE = 20000   # the paper's 80,000 / 4 (see the `rma` arm)

    def __init__(self,
                 actor_critic,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 entropy_coef=0.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 ):

        self.device = device
        if RMA_OWN_PPO_RECIPE:
            schedule, learning_rate = "fixed", RMA_PPO_LEARNING_RATE
            num_learning_epochs, num_mini_batches = RMA_PPO_EPOCHS, RMA_PPO_MINI_BATCHES
            lam, clip_param = RMA_PPO_LAM, RMA_PPO_CLIP
            value_loss_coef, entropy_coef, max_grad_norm = RMA_PPO_VALUE_COEF, RMA_PPO_ENTROPY_COEF, RMA_PPO_MAX_GRAD_NORM
            use_clipped_value_loss = True
        self.in_order_mini_batches = RMA_OWN_PPO_RECIPE

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        print(f"RMA-50 phase-1 PPO: lr {learning_rate} ({schedule}), {num_learning_epochs} epochs x {num_mini_batches} "
              f"mini-batches ({'in order' if self.in_order_mini_batches else 'shuffled'}), lambda {lam}, value coef "
              f"{value_loss_coef}, entropy {entropy_coef}, grad norm {max_grad_norm}, gamma {gamma}")

        # RMA phase schedule. The harness sets num_learning_iterations (the total
        # iteration budget) before the first iteration.
        self.num_learning_iterations = None
        self.iteration = 0
        self.adaptation_optimizer = optim.Adam(self.actor_critic.adaptation_module.parameters(), lr=self.ADAPTATION_LR)
        self.adaptation_loss_fn = nn.MSELoss()
        self._phase2_frozen = False
        # phase-2 rollout buffer of the histories phi saw, [T, E, 50, 47] (allocated in phase 2)
        self.history_buffer = None

    def _phase1_iterations(self):
        total = self.num_learning_iterations or 3001
        return total - max(1, int(round(total * self.PHASE2_FRACTION)))

    def in_phase2(self):
        return self.iteration >= self._phase1_iterations()

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device)

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs):
        ac = self.actor_critic
        phase2 = self.in_phase2()
        ac.use_student = phase2
        history = ac.rollout_history(obs.shape[0], obs.device)     # the 50 frames before this step
        if phase2:
            if self.history_buffer is None:
                self.history_buffer = torch.zeros(self.storage.num_transitions_per_env, *history.shape, device=self.device)
            self.history_buffer[self.storage.step].copy_(history)
        # Compute the actions and values
        self.transition.actions = ac.act(obs, critic_obs=critic_obs, history=history).detach()
        self.transition.values = ac.evaluate(critic_obs, obs=obs).detach()
        self.transition.actions_log_prob = ac.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = ac.action_mean.detach()
        self.transition.action_sigma = ac.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        ac.push_history(obs[:, -SINGLE_OBS_DIM:])
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Bootstrapping on time outs
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs, last_obs=None):
        last_values = self.actor_critic.evaluate(last_critic_obs, obs=last_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self):
        if self.in_phase2():
            loss = self._update_adaptation_module()
            self.iteration += 1
            return loss, 0.0
        result = self._update_ppo()
        self.iteration += 1
        return result

    def _update_adaptation_module(self):
        """Phase 2: MSE(phi(previous 50 frames), mu(e_t)) on the rollout the student just collected."""
        ac = self.actor_critic
        if not self._phase2_frozen:
            # base policy, environment encoder, critic and action std are frozen
            for module in (ac.actor.base_policy, ac.env_encoder, ac.critic):
                for p in module.parameters():
                    p.requires_grad_(False)
            ac.std.requires_grad_(False)
            self._phase2_frozen = True
            print(f"RMA-50: phase 2 (adaptation module) starts at iteration {self.iteration}", flush=True)
        total, count = 0.0, 0
        batch_size = self.storage.num_envs * self.storage.num_transitions_per_env
        num_mini_batches = max(1, int(round(batch_size / self.ADAPTATION_MINI_BATCH_SIZE)))
        mini_batch_size = batch_size // num_mini_batches
        histories = self.history_buffer.flatten(0, 1)
        critic_observations = self.storage.privileged_observations.flatten(0, 1)
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)
        for epoch in range(self.ADAPTATION_EPOCHS):
            for i in range(num_mini_batches):
                batch_idx = indices[i * mini_batch_size:(i + 1) * mini_batch_size]
                with torch.no_grad():
                    z_target = ac.env_encoder(ac.extrinsics(critic_observations[batch_idx]))
                z_hat = ac.adaptation_module(histories[batch_idx])
                loss = self.adaptation_loss_fn(z_hat, z_target)
                self.adaptation_optimizer.zero_grad()
                loss.backward()
                self.adaptation_optimizer.step()
                total += loss.item()
                count += 1
        self.storage.clear()
        return total / max(count, 1)

    def _in_order_mini_batch_generator(self, num_mini_batches, num_epochs):
        """rl_locomotion storage.mini_batch_generator_inorder: contiguous blocks of the
        time-major flattened rollout, the same blocks in every epoch."""
        s = self.storage
        batch_size = s.num_envs * s.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        flat = [s.observations.flatten(0, 1), s.privileged_observations.flatten(0, 1), s.actions.flatten(0, 1),
                s.values.flatten(0, 1), s.advantages.flatten(0, 1), s.returns.flatten(0, 1),
                s.actions_log_prob.flatten(0, 1), s.mu.flatten(0, 1), s.sigma.flatten(0, 1)]
        for epoch in range(num_epochs):
            for i in range(num_mini_batches):
                sl = slice(i * mini_batch_size, (i + 1) * mini_batch_size)
                yield tuple(t[sl] for t in flat) + ((None, None), None)

    def _update_ppo(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0

        if self.in_order_mini_batches:
            generator = self._in_order_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch,
             old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch) in generator:

                self.actor_critic.act(obs_batch, critic_obs=critic_obs_batch)
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(critic_obs_batch, obs=obs_batch)
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy

                # KL
                if self.desired_kl != None and self.schedule == 'adaptive':
                    with torch.inference_mode():
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        kl_mean = torch.mean(kl)

                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                        for param_group in self.optimizer.param_groups:
                            param_group['lr'] = self.learning_rate


                # Surrogate loss
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
                surrogate = -torch.squeeze(advantages_batch) * ratio
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                                1.0 + self.clip_param)
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                    self.clip_param)
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss
'''

OPS = [
    {
        "op": "replace",
        "file": _ACTOR_CRITIC_FILE,
        "start_line": 73,
        "end_line": 165,
        "content": _ACTOR_CRITIC_CONTENT,
    },
    {
        "op": "replace",
        "file": _PPO_FILE,
        "start_line": 50,
        "end_line": 196,
        "content": _PPO_CONTENT,
    },
]
