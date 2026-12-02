"""`rma` baseline: Rapid Motor Adaptation (Kumar, Fu, Pathak, Malik; RSS 2021,
arXiv:2107.04034), ported onto Humanoid-Gym's PPO.

Two phases inside ONE training budget (paper Sec. III, IV-B; supplementary Alg. 1):

  Phase 1  The environmental factor encoder mu maps the privileged environment
           factors e_t to an 8-d extrinsics vector z_t = mu(e_t); the base policy
           pi(x_t, a_{t-1}, z_t) is trained with PPO jointly with mu. Here e_t is
           the quasi-static randomised simulator state of the newest privileged
           frame that the policy cannot observe: foot friction (1), base mass (1)
           (the push force / torque entries are excluded, see EXTRINSICS_SLICES);
           x_t and a_{t-1} are the newest 47-float proprioceptive frame (it
           already contains a_{t-1}).
  Phase 2  The adaptation module phi predicts z_hat_t from the proprioceptive
           HISTORY; it is trained by supervised regression MSE(z_hat_t, z_t) on
           on-policy rollouts collected WITH z_hat_t (the student acts, Alg. 1 /
           Sec. III-B), the base policy and mu frozen. Adam 5e-4 (Sec. IV-B).
  Deploy   a_t = pi(x_t, phi(history)) -- `self.actor`, exported to MuJoCo.

Budget split: the paper trains phase 1 for 15,000 PPO iterations and phase 2 for
1,000 (Sec. IV-B), i.e. phase 2 = 1000/16000 of the iterations; the same fraction
of this task's iteration budget (told to the algorithm by the harness) is used.

Reference implementation: antonilo/rl_locomotion @ f71db819 (the RMA authors'
RaisimGymTorch lineage): raisimGymTorch/algo/ppo/module.py:183-263 (MLPEncode:
prop_encoder = Linear(e,256) act Linear(256,128) act Linear(128,8) act, policy on
[x_t, z]), :273-329 (StateHistoryEncoder: per-frame Linear(x,32)+act, 1-D convs
over the frames with LeakyReLU, Linear(32*3, z)+act), algo/ppo/dagger.py:149-219
(DaggerTrainer: Adam over phi only, nn.MSELoss on the latent, 1 epoch, 4 mini-
batches; observe() = deterministic student action), env/envs/dagger_a1/dagger.py.
Deviations, as ported (history length 15 = the fixed evaluation
frame stack instead of k = 50, conv geometry adapted to 15 frames, the reference's
channel/time reshape replaced by a permute, Humanoid-Gym's PPO recipe and actor
width instead of RMA's, the stock privileged critic).
"""

_ACTOR_CRITIC_FILE = "humanoid-gym/humanoid/algo/ppo/actor_critic_custom.py"
_PPO_FILE = "humanoid-gym/humanoid/algo/ppo/ppo_custom.py"

_ACTOR_CRITIC_CONTENT = '''\
class RMAAdaptationModule(nn.Module):
    """phi: proprioceptive history (FRAME_STACK x SINGLE_OBS_DIM) -> z_hat (latent_dim).

    Port of StateHistoryEncoder (rl_locomotion module.py:273-329): every frame is
    embedded to 32-d by Linear+activation, a stack of 1-D convolutions with
    LeakyReLU runs over the time axis, and a Linear+activation maps the flattened
    conv output to the extrinsics. The reference's conv geometry is defined for
    50/20/10 frames; for the 15 frames of this environment the two convs are
    (kernel 5, stride 2): 15 -> 6 and (kernel 4, stride 1): 6 -> 3, keeping the
    reference's 32 x 3 flattened width.
    """

    def __init__(self, activation, embed_dim=32, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(SINGLE_OBS_DIM, embed_dim), activation)
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=5, stride=2), nn.LeakyReLU(),
            nn.Conv1d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=4, stride=1), nn.LeakyReLU(),
            nn.Flatten())
        self.linear_output = nn.Sequential(nn.Linear(embed_dim * 3, latent_dim), activation)

    def forward(self, observations):
        bs = observations.shape[0]
        projection = self.encoder(observations.reshape(bs * FRAME_STACK, SINGLE_OBS_DIM))
        # (bs, T, C) -> (bs, C, T): channels first for Conv1d over the time axis
        output = self.conv_layers(projection.reshape(bs, FRAME_STACK, -1).permute(0, 2, 1))
        return self.linear_output(output)


class RMAStudentPolicy(nn.Module):
    """Deployed RMA policy: a_t = pi(x_t, phi(history)). Exported to MuJoCo as-is."""

    def __init__(self, adaptation_module, base_policy):
        super().__init__()
        self.adaptation_module = adaptation_module
        self.base_policy = base_policy

    def forward(self, observations):
        z_hat = self.adaptation_module(observations)
        x_t = observations[:, -SINGLE_OBS_DIM:]
        return self.base_policy(torch.cat((x_t, z_hat), dim=-1))


class ActorCritic(nn.Module):
    """RMA actor-critic: base policy pi, environment encoder mu, adaptation module phi."""

    # Environment factors e_t: RMA Sec. III-A defines these as the QUASI-STATIC
    # properties that persistently shape the dynamics (mass, centre of mass, motor
    # strength, friction, terrain). This environment randomises exactly two of that
    # kind -- foot friction and base mass, both drawn once per episode -- so e_t is
    # those two.
    # The privileged frame also carries `rand_push_force` / `rand_push_torque`, and
    # they are deliberately NOT here: `_push_robots` overwrites them only every
    # `push_interval_s = 4` s (humanoid_env.py:88-95, legged_robot.py:319-320) while
    # the frame re-reads the latched tensors every step, so for 399 of every 400
    # steps they describe a one-step impulse applied up to 4 s ago. phi sees 0.15 s
    # of history and cannot recover that, which would put an irreducible term in the
    # phase-2 regression target -- the opposite of an environment factor.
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
        print(f"Adaptation module phi: {self.adaptation_module}")
        print(f"Base policy pi: {base_policy}")
        print(f"Critic MLP: {self.critic}")

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # Phase flag, driven by PPO: False = teacher (z = mu(e_t)), True = student (z_hat = phi)
        self.use_student = False
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    def reset(self, dones=None):
        pass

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

    def update_distribution(self, observations, critic_observations=None):
        if self.use_student or critic_observations is None:
            mean = self.actor(observations)
        else:
            mean = self.teacher_mean(observations, critic_observations)
        self.distribution = Normal(mean, mean*0. + self.std)

    def act(self, observations, critic_obs=None, **kwargs):
        self.update_distribution(observations, critic_obs)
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
class PPO:
    """PPO for RMA phase 1 (pi + mu), supervised adaptation-module training in phase 2."""
    actor_critic: ActorCritic

    # Paper (Sec. IV-B): 15,000 PPO iterations for pi + mu, then 1,000 iterations
    # of supervised training for phi -> phase 2 = 1000 / 16000 of the budget.
    PHASE2_FRACTION = 1000.0 / 16000.0
    ADAPTATION_LR = 5e-4          # Sec. IV-B, "learning rate of 5e-4"
    ADAPTATION_EPOCHS = 1         # DaggerTrainer(num_learning_epochs=1)
    # The paper splits a batch of 80,000 samples into 4 mini-batches, i.e. a
    # mini-batch of 20,000. This environment's rollout is 4096 x 60 = 245,760, so
    # reusing the PPO recipe's `num_mini_batches = 4` would train phi on 61,440-
    # sample mini-batches -- the paper's mini-batch SIZE is the spec, not its count,
    # so the count is derived from it (12 here).
    ADAPTATION_MINI_BATCH_SIZE = 20000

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

        # RMA phase schedule. The harness sets num_learning_iterations (the total
        # iteration budget) before the first iteration.
        self.num_learning_iterations = None
        self.iteration = 0
        self.adaptation_optimizer = optim.Adam(self.actor_critic.adaptation_module.parameters(), lr=self.ADAPTATION_LR)
        self.adaptation_loss_fn = nn.MSELoss()
        self._phase2_frozen = False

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
        self.actor_critic.use_student = self.in_phase2()
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act(obs, critic_obs=critic_obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs, obs=obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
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
        """Phase 2: MSE(phi(history), mu(e_t)) on the rollout the student just collected."""
        ac = self.actor_critic
        if not self._phase2_frozen:
            # base policy, environment encoder, critic and action std are frozen
            for module in (ac.actor.base_policy, ac.env_encoder, ac.critic):
                for p in module.parameters():
                    p.requires_grad_(False)
            ac.std.requires_grad_(False)
            self._phase2_frozen = True
            print(f"RMA: phase 2 (adaptation module) starts at iteration {self.iteration}", flush=True)
        total, count = 0.0, 0
        batch_size = self.storage.num_envs * self.storage.num_transitions_per_env
        num_mini_batches = max(1, int(round(batch_size / self.ADAPTATION_MINI_BATCH_SIZE)))
        generator = self.storage.mini_batch_generator(num_mini_batches, self.ADAPTATION_EPOCHS)
        for obs_batch, critic_obs_batch, *_rest in generator:
            with torch.no_grad():
                z_target = ac.env_encoder(ac.extrinsics(critic_obs_batch))
            z_hat = ac.adaptation_module(obs_batch)
            loss = self.adaptation_loss_fn(z_hat, z_target)
            self.adaptation_optimizer.zero_grad()
            loss.backward()
            self.adaptation_optimizer.step()
            total += loss.item()
            count += 1
        self.storage.clear()
        return total / max(count, 1)

    def _update_ppo(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch,
             old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch) in generator:

                self.actor_critic.act(obs_batch, critic_obs=critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(critic_obs_batch, obs=obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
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
