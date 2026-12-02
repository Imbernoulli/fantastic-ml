"""`dreamwaq` baseline: DreamWaQ (Nahrendra, Yu, Myung; ICRA 2023, arXiv:2301.10602)
ported onto Humanoid-Gym's PPO.

Method (paper Sec. II): an asymmetric actor-critic whose policy pi(a_t | o_t, v_t,
z_t) receives the current proprioceptive observation, an estimated body velocity
v_t and a latent context z_t; both estimates come from the context-aided
estimator network (CENet, Sec. II-C): one encoder over the proprioceptive history
o^H_t, a velocity head and a beta-VAE latent whose decoder reconstructs o_{t+1}.
CENet is trained synchronously with the policy on the same rollouts with the
hybrid loss L_CE = MSE(v_hat, v) + MSE(o_hat_{t+1}, o_{t+1}) + beta KL (Eq. 5-7,
Adam 1e-3, Sec. III-B); the critic sees the privileged state (Sec. II-B.2).
Adaptive bootstrapping (AdaBoot, Eq. 8): the policy is fed the ESTIMATED velocity
with probability p_boot = 1 - tanh(CV(episodic returns)), else the true one.

Here o^H_t is the environment's fixed 15-frame stack (the paper uses H = 5 at
50 Hz; this is 15 at 100 Hz, 0.15 s vs 0.1 s), o_{t+1} is the next 47-float
frame, v_t the privileged base linear velocity (scaled x2 as the simulator emits
it) and the 16-d z is the paper's latent context. Deployment uses the mean of z.

Reference: no official code was released (only the project site). Port target =
the paper's equations, with layer widths and the beta schedule taken from the
independent implementation curieuxjy/go2_dreamwaq @ 8f287e41
(dreamwaq/rsl_rl/rsl_rl/vae/cenet.py: encoder 128-64 -> 3 + 2x16, decoder
64-128-48, MSE + MSE + beta*KL(sum over latent dims), beta 1.0 -> 4.0 by x1.01
per iteration, CENet updated before the PPO update on the same rollout;
runners/on_policy_runner.py:520-630: actor input = cat(obs, vel_input,
context_vec) with the sampled z, AdaBoot on the velocity input). Deviations in
this docstring.
"""

_ACTOR_CRITIC_FILE = "humanoid-gym/humanoid/algo/ppo/actor_critic_custom.py"
_PPO_FILE = "humanoid-gym/humanoid/algo/ppo/ppo_custom.py"
_ROLLOUT_STORAGE_FILE = "humanoid-gym/humanoid/algo/ppo/rollout_storage_custom.py"

_ACTOR_CRITIC_CONTENT = '''\
class CENet(nn.Module):
    """Context-aided estimator network (DreamWaQ Sec. II-C, Fig. 2).

    One encoder over the proprioceptive history o^H_t outputs the body-velocity
    estimate v_hat_t (3) and the parameters (mu, log-var) of the 16-d latent
    context z_t; a decoder reconstructs the NEXT single-frame observation o_{t+1}
    from (v_hat_t, z_t). beta-VAE loss: MSE(v_hat, v) + MSE(o_hat_{t+1}, o_{t+1})
    + beta * KL(q(z|o^H) || N(0, I)). Layer widths follow the reference port
    (curieuxjy/go2_dreamwaq cenet.py: encoder 128-64, decoder 64-128-48)."""

    VEL_DIM = 3
    LATENT_DIM = 16

    def __init__(self, obs_history_dim, next_obs_dim, hidden_dim1=128, hidden_dim2=64, hidden_dim3=48):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_history_dim, hidden_dim1), nn.ELU(),
            nn.Linear(hidden_dim1, hidden_dim2), nn.ELU(),
            nn.Linear(hidden_dim2, self.VEL_DIM + 2 * self.LATENT_DIM))
        self.decoder = nn.Sequential(
            nn.Linear(self.VEL_DIM + self.LATENT_DIM, hidden_dim2), nn.ELU(),
            nn.Linear(hidden_dim2, hidden_dim1), nn.ELU(),
            nn.Linear(hidden_dim1, hidden_dim3), nn.ELU(),
            nn.Linear(hidden_dim3, next_obs_dim))

    def encode(self, obs_history):
        h = self.encoder(obs_history)
        vel = h[:, :self.VEL_DIM]
        mu = h[:, self.VEL_DIM:self.VEL_DIM + self.LATENT_DIM]
        logvar = h[:, self.VEL_DIM + self.LATENT_DIM:]
        return vel, mu, logvar

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, obs_history):
        vel, mu, logvar = self.encode(obs_history)
        z = self.reparameterize(mu, logvar)
        return self.decoder(torch.cat((vel, z), dim=-1)), vel, mu, logvar, z


class DreamWaQPolicy(nn.Module):
    """Deployed policy: CENet encoder (v_hat, mean of z) + pi(o_t, v_hat, z). Exported to MuJoCo."""

    def __init__(self, encoder, policy):
        super().__init__()
        self.encoder = encoder
        self.policy = policy

    def forward(self, observations):
        h = self.encoder(observations)
        vel = h[:, :CENet.VEL_DIM]
        mu = h[:, CENet.VEL_DIM:CENet.VEL_DIM + CENet.LATENT_DIM]
        o_t = observations[:, -SINGLE_OBS_DIM:]
        return self.policy(torch.cat((o_t, vel, mu), dim=-1))


class ActorCritic(nn.Module):
    """DreamWaQ: pi(o_t, v_hat_t, z_t) with CENet estimates; privileged critic."""

    LATENT_INPUT_DIM = CENet.VEL_DIM + CENet.LATENT_DIM  # 19 floats appended to o_t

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

        self.cenet = CENet(num_actor_obs, SINGLE_OBS_DIM)

        # Policy on (o_t, v_hat_t, z_t): the newest frame plus the estimates
        mlp_input_dim_a = SINGLE_OBS_DIM + self.LATENT_INPUT_DIM
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                actor_layers.append(activation)
        policy = nn.Sequential(*actor_layers)
        self.actor = DreamWaQPolicy(self.cenet.encoder, policy)

        # Value function: privileged critic (DreamWaQ Sec. II-B.2, asymmetric)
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

        print(f"CENet encoder: {self.cenet.encoder}")
        print(f"CENet decoder: {self.cenet.decoder}")
        print(f"Policy MLP: {policy}")
        print(f"Critic MLP: {self.critic}")

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        self.last_latent = None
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

    def estimate(self, observations):
        """Rollout-time estimate (no grad): v_hat and a SAMPLE of z (training uses the
        stochastic latent; deployment uses its mean)."""
        with torch.no_grad():
            vel, mu, logvar = self.cenet.encode(observations)
            z = self.cenet.reparameterize(mu, logvar)
        return vel, z

    def update_distribution(self, observations, latent):
        o_t = observations[:, -SINGLE_OBS_DIM:]
        mean = self.actor.policy(torch.cat((o_t, latent), dim=-1))
        self.distribution = Normal(mean, mean*0. + self.std)

    def act(self, observations, latent=None, **kwargs):
        if latent is None:
            vel, z = self.estimate(observations)
            latent = torch.cat((vel, z), dim=-1)
        self.last_latent = latent
        self.update_distribution(observations, latent)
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
import math as _math
import random as _random
from .actor_critic_custom import SINGLE_OBS_DIM, SINGLE_PRIV_DIM, PRIV_LIN_VEL


class PPO:
    """PPO with DreamWaQ's CENet trained synchronously on the same rollouts (Sec. II-C, III-B)
    and adaptive bootstrapping (AdaBoot, Eq. 8) of the velocity input."""
    actor_critic: ActorCritic

    CENET_LR = 1e-3        # "Adam optimizer with a learning rate of 1e-3" (Sec. III-B)
    BETA_INIT = 1.0        # beta-VAE weight; the reference port anneals 1.0 -> 4.0 by x1.01 per iteration
    BETA_LIMIT = 4.0
    BETA_GROWTH = 1.01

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

        # CENet: its own optimizer, its own loss (Eq. 5-7)
        self.cenet_optimizer = optim.Adam(self.actor_critic.cenet.parameters(), lr=self.CENET_LR)
        self.beta = self.BETA_INIT
        # AdaBoot (Eq. 8): p_boot = 1 - tanh(CV(episodic returns)); with probability
        # p_boot the policy is fed the ESTIMATED velocity, otherwise the true one.
        # No episode has finished before the first rollout -> true velocity.
        self.boot_prob = 0.0
        self._cur_return = None
        self._episode_returns = []
        self.num_learning_iterations = None

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device,
                                      latent_dim=self.actor_critic.LATENT_INPUT_DIM, vel_dim=3, next_obs_dim=SINGLE_OBS_DIM)

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    @staticmethod
    def _true_vel(critic_obs):
        return critic_obs[:, -SINGLE_PRIV_DIM:][:, PRIV_LIN_VEL]

    def act(self, obs, critic_obs):
        ac = self.actor_critic
        # The observation arriving now is the successor of the transition stored last.
        self.storage.set_next_observation(obs[:, -SINGLE_OBS_DIM:], self._true_vel(critic_obs))
        vel_hat, z = ac.estimate(obs)
        true_vel = self._true_vel(critic_obs)
        vel_input = vel_hat if _random.random() < self.boot_prob else true_vel
        latent = torch.cat((vel_input, z), dim=-1)
        # Compute the actions and values
        self.transition.actions = ac.act(obs, latent=latent).detach()
        self.transition.values = ac.evaluate(critic_obs, obs=obs).detach()
        self.transition.actions_log_prob = ac.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = ac.action_mean.detach()
        self.transition.action_sigma = ac.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        self.transition.latent = latent
        self.transition.vel_target = true_vel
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

        # AdaBoot bookkeeping: episodic returns of the episodes that finish in this rollout
        if self._cur_return is None:
            self._cur_return = torch.zeros_like(rewards)
        self._cur_return += rewards
        done_ids = (dones > 0).nonzero(as_tuple=False)
        if done_ids.numel() > 0:
            self._episode_returns.extend(self._cur_return[done_ids[:, 0]].tolist())
            self._cur_return[done_ids[:, 0]] = 0

    def compute_returns(self, last_critic_obs, last_obs=None):
        if last_obs is not None:
            self.storage.set_next_observation(last_obs[:, -SINGLE_OBS_DIM:], self._true_vel(last_critic_obs))
        last_values = self.actor_critic.evaluate(last_critic_obs, obs=last_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def _update_boot_prob(self):
        if len(self._episode_returns) >= 2:
            r = torch.tensor(self._episode_returns)
            cv = (r.std() / (r.mean().abs() + 1e-8)).item()
            self.boot_prob = 1.0 - _math.tanh(cv)
        self._episode_returns = []

    def _update_cenet(self):
        """L_CE = MSE(v_hat, v) + MSE(o_hat_{t+1}, o_{t+1}) + beta * KL  (Eq. 5-7)."""
        cenet = self.actor_critic.cenet
        total, count = 0.0, 0
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for obs_batch, *_rest, extras in generator:
            recon, vel_hat, mu, logvar, z = cenet(obs_batch)
            valid = extras["next_valid"]
            vel_loss = (vel_hat - extras["vel_target"]).pow(2).mean()
            recon_loss = ((recon - extras["next_obs"]).pow(2).mean(dim=-1, keepdim=True) * valid).sum() / valid.sum().clamp(min=1.0)
            kl_loss = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(dim=1).mean()
            loss = vel_loss + recon_loss + self.beta * kl_loss
            self.cenet_optimizer.zero_grad()
            loss.backward()
            self.cenet_optimizer.step()
            total += loss.item()
            count += 1
        self.beta = min(self.beta * self.BETA_GROWTH, self.BETA_LIMIT)
        return total / max(count, 1)

    def update(self):
        self._update_boot_prob()
        # CENet first, then the policy, on the same rollout (synchronous training)
        self._update_cenet()

        mean_value_loss = 0
        mean_surrogate_loss = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch,
             old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch, extras) in generator:

                # the policy is evaluated on the SAME (v, z) inputs it acted with
                self.actor_critic.act(obs_batch, latent=extras["latent"], masks=masks_batch, hidden_states=hid_states_batch[0])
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

_ROLLOUT_STORAGE_CONTENT = '''\
class RolloutStorage:
    """Stock rollout storage plus the targets an observation-history estimator needs:
    the rollout-time estimate fed to the policy (`latent`), the privileged body
    velocity at t (`vel_target`), the successor single-frame observation and body
    velocity (`next_observations`, `next_vels`), and a validity mask that is 0 where
    the transition ended an episode (its successor is a post-reset state)."""

    class Transition:
        def __init__(self):
            self.observations = None
            self.critic_observations = None
            self.actions = None
            self.rewards = None
            self.dones = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None
            self.hidden_states = None
            self.latent = None
            self.vel_target = None

        def clear(self):
            self.__init__()

    def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape, actions_shape, device='cpu',
                 latent_dim=0, vel_dim=3, next_obs_dim=47):

        self.device = device

        self.obs_shape = obs_shape
        self.privileged_obs_shape = privileged_obs_shape
        self.actions_shape = actions_shape

        # Core
        self.observations = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=self.device)
        if privileged_obs_shape[0] is not None:
            self.privileged_observations = torch.zeros(num_transitions_per_env, num_envs, *privileged_obs_shape, device=self.device)
        else:
            self.privileged_observations = None
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()

        # For PPO
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)

        # Estimator targets
        self.latents = torch.zeros(num_transitions_per_env, num_envs, latent_dim, device=self.device) if latent_dim > 0 else None
        self.vel_targets = torch.zeros(num_transitions_per_env, num_envs, vel_dim, device=self.device)
        self.next_observations = torch.zeros(num_transitions_per_env, num_envs, next_obs_dim, device=self.device)
        self.next_vels = torch.zeros(num_transitions_per_env, num_envs, vel_dim, device=self.device)
        self.next_valid = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.next_pending = False

        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs

        # rnn
        self.saved_hidden_states_a = None
        self.saved_hidden_states_c = None

        self.step = 0

    def add_transitions(self, transition: Transition):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        self.observations[self.step].copy_(transition.observations)
        if self.privileged_observations is not None: self.privileged_observations[self.step].copy_(transition.critic_observations)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)
        if self.latents is not None and transition.latent is not None:
            self.latents[self.step].copy_(transition.latent)
        if transition.vel_target is not None:
            self.vel_targets[self.step].copy_(transition.vel_target)
        self.next_valid[self.step].copy_(1.0 - transition.dones.view(-1, 1).float())
        self._save_hidden_states(transition.hidden_states)
        self.step += 1
        self.next_pending = True

    def set_next_observation(self, next_obs_frame, next_vel=None):
        """Record the successor of the most recently added transition. Called from
        the following act() and, for the rollout's last step, from compute_returns()."""
        if not self.next_pending or self.step == 0:
            return
        self.next_observations[self.step - 1].copy_(next_obs_frame)
        if next_vel is not None:
            self.next_vels[self.step - 1].copy_(next_vel)
        self.next_pending = False

    def _save_hidden_states(self, hidden_states):
        if hidden_states is None or hidden_states==(None, None):
            return
        # make a tuple out of GRU hidden state to match the LSTM format
        hid_a = hidden_states[0] if isinstance(hidden_states[0], tuple) else (hidden_states[0],)
        hid_c = hidden_states[1] if isinstance(hidden_states[1], tuple) else (hidden_states[1],)

        # initialize if needed
        if self.saved_hidden_states_a is None:
            self.saved_hidden_states_a = [torch.zeros(self.observations.shape[0], *hid_a[i].shape, device=self.device) for i in range(len(hid_a))]
            self.saved_hidden_states_c = [torch.zeros(self.observations.shape[0], *hid_c[i].shape, device=self.device) for i in range(len(hid_c))]
        # copy the states
        for i in range(len(hid_a)):
            self.saved_hidden_states_a[i][self.step].copy_(hid_a[i])
            self.saved_hidden_states_c[i][self.step].copy_(hid_c[i])


    def clear(self):
        self.step = 0
        self.next_pending = False

    def compute_returns(self, last_values, gamma, lam):
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]

        # Compute and normalize the advantages
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def get_statistics(self):
        done = self.dones
        done[-1] = 1
        flat_dones = done.permute(1, 0, 2).reshape(-1, 1)
        done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero(as_tuple=False)[:, 0]))
        trajectory_lengths = (done_indices[1:] - done_indices[:-1])
        return trajectory_lengths.float().mean(), self.rewards.mean()

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        """Stock 11-tuple plus a 12th element: a dict of estimator-target batches."""
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches*mini_batch_size, requires_grad=False, device=self.device)

        observations = self.observations.flatten(0, 1)
        if self.privileged_observations is not None:
            critic_observations = self.privileged_observations.flatten(0, 1)
        else:
            critic_observations = observations

        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)
        latents = self.latents.flatten(0, 1) if self.latents is not None else None
        vel_targets = self.vel_targets.flatten(0, 1)
        next_observations = self.next_observations.flatten(0, 1)
        next_vels = self.next_vels.flatten(0, 1)
        next_valid = self.next_valid.flatten(0, 1)

        for epoch in range(num_epochs):
            for i in range(num_mini_batches):

                start = i*mini_batch_size
                end = (i+1)*mini_batch_size
                batch_idx = indices[start:end]

                obs_batch = observations[batch_idx]
                critic_observations_batch = critic_observations[batch_idx]
                actions_batch = actions[batch_idx]
                target_values_batch = values[batch_idx]
                returns_batch = returns[batch_idx]
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]
                advantages_batch = advantages[batch_idx]
                old_mu_batch = old_mu[batch_idx]
                old_sigma_batch = old_sigma[batch_idx]
                extras = {
                    "latent": latents[batch_idx] if latents is not None else None,
                    "vel_target": vel_targets[batch_idx],
                    "next_obs": next_observations[batch_idx],
                    "next_vel": next_vels[batch_idx],
                    "next_valid": next_valid[batch_idx],
                }
                yield (obs_batch, critic_observations_batch, actions_batch, target_values_batch, advantages_batch, returns_batch,
                       old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (None, None), None, extras)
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
    {
        "op": "replace",
        "file": _ROLLOUT_STORAGE_FILE,
        "start_line": 34,
        "end_line": 181,
        "content": _ROLLOUT_STORAGE_CONTENT,
    },
]
