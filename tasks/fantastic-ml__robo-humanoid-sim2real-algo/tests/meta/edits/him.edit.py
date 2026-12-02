"""`him` baseline: Hybrid Internal Model (Long et al., ICLR 2024, arXiv:2312.11460),
ported from the authors' code (OpenRobotLab/HIMLoco @ ef289aca).

Method: the policy pi(o_t, v_hat_t, z_t) sees the current one-step observation
plus the output of a HIM estimator over the proprioceptive history: an explicit
body-velocity estimate and an implicit 16-d latent trained by a swapped
prototype-assignment contrastive loss against a target network over the NEXT
one-step observation (the "robot response"), with the velocity fitted to the
next-step body velocity. The estimator has its own Adam optimizer and is updated
inside PPO's mini-batch loop after every policy step; the critic is privileged.

Reference files: rsl_rl/modules/him_estimator.py:11-133 (HIMEstimator + sinkhorn,
ported verbatim), rsl_rl/modules/him_actor_critic.py:71-186 (policy input
cat(o_t, vel, latent), estimator under no_grad in update_distribution),
rsl_rl/algorithms/him_ppo.py:102-160 (next_critic_obs stored per step,
estimator.update after the PPO step per mini-batch). Deviations below
(estimator learning rate kept at HIMEstimator's own 1e-3 rather than tied to
Humanoid-Gym's 1e-5 PPO rate; episode-boundary successors masked out; history
length = the environment's 15-frame stack).
"""

_ACTOR_CRITIC_FILE = "humanoid-gym/humanoid/algo/ppo/actor_critic_custom.py"
_PPO_FILE = "humanoid-gym/humanoid/algo/ppo/ppo_custom.py"
_ROLLOUT_STORAGE_FILE = "humanoid-gym/humanoid/algo/ppo/rollout_storage_custom.py"

_ACTOR_CRITIC_CONTENT = '''\
import torch.nn.functional as F
import torch.optim as optim


@torch.no_grad()
def sinkhorn(out, eps=0.05, iters=3):
    """Sinkhorn-Knopp assignment (HIMLoco him_estimator.py:119-133, verbatim)."""
    Q = torch.exp(out / eps).T
    K, B = Q.shape[0], Q.shape[1]
    Q /= Q.sum()

    for it in range(iters):
        # normalize each row: total weight per prototype must be 1/K
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= K

        # normalize each column: total weight per sample must be 1/B
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= B
    return (Q * B).T


class HIMEstimator(nn.Module):
    """Hybrid Internal Model estimator (Long et al. 2024, ICLR; HIMLoco @ ef289aca
    rsl_rl/modules/him_estimator.py:11-116).

    encoder(history) -> (v_hat (3), z (16, L2-normalised)); target(o_{t+1}) -> z_t
    (16, L2-normalised); 32 prototypes; loss = MSE(v_hat, v_{t+1}) + swapped
    prototype-assignment (SwAV-style) contrastive loss between z and z_t with
    Sinkhorn targets and temperature 3.0. Own Adam (1e-3), grad-norm clip 10."""

    def __init__(self,
                 temporal_steps,
                 num_one_step_obs,
                 enc_hidden_dims=[128, 64, 16],
                 tar_hidden_dims=[128, 64],
                 activation=nn.ELU(),
                 learning_rate=1e-3,
                 max_grad_norm=10.0,
                 num_prototype=32,
                 temperature=3.0):
        super(HIMEstimator, self).__init__()

        self.temporal_steps = temporal_steps
        self.num_one_step_obs = num_one_step_obs
        self.num_latent = enc_hidden_dims[-1]
        self.max_grad_norm = max_grad_norm
        self.temperature = temperature

        # Encoder
        enc_input_dim = self.temporal_steps * self.num_one_step_obs
        enc_layers = []
        for l in range(len(enc_hidden_dims) - 1):
            enc_layers += [nn.Linear(enc_input_dim, enc_hidden_dims[l]), activation]
            enc_input_dim = enc_hidden_dims[l]
        enc_layers += [nn.Linear(enc_input_dim, enc_hidden_dims[-1] + 3)]
        self.encoder = nn.Sequential(*enc_layers)

        # Target. HIMLoco feeds it `next_critic_obs[:, 3:48]` (him_estimator.py:83) =
        # [ang vel, projected gravity, q, dq, a, TRUE base linear velocity] -- the
        # velocity command is dropped and the privileged successor velocity is added.
        # Dropping the command matters: both branches see it, it is constant across a
        # transition and it varies across envs, so leaving it in lets the swapped
        # prototype assignment cluster by command instead of by dynamics. The same
        # 45-d target is assembled here from this environment's frame layout:
        # [phase(2), cmd(3)] dropped, [q, dq, a, ang vel, euler] (42) kept, true
        # v_{t+1} (3) appended. `update()` builds it.
        self.num_target_skip = 5           # gait phase (2) + velocity command (3)
        tar_input_dim = self.num_one_step_obs - self.num_target_skip + 3
        tar_layers = []
        for l in range(len(tar_hidden_dims)):
            tar_layers += [nn.Linear(tar_input_dim, tar_hidden_dims[l]), activation]
            tar_input_dim = tar_hidden_dims[l]
        tar_layers += [nn.Linear(tar_input_dim, enc_hidden_dims[-1])]
        self.target = nn.Sequential(*tar_layers)

        # Prototype
        self.proto = nn.Embedding(num_prototype, enc_hidden_dims[-1])

        # Optimizer
        self.learning_rate = learning_rate
        self.optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)

    def get_latent(self, obs_history):
        vel, z = self.encode(obs_history)
        return vel.detach(), z.detach()

    def forward(self, obs_history):
        parts = self.encoder(obs_history.detach())
        vel, z = parts[..., :3], parts[..., 3:]
        z = F.normalize(z, dim=-1, p=2)
        return vel.detach(), z.detach()

    def encode(self, obs_history):
        parts = self.encoder(obs_history.detach())
        vel, z = parts[..., :3], parts[..., 3:]
        z = F.normalize(z, dim=-1, p=2)
        return vel, z

    def update(self, obs_history, next_obs, vel, valid=None):
        """One step on (history, next one-step obs, next body velocity). `valid` (0/1 per
        row) drops rows whose successor is a post-reset state."""
        if valid is not None:
            keep = valid.view(-1) > 0.5
            obs_history, next_obs, vel = obs_history[keep], next_obs[keep], vel[keep]
        vel = vel.detach()
        next_obs = next_obs.detach()

        z_s = self.encoder(obs_history)
        z_t = self.target(torch.cat((next_obs[..., self.num_target_skip:], vel), dim=-1))
        pred_vel, z_s = z_s[..., :3], z_s[..., 3:]

        z_s = F.normalize(z_s, dim=-1, p=2)
        z_t = F.normalize(z_t, dim=-1, p=2)

        with torch.no_grad():
            w = self.proto.weight.data.clone()
            w = F.normalize(w, dim=-1, p=2)
            self.proto.weight.copy_(w)

        score_s = z_s @ self.proto.weight.T
        score_t = z_t @ self.proto.weight.T

        with torch.no_grad():
            q_s = sinkhorn(score_s)
            q_t = sinkhorn(score_t)

        log_p_s = F.log_softmax(score_s / self.temperature, dim=-1)
        log_p_t = F.log_softmax(score_t / self.temperature, dim=-1)

        swap_loss = -0.5 * (q_s * log_p_t + q_t * log_p_s).mean()
        estimation_loss = F.mse_loss(pred_vel, vel)
        losses = estimation_loss + swap_loss

        self.optimizer.zero_grad()
        losses.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return estimation_loss.item(), swap_loss.item()


class HIMPolicy(nn.Module):
    """Deployed policy: HIM encoder + pi(o_t, v_hat, z). Exported to MuJoCo as-is."""

    def __init__(self, encoder, policy):
        super().__init__()
        self.encoder = encoder
        self.policy = policy

    def forward(self, observations):
        parts = self.encoder(observations)
        vel, z = parts[..., :3], parts[..., 3:]
        z = F.normalize(z, dim=-1, p=2)
        o_t = observations[:, -SINGLE_OBS_DIM:]
        return self.policy(torch.cat((o_t, vel, z), dim=-1))


class ActorCritic(nn.Module):
    """HIM actor-critic (HIMLoco him_actor_critic.py:71-186): the policy sees the newest
    one-step observation plus the estimator's (v_hat, z); privileged critic."""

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

        self.history_size = FRAME_STACK
        self.num_one_step_obs = SINGLE_OBS_DIM

        mlp_input_dim_a = self.num_one_step_obs + 3 + 16
        mlp_input_dim_c = num_critic_obs

        # Estimator
        self.estimator = HIMEstimator(temporal_steps=self.history_size, num_one_step_obs=self.num_one_step_obs, activation=activation)

        # Policy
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
        self.actor = HIMPolicy(self.estimator.encoder, policy)

        # Value function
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

        print(f"Policy MLP: {policy}")
        print(f"Critic MLP: {self.critic}")
        print(f"Estimator: {self.estimator.encoder}")

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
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

    def update_distribution(self, obs_history):
        with torch.no_grad():
            vel, latent = self.estimator(obs_history)
        actor_input = torch.cat((obs_history[:, -self.num_one_step_obs:], vel, latent), dim=-1)
        mean = self.actor.policy(actor_input)
        self.distribution = Normal(mean, mean*0. + self.std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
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
from .actor_critic_custom import SINGLE_OBS_DIM, SINGLE_PRIV_DIM, PRIV_LIN_VEL


class PPO:
    """PPO with the HIM estimator updated inside the mini-batch loop (HIMLoco him_ppo.py:119-160)."""
    actor_critic: ActorCritic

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
        self.num_learning_iterations = None

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device,
                                      latent_dim=0, vel_dim=3, next_obs_dim=SINGLE_OBS_DIM)

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    @staticmethod
    def _true_vel(critic_obs):
        return critic_obs[:, -SINGLE_PRIV_DIM:][:, PRIV_LIN_VEL]

    def act(self, obs, critic_obs):
        # The observation arriving now is the successor of the transition stored last:
        # HIM's estimator targets are the NEXT one-step observation and body velocity.
        self.storage.set_next_observation(obs[:, -SINGLE_OBS_DIM:], self._true_vel(critic_obs))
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
        if last_obs is not None:
            self.storage.set_next_observation(last_obs[:, -SINGLE_OBS_DIM:], self._true_vel(last_critic_obs))
        last_values = self.actor_critic.evaluate(last_critic_obs, obs=last_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_estimation_loss = 0
        mean_swap_loss = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch,
             old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch, extras) in generator:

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

                # Estimator step on the same mini-batch (him_ppo.py:153)
                estimation_loss, swap_loss = self.actor_critic.estimator.update(
                    obs_batch, extras["next_obs"], extras["next_vel"], extras["next_valid"])

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                mean_estimation_loss += estimation_loss
                mean_swap_loss += swap_loss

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
