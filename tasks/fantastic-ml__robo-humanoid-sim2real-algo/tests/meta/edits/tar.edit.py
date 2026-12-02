"""`tar` baseline: Teacher-Aligned Representations (Mousa et al., IROS 2025,
arXiv:2503.20839), ported from the authors' code (ammousa/TARLoco @ a1d52eb8).

Method: a single-stage asymmetric actor-critic in which the student encoder is
aligned with a privileged (teacher) encoder by self-supervised contrastive
learning instead of behaviour cloning. The policy pi(z_t, o_t, v_hat_t) sees the
newest one-step observation, a 45-d latent z_t encoded by an MLP from the last 10
observation frames, and a body-velocity estimate v_hat_t predicted from (z_t, last 4
frames). A transition model predicts the NEXT privileged latent from (z_t, a_t); the
triplet loss pulls the prediction to the critic encoder's latent of the successor
privileged state and pushes it (margin 1) from a random other sample's. The critic
reads (z^c_t, noise-free proprioception, true velocity). Policy-gradient does not
reach the student encoder (z and v_hat are detached at the policy input); the
encoder is trained by the triplet + velocity losses only. Running observation
normalisation (rsl_rl EmpiricalNormalization, until 1e8 samples) on both views; the
actor-side normaliser is part of the deployed module, frozen at export.

Port efficiency (math identical): the critic view is built from contiguous slices instead of an
index tensor rebuilt from a host list on every call (torch.equal to the reference index_select),
and the running normaliser keeps a host mirror of its sample count for the `until` test (no device
sync per step).

Provenance (reference = TARLoco @ a1d52eb8, the MLP variant `Go1RoughPpoTarRunnerCfg`):
  exts/tarloco/learning/modules/ac_tar.py:28-139      ActorCriticTar (extract / encode /
                                                       encode_critic / act / evaluate)
  exts/tarloco/learning/modules/ac_slr.py:28-176      parents: encoder, trans model, critic encoder
  exts/tarloco/learning/modules/base/ac_base.py:23-124, 398-452
                                                       ActorCriticMlp (std clamp, clip squash), AcNet
                                                       (orthogonal init gain 0.1, policy head 0.01)
  exts/tarloco/learning/modules/utils.py:10-35        mlp_factory (verbatim)
  exts/tarloco/learning/algorithms/tar_ppo.py:24-174  PPOTAR._compute_auxiliary_loss (triplet +
                                                       velocity MSE, aux_loss_coef [1.0]),
                                                       get_valid_negative_indices (verbatim)
  exts/tarloco/tasks/agents/rsl_rl_cfg.py:106-150     num_hist 10, num_hist_short 4, latent 45,
                                                       encoder [256,128,64], trans [64], actor and
                                                       critic [512,256,128], ELU, init std 1.0,
                                                       clip_action 100, squash clip, aux coef 1.0
  exts/tarloco/tasks/envs/env_cfg.py:23-66            policy history 10 (MLP), critic history 1
  exts/tarloco/learning/runners/on_policy_runner.py:63-70, 120-135
                                                       empirical normalisation of obs and critic obs
  rsl_rl v2.2.4 rsl_rl/modules/normalizer.py          EmpiricalNormalization (verbatim maths)

Deviations:
  (1) PPO recipe = the task's fixed Humanoid-Gym recipe (lr 1e-5 adaptive in [1e-5, 1e-2],
      2 epochs x 4 mini-batches, entropy 0.001, gamma 0.994, lambda 0.9, clip 0.2, max grad
      norm 1.0) -- task protocol, identical for every arm -- not TARLoco's IsaacLab recipe
      (lr 1e-3 adaptive in [5e-5, 1e-3], 5 epochs, entropy 0.01, gamma 0.99, lambda 0.95,
      surrogate clamped to +-100). Only TAR's auxiliary loss is added to the task's PPO step.
  (2) Observation layout: one frame here is the environment's 47-float actor frame (gait
      phase and command included); the critic input is the NEWEST 73-float privileged frame
      (TAR's critic history is 1), reordered to TARLoco's layout [true base velocity (3),
      noise-free one-step proprioception (47, same channel order as the actor frame), the
      remaining privileged channels (23)] so that `vel = c[0:3]`, `prop = c[3:50]`.
  (3) Successor targets: as in TARLoco, the next-step critic observation is stored RAW
      (TARLoco takes `infos["observations"]["critic"]`, which its runner never normalises)
      while the current critic observation is normalised; reset-boundary successors are not
      masked (TARLoco does not mask). Ported as found.
  (4) The normaliser statistics are updated inside `act()` on each new observation (TARLoco's
      runner updates them on each env-step output); the first observation of training is
      normalised here, where TARLoco feeds it raw. The normalised `_std` is written in place
      (same values) so the buffer stays a plain tensor under the harness's inference mode.
  (5) TARLoco's runner-level NaN recovery (reload the best checkpoint) is not part of the
      editable surface and is not ported; AcNet's NaN guard is kept.
  (6) Encoder variant: the paper's "Ours w/ MLP" (10-step MLP student encoder), not its
      headline LSTM encoder [256]: the deployed policy here is a stateless function of the
      15-frame observation stack, which cannot carry a recurrent state across control steps.
  (7) Velocity loss: trained, as in the paper (Eq. 3, L_vel = ||v_hat - v_true||^2). In the
      released MLP variant the loss is silently zero -- `vel_c` is [B, 1, 3] (critic history
      1, unflattened) and `vel_estimated` [B, 3], so tar_ppo.py's `no_vel_training` shape test
      fires; the `squeeze(-2)` on the other branch shows the [B, 1, 3] case was meant to train.
  (8) TARLoco's extract_critic hard-codes its 45-float Go1 frame (prop = c[3:48]); with this
      environment's 47-float frame the same one-frame slice is c[3:50].
  Equivalence (same weights, same inputs, TARLoco modules imported from a1d52eb8): policy
  mean, value, triplet loss and encoder gradients identical (max |diff| 0) up to (7).
"""

_ACTOR_CRITIC_FILE = "humanoid-gym/humanoid/algo/ppo/actor_critic_custom.py"
_PPO_FILE = "humanoid-gym/humanoid/algo/ppo/ppo_custom.py"
_ROLLOUT_STORAGE_FILE = "humanoid-gym/humanoid/algo/ppo/rollout_storage_custom.py"

_ACTOR_CRITIC_CONTENT = '''\
import torch.nn.functional as F

# TAR hyperparameters (TARLoco Go1RoughPpoTarRunnerCfg / TarMlpGo1LocomotionVelocityRoughEnvCfg)
TAR_NUM_HIST = 10
TAR_NUM_HIST_SHORT = 4
TAR_LATENT_DIMS = 45
TAR_MLP_ENCODER_DIMS = [256, 128, 64]
TAR_VEL_ENCODER_DIMS = [64, 32]
TAR_TRANS_HIDDEN_DIMS = [64]
TAR_ACTOR_HIDDEN_DIMS = [512, 256, 128]
TAR_CRITIC_HIDDEN_DIMS = [512, 256, 128]
TAR_CLIP_ACTION = 100.0
TAR_NORMALIZER_UNTIL = 1.0e8

# The critic view: the newest privileged frame reordered to TARLoco's critic layout
# [base lin vel (3), noise-free one-step proprio (47, actor-frame order), rest (23)].
_PRIV_ORDER = (list(range(PRIV_LIN_VEL.start, PRIV_LIN_VEL.stop))
               + list(range(PRIV_PROPRIO.start, PRIV_PROPRIO.stop))
               + list(range(PRIV_ANG_VEL.start, PRIV_ANG_VEL.stop))
               + list(range(PRIV_EULER.start, PRIV_EULER.stop))
               + list(range(PRIV_Q_DIFF.start, PRIV_Q_DIFF.stop))
               + list(range(PRIV_PUSH_FORCE.start, SINGLE_PRIV_DIM)))
TAR_CRITIC_DIM = SINGLE_PRIV_DIM


_PRIV_SLICES = (PRIV_LIN_VEL, PRIV_PROPRIO, PRIV_ANG_VEL, PRIV_EULER, PRIV_Q_DIFF, slice(PRIV_PUSH_FORCE.start, SINGLE_PRIV_DIM))


def tar_critic_view(critic_obs):
    """Newest privileged frame, reordered to TARLoco's critic layout (= index_select by
    _PRIV_ORDER, as contiguous slices: no host-built index tensor per call)."""
    frame = critic_obs[:, -SINGLE_PRIV_DIM:]
    return torch.cat([frame[:, s.start:s.stop] for s in _PRIV_SLICES], dim=1)


class EmpiricalNormalization(nn.Module):
    """rsl_rl v2.2.4 modules/normalizer.py EmpiricalNormalization (same maths)."""

    def __init__(self, shape, eps=1e-2, until=None):
        super().__init__()
        self.eps = eps
        self.until = until
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))
        self._count_host = None   # host mirror of `count` for the `until` test (no device sync)

    def forward(self, x):
        return (x - self._mean) / (self._std + self.eps)

    @torch.no_grad()
    def update(self, x):
        if self._count_host is None:
            self._count_host = int(self.count)
        if self.until is not None and self._count_host >= self.until:
            return
        count_x = x.shape[0]
        self._count_host += count_x
        self.count += count_x
        rate = count_x / self.count
        var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
        mean_x = torch.mean(x, dim=0, keepdim=True)
        delta_mean = mean_x - self._mean
        self._mean += rate * delta_mean
        self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
        self._std.copy_(torch.sqrt(self._var))


def mlp_factory(activation, input_dims, out_dims, hidden_dims, last_act=False):
    """TARLoco modules/utils.py mlp_factory (verbatim)."""
    layers = []
    layers.append(nn.Linear(input_dims, hidden_dims[0]))
    layers.append(activation)
    for l in range(len(hidden_dims) - 1):
        layers.append(nn.Linear(hidden_dims[l], hidden_dims[l + 1]))
        layers.append(activation)
    if out_dims:
        layers.append(nn.Linear(hidden_dims[-1], out_dims))
    if last_act:
        layers.append(activation)
    return nn.Sequential(*layers)


class AcNet(nn.Module):
    """TARLoco modules/base/ac_base.py AcNet (orthogonal init, small policy head)."""

    def __init__(self, is_policy, num_out, num_obs, hidden_dims, activation, init_weight=0.1):
        super().__init__()
        self.is_policy = is_policy
        self.num_out = num_out
        self.num_obs = num_obs
        self.nan_detected = False
        mlp_layers = []
        mlp_layers.append(nn.Linear(self.num_obs, hidden_dims[0]))
        mlp_layers.append(activation)
        for layer_index in range(len(hidden_dims)):
            if layer_index == len(hidden_dims) - 1:
                last = nn.Linear(hidden_dims[layer_index], num_out)
                if is_policy:
                    nn.init.orthogonal_(last.weight, gain=0.01)
                    nn.init.zeros_(last.bias)
                mlp_layers.append(last)
            else:
                layer = nn.Linear(hidden_dims[layer_index], hidden_dims[layer_index + 1])
                nn.init.orthogonal_(layer.weight, gain=init_weight)
                nn.init.zeros_(layer.bias)
                mlp_layers.append(layer)
                mlp_layers.append(activation)
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, input):
        return self._safe_fw(self.mlp(input))

    def _safe_fw(self, mean):
        if torch.isnan(mean).any():
            self.nan_detected = True
            return torch.rand_like(mean)
        return mean


class TARPolicy(nn.Module):
    """Deployed policy: frozen obs normaliser + TAR encoder + velocity estimator +
    pi(z, o_t, v_hat). Input: the raw 705-float actor observation."""

    def __init__(self, normalizer, encoder, vel_estimator, actor_net):
        super().__init__()
        self.normalizer = normalizer
        self.encoder = encoder
        self.vel_estimator = vel_estimator
        self.actor_net = actor_net

    def encode(self, obs_n):
        hist = obs_n.view(-1, FRAME_STACK, SINGLE_OBS_DIM)
        hist_long = hist[:, -TAR_NUM_HIST:, :]
        hist_short = hist[:, -TAR_NUM_HIST_SHORT:, :]
        prop = hist[:, -1, :]
        z = self.encoder(hist_long.reshape(hist_long.shape[0], -1))
        vel = self.vel_estimator(torch.cat([z, hist_short.reshape(hist_short.shape[0], -1)], dim=-1))
        return z, vel, prop

    def mean_from_normalized(self, obs_n):
        z, vel, prop = self.encode(obs_n)
        return self.actor_net(torch.cat([z.detach(), prop, vel.detach()], dim=-1))

    def forward(self, observations):
        return self.mean_from_normalized(self.normalizer(observations))


class ActorCritic(nn.Module):
    """TAR actor-critic (TARLoco ActorCriticTar, MLP variant). act()/evaluate() take
    NORMALISED observations (the PPO normalises them at rollout time, as TARLoco's
    runner does); `self.actor` is the deployed module and takes raw observations."""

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
        activation = nn.ELU()
        self.clip_action = TAR_CLIP_ACTION
        self.num_obs_h1 = SINGLE_OBS_DIM
        self.num_latents = TAR_LATENT_DIMS

        self.obs_normalizer = EmpiricalNormalization(shape=[num_actor_obs], until=TAR_NORMALIZER_UNTIL)
        self.critic_obs_normalizer = EmpiricalNormalization(shape=[TAR_CRITIC_DIM], until=TAR_NORMALIZER_UNTIL)

        # transition model (ac_slr.py), student / teacher encoders and velocity estimator (ac_tar.py)
        self.trans = mlp_factory(activation, TAR_LATENT_DIMS + num_actions, TAR_LATENT_DIMS, TAR_TRANS_HIDDEN_DIMS)
        self.vel_estimator = mlp_factory(activation, self.num_obs_h1 * TAR_NUM_HIST_SHORT + TAR_LATENT_DIMS, 3,
                                         TAR_VEL_ENCODER_DIMS)
        self.encoder = mlp_factory(activation, self.num_obs_h1 * TAR_NUM_HIST, TAR_LATENT_DIMS, TAR_MLP_ENCODER_DIMS)
        self.encoder_critic = mlp_factory(activation, TAR_CRITIC_DIM, TAR_LATENT_DIMS, TAR_MLP_ENCODER_DIMS)
        actor_net = AcNet(True, num_actions, self.num_obs_h1 + self.num_latents + 3, TAR_ACTOR_HIDDEN_DIMS, activation)
        self.critic = AcNet(False, 1, self.num_obs_h1 + self.num_latents + 3, TAR_CRITIC_HIDDEN_DIMS, activation)
        self.actor = TARPolicy(self.obs_normalizer, self.encoder, self.vel_estimator, actor_net)

        print(f"TAR encoder: {self.encoder}")
        print(f"TAR critic encoder: {self.encoder_critic}")
        print(f"TAR velocity estimator: {self.vel_estimator}")
        print(f"TAR transition model: {self.trans}")
        print(f"Actor: {actor_net}")
        print(f"Critic: {self.critic}")

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    # -- normalisation (rollout time) --
    def normalize_obs(self, obs, update):
        if update:
            self.obs_normalizer.update(obs)
        return self.obs_normalizer(obs)

    def normalize_critic(self, critic_obs, update):
        c = tar_critic_view(critic_obs)
        if update:
            self.critic_obs_normalizer.update(c)
        return self.critic_obs_normalizer(c)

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

    def encode(self, obs_n):
        """Student encoder (with gradients): z, v_hat, newest frame."""
        return self.actor.encode(obs_n)

    def encode_critic(self, c):
        """Teacher encoder on the TAR-layout critic view: z^c and the true velocity."""
        return self.encoder_critic(c), c[:, 0:3]

    def update_distribution(self, mean):
        self.distribution = Normal(mean, mean * 0.0 + torch.clamp(self.std, min=1e-6))

    def act(self, observations, **kwargs):
        mean = self.actor.mean_from_normalized(observations)
        self.update_distribution(mean)
        return torch.clamp(self.distribution.sample(), -self.clip_action, self.clip_action)

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate(self, critic_observations, **kwargs):
        c = critic_observations
        if c.shape[-1] != TAR_CRITIC_DIM:
            # raw privileged stack (e.g. a caller outside the TAR PPO): build the normalised view
            c = self.normalize_critic(c, update=False)
        z, vel = self.encode_critic(c)
        prop = c[:, 3:3 + SINGLE_OBS_DIM]
        return self.critic(torch.cat([z, prop, vel], dim=-1))
'''

_PPO_CONTENT = '''\
import torch.nn.functional as F
from .actor_critic_custom import TAR_CRITIC_DIM, tar_critic_view

TAR_AUX_LOSS_COEF = [1.0]     # TARLoco tar_algo_cfg.aux_loss_coef
TAR_NUM_ENVS = 4096           # PPOTAR.num_envs (negative-index constraint)


class PPO:
    """The task's PPO step plus TAR's auxiliary loss (TARLoco PPOTAR._compute_auxiliary_loss)."""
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
        self.num_envs = TAR_NUM_ENVS
        self.aux_loss_coef = TAR_AUX_LOSS_COEF

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        # the stored critic observation is TAR's normalised critic view (newest frame, 73)
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, [TAR_CRITIC_DIM], action_shape, self.device,
                                      latent_dim=0, vel_dim=3, next_obs_dim=TAR_CRITIC_DIM)

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs):
        # The raw critic observation arriving now is the successor of the transition stored
        # last (TARLoco stores infos["observations"]["critic"], i.e. un-normalised).
        self.storage.set_next_observation(tar_critic_view(critic_obs))
        obs_n = self.actor_critic.normalize_obs(obs, update=True)
        critic_n = self.actor_critic.normalize_critic(critic_obs, update=True)
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act(obs_n).detach()
        self.transition.values = self.actor_critic.evaluate(critic_n).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs_n
        self.transition.critic_observations = critic_n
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
        self.storage.set_next_observation(tar_critic_view(last_critic_obs))
        critic_n = self.actor_critic.normalize_critic(last_critic_obs, update=False)
        last_values = self.actor_critic.evaluate(critic_n).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    @torch.no_grad()
    def get_valid_negative_indices(self, batch_size):
        """TARLoco PPOTAR.get_valid_negative_indices (verbatim)."""
        device = self.device
        num_envs = self.num_envs
        indices = torch.arange(batch_size, device=device)
        random_offsets = torch.randint(1, batch_size, (batch_size,), device=device)
        next_neg_indices = (indices + random_offsets) % batch_size
        invalid_mask = (next_neg_indices % num_envs) == 0
        while invalid_mask.any():
            random_offsets[invalid_mask] = torch.randint(1, batch_size, (int(invalid_mask.sum()),), device=device)
            next_neg_indices = (indices + random_offsets) % batch_size
            invalid_mask = (next_neg_indices % num_envs) == 0
        return next_neg_indices

    def _compute_auxiliary_loss(self, obs_batch, critic_obs_batch, actions_batch, next_critic_obs_batch):
        """TARLoco PPOTAR._compute_auxiliary_loss: triplet loss on the predicted next
        privileged latent + velocity-estimate MSE."""
        z_a, vel_estimated, _ = self.actor_critic.encode(obs_batch)
        pred_next_z = self.actor_critic.trans(torch.cat([z_a, actions_batch], dim=-1))
        _, vel_c = self.actor_critic.encode_critic(critic_obs_batch)
        next_z_c, _ = self.actor_critic.encode_critic(next_critic_obs_batch)

        batch_size = next_z_c.size(0)
        next_neg_indices = self.get_valid_negative_indices(batch_size)
        next_neg_z = next_z_c[next_neg_indices].detach()

        pos_diff = next_z_c - pred_next_z
        neg_diff = next_z_c - next_neg_z
        pos_loss = (pos_diff.pow(2)).sum(1).mean()
        neg_loss = (neg_diff.pow(2)).sum(1)
        zeros = torch.zeros_like(pos_loss)
        neg_loss = torch.max(zeros, 1.0 - neg_loss).mean()
        triplet_loss = pos_loss + neg_loss
        vel_loss = F.mse_loss(vel_c, vel_estimated)
        return triplet_loss * self.aux_loss_coef[0], vel_loss * self.aux_loss_coef[-1]

    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_tar_loss = 0
        mean_vel_loss = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch,
             old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch, extras) in generator:

                self.actor_critic.act(obs_batch)
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(critic_obs_batch)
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

                tar_loss, vel_loss = self._compute_auxiliary_loss(obs_batch, critic_obs_batch, actions_batch, extras["next_obs"])

                loss = (surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()
                        + tar_loss + vel_loss)

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                mean_tar_loss += tar_loss.item()
                mean_vel_loss += vel_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss
'''

# The rollout storage is the estimator-target storage the dreamwaq / him arms use: the
# stock buffers plus a per-transition successor slot (`next_observations`, here the raw
# next critic view) filled by set_next_observation().
_ROLLOUT_STORAGE_CONTENT = '''\
class RolloutStorage:
    """Stock rollout storage plus a successor slot per transition (`next_observations`),
    filled from the following act() / compute_returns() by set_next_observation(), and a
    validity mask that is 0 where the transition ended an episode."""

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

        # Successor targets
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
        """Stock 11-tuple plus a 12th element: a dict of successor-target batches."""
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
