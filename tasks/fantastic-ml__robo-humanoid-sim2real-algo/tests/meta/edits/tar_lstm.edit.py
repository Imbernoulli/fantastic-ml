"""`tar_lstm` baseline: Teacher-Aligned Representations with the paper's headline LSTM
student encoder (Mousa et al., IROS 2025, arXiv:2503.20839), ported from the authors'
code (ammousa/TARLoco @ a1d52eb8, runner `Go1RoughRnnTarRunnerCfg`, policy
`ActorCriticTarRnn`). The `tar` arm is the same method with the paper's "Ours w/ MLP"
encoder; this arm is the paper's "Ours".

Method (as in `tar`, only the student encoder differs): the policy pi(z_t, o_t, v_hat_t)
sees the newest one-step observation o_t, a 45-d latent z_t produced by an LSTM [256]
that consumes ONE observation frame per control step (its hidden state is the memory),
and a body-velocity estimate v_hat_t predicted from (z_t, last 4 frames). A transition
model predicts the next privileged latent from (z_t, a_t); the triplet loss pulls the
prediction to the critic encoder's latent of the successor privileged state and pushes
it (margin 1) from another sample's. The critic reads (z^c_t, noise-free proprioception,
true velocity). z and v_hat are detached at the policy input; the encoder is trained by
the triplet + velocity losses only, through truncated BPTT over the rollout's
trajectories (rsl_rl recurrent mini-batches, hidden state carried across iterations and
zeroed at episode ends). Running observation normalisation (rsl_rl
EmpiricalNormalization, until 1e8 samples) on both views; the actor-side normaliser is
part of the deployed module, frozen at export.

Deployment: the deployed module is stateful -- `initial_state()` = zero LSTM (h, c),
`step(obs_705, carry)` = normalise, one LSTM step on the newest frame, velocity estimate
from the last 4 frames of the stack, policy mean; exported by tracing `step`.

Provenance (reference = TARLoco @ a1d52eb8):
  exts/tarloco/learning/modules/ac_tar.py:508-643     ActorCriticTarRnn (reset / encode /
                                                       encode_critic / act / evaluate)
  exts/tarloco/learning/modules/ac_tar.py:378-505     ActorCriticTar (critic encoder, vel
                                                       estimator, AcNet actor/critic)
  exts/tarloco/learning/modules/base/ac_base.py:455-503
                                                       Memory (arch "direct": LSTM + Linear
                                                       feature extractor, in-place reset)
  exts/tarloco/learning/modules/base/ac_base.py:398-452
                                                       AcNet (orthogonal init 0.1, head 0.01)
  exts/tarloco/learning/algorithms/ppo.py:24-299      PPO: act/process_env_step/compute_returns
                                                       for recurrent policies, update
                                                       (per-mini-batch KL-adaptive lr in
                                                       [lr_min, lr_max] starting at their mean,
                                                       surrogate clamped to +-100, clipped
                                                       value loss)
  exts/tarloco/learning/algorithms/tar_ppo.py:24-174  PPOTAR._compute_auxiliary_loss,
                                                       get_valid_negative_indices (verbatim)
  exts/tarloco/learning/storage/rollout_storage.py:211-312
                                                       reccurent_mini_batch_generator
  exts/tarloco/learning/utils/utils.py:26-77          split_and_pad / unpad_trajectories
  exts/tarloco/tasks/agents/rsl_rl_cfg.py:109-126, 150-170
                                                       tar_algo_cfg and Go1RoughRnnTarRunnerCfg:
                                                       LSTM [256], latent 45, num_hist_short 4,
                                                       trans [64], actor/critic [512,256,128],
                                                       ELU, init std 1.0, clip 100, squash clip;
                                                       lr 5e-5..1e-3 adaptive (desired KL 0.01),
                                                       5 epochs, 4 mini-batches, entropy 0.01,
                                                       lambda 0.95, clip 0.2, value coef 1.0,
                                                       max grad norm 1.0, aux coef 1.0
  exts/tarloco/tasks/envs/env_cfg.py:23-45            policy history 4 (LSTM variant), critic
                                                       history 1
  arXiv:2503.20839 Table I (p. 7)                     the same recipe: Adam, adaptive lr
                                                       5e-5 - 1e-3, KL 0.01, lambda 0.95, 4
                                                       mini-batches, 5 epochs, LSTM enc [256],
                                                       latent 45, dynamics model [64]
  rsl_rl v2.2.4 rsl_rl/modules/normalizer.py          EmpiricalNormalization (verbatim maths)

PPO recipe: TARLoco's own (above), except gamma = the task's 0.994 (TARLoco 0.99), the
rollout geometry (4096 x 60, TARLoco 24 steps) and the iteration budget, which the task
fixes.

Deviations:
  (1) Triplet reduction. The released recurrent path reuses the [B, D] loss on [T, B, D]
      tensors: `pos_diff.pow(2).sum(1)` then sums over the trajectory axis B (1024 envs per
      mini-batch) instead of the latent axis, which scales the positive term by B/45 and
      makes the hinge on the negative term (`1 - sum_B ||.||^2`) zero in practice. Ported
      per sample, as in the paper's Eq. 4 and the released MLP path (squared norm over the
      45 latent dims, mean over samples). `TAR_RNN_RELEASED_TRIPLET_REDUCTION = True`
      reproduces the released reduction exactly.
  (2) Observation layout: one frame is the environment's 47-float actor frame; the critic
      view is the newest privileged frame reordered to TARLoco's layout (as in `tar`,
      deviations (2) and (8) there). TARLoco's LSTM variant feeds a 4-frame policy history;
      here the deployed input is the fixed 15-frame stack, of which the last 4 frames are
      used (the LSTM reads the newest one, the velocity estimator all 4), so the
      normaliser's per-channel statistics on the used channels are TARLoco's.
  (3) Successor targets, normaliser update point, NaN recovery: as in `tar` (deviations
      (3), (4), (5) there).
  (4) Dead module: ActorCriticTarRnn's parent ActorCriticRnn also builds an unused LSTM
      `memory` (input 4 x 45, hidden 256, ~0.45 M parameters) that no forward pass reaches
      and that receives no gradient; it is not built here (training-identical, it only
      changes the parameter count).
  (5) The critic hidden state: TARLoco keeps a "critic" copy of the actor LSTM state that the
      MLP critic never reads; only the actor state is tracked.
"""

_ACTOR_CRITIC_FILE = "humanoid-gym/humanoid/algo/ppo/actor_critic_custom.py"
_PPO_FILE = "humanoid-gym/humanoid/algo/ppo/ppo_custom.py"
_ROLLOUT_STORAGE_FILE = "humanoid-gym/humanoid/algo/ppo/rollout_storage_custom.py"

_ACTOR_CRITIC_CONTENT = '''\
from typing import List, Tuple


def unpad_trajectories(trajectories, masks):
    """rsl_rl utils.unpad_trajectories (verbatim): padded [T, N, D] -> [T, B, D]."""
    return trajectories.transpose(1, 0)[masks.transpose(1, 0)].view(-1, trajectories.shape[0], trajectories.shape[-1]).transpose(1, 0)


# TAR LSTM hyperparameters (TARLoco Go1RoughRnnTarRunnerCfg / TarGo1LocomotionVelocityRoughEnvCfg)
TAR_NUM_HIST_SHORT = 4
TAR_LATENT_DIMS = 45
TAR_RNN_HIDDEN = 256
TAR_RNN_LAYERS = 1
TAR_MLP_ENCODER_DIMS = [256, 128, 64]     # critic (teacher) encoder
TAR_VEL_ENCODER_DIMS = [64, 32]
TAR_TRANS_HIDDEN_DIMS = [64]
TAR_ACTOR_HIDDEN_DIMS = [512, 256, 128]
TAR_CRITIC_HIDDEN_DIMS = [512, 256, 128]
TAR_CLIP_ACTION = 100.0
TAR_NORMALIZER_UNTIL = 1.0e8
TAR_HIST_DIM = TAR_NUM_HIST_SHORT * SINGLE_OBS_DIM   # the last 4 frames of the stack (188)

# The critic view: the newest privileged frame reordered to TARLoco's critic layout
# [base lin vel (3), noise-free one-step proprio (47, actor-frame order), rest (23)].
_PRIV_ORDER = (list(range(PRIV_LIN_VEL.start, PRIV_LIN_VEL.stop))
               + list(range(PRIV_PROPRIO.start, PRIV_PROPRIO.stop))
               + list(range(PRIV_ANG_VEL.start, PRIV_ANG_VEL.stop))
               + list(range(PRIV_EULER.start, PRIV_EULER.stop))
               + list(range(PRIV_Q_DIFF.start, PRIV_Q_DIFF.stop))
               + list(range(PRIV_PUSH_FORCE.start, SINGLE_PRIV_DIM)))
TAR_CRITIC_DIM = SINGLE_PRIV_DIM


def tar_critic_view(critic_obs):
    """Newest privileged frame, reordered to TARLoco's critic layout."""
    frame = critic_obs[:, -SINGLE_PRIV_DIM:]
    idx = torch.as_tensor(_PRIV_ORDER, device=critic_obs.device)
    return frame.index_select(1, idx)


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

    def forward(self, x):
        return (x - self._mean) / (self._std + self.eps)

    @torch.no_grad()
    def update(self, x):
        if self.until is not None and self.count >= self.until:
            return
        count_x = x.shape[0]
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


class TARMemory(nn.Module):
    """TARLoco modules/base/ac_base.py Memory, arch "direct": an LSTM over one frame per
    step followed by a linear feature extractor to the latent."""

    def __init__(self, input_size, num_layers, hidden_size, out_features):
        super().__init__()
        self.rnn = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers)
        self.feature_extractor = nn.Linear(hidden_size, out_features)

    def forward(self, input, masks=None, hidden_states=None):
        if masks is not None:
            # padded trajectories [T, N, D] from the hidden state at each trajectory start
            out, hidden_states = self.rnn(input, hidden_states)
            out = unpad_trajectories(out, masks)
        else:
            out, hidden_states = self.rnn(input.unsqueeze(0) if input.dim() == 2 else input, hidden_states)
        return self.feature_extractor(out), hidden_states

    @staticmethod
    def reset(dones, hidden_states):
        for hidden_state in hidden_states:  # hidden and cell state, zeroed in place
            hidden_state[..., dones.bool(), :] = 0.0
        return hidden_states


class TARLSTMPolicy(nn.Module):
    """Deployed policy (stateful): frozen obs normaliser + LSTM student encoder + velocity
    estimator + pi(z, o_t, v_hat). carry = [h, c] of the LSTM, each [layers, 1, 256]."""

    def __init__(self, normalizer, encoder, vel_estimator, actor_net):
        super().__init__()
        self.normalizer = normalizer
        self.encoder = encoder
        self.vel_estimator = vel_estimator
        self.actor_net = actor_net

    def initial_state(self) -> List[torch.Tensor]:
        p = self.actor_net.mlp[0].weight
        return [torch.zeros(TAR_RNN_LAYERS, 1, TAR_RNN_HIDDEN, device=p.device, dtype=p.dtype),
                torch.zeros(TAR_RNN_LAYERS, 1, TAR_RNN_HIDDEN, device=p.device, dtype=p.dtype)]

    def mean_from_history(self, hist4_n, carry: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        prop = hist4_n[:, -SINGLE_OBS_DIM:]
        out, (h, c) = self.encoder.rnn(prop.unsqueeze(0), (carry[0], carry[1]))
        z = self.encoder.feature_extractor(out).squeeze(0)
        vel = self.vel_estimator(torch.cat([z, hist4_n], dim=-1))
        return self.actor_net(torch.cat([z, prop, vel], dim=-1)), [h, c]

    def step(self, observations: torch.Tensor, carry: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        obs_n = self.normalizer(observations)
        return self.mean_from_history(obs_n[:, -TAR_HIST_DIM:], carry)

    def forward(self, observations):
        """First step of an episode (zero carry), for any batch size."""
        bs = observations.shape[0]
        h0 = torch.zeros(TAR_RNN_LAYERS, bs, TAR_RNN_HIDDEN, device=observations.device, dtype=observations.dtype)
        return self.step(observations, [h0, h0.clone()])[0]


class ActorCritic(nn.Module):
    """TAR actor-critic with the LSTM student encoder (TARLoco ActorCriticTarRnn). act() /
    evaluate() take NORMALISED observations (the PPO normalises them at rollout time, as
    TARLoco's runner does): act() the last 4 frames of the stack (188 floats), in rollout
    mode [E, 188] with the hidden state of every env, in update mode padded trajectories
    [T, N, 188] with masks and the hidden states at the trajectory starts; evaluate() the
    TAR critic view. `self.actor` is the deployed (stateful) module, on raw observations."""

    is_recurrent = True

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

        self.trans = mlp_factory(activation, TAR_LATENT_DIMS + num_actions, TAR_LATENT_DIMS, TAR_TRANS_HIDDEN_DIMS)
        self.vel_estimator = mlp_factory(activation, self.num_obs_h1 * TAR_NUM_HIST_SHORT + TAR_LATENT_DIMS, 3,
                                         TAR_VEL_ENCODER_DIMS)
        self.encoder = TARMemory(self.num_obs_h1, TAR_RNN_LAYERS, TAR_RNN_HIDDEN, TAR_LATENT_DIMS)
        self.encoder_critic = mlp_factory(activation, TAR_CRITIC_DIM, TAR_LATENT_DIMS, TAR_MLP_ENCODER_DIMS)
        actor_net = AcNet(True, num_actions, self.num_obs_h1 + self.num_latents + 3, TAR_ACTOR_HIDDEN_DIMS, activation)
        self.critic = AcNet(False, 1, self.num_obs_h1 + self.num_latents + 3, TAR_CRITIC_HIDDEN_DIMS, activation)
        self.actor = TARLSTMPolicy(self.obs_normalizer, self.encoder, self.vel_estimator, actor_net)

        print(f"TAR LSTM encoder: {self.encoder}")
        print(f"TAR critic encoder: {self.encoder_critic}")
        print(f"TAR velocity estimator: {self.vel_estimator}")
        print(f"TAR transition model: {self.trans}")
        print(f"Actor: {actor_net}")
        print(f"Critic: {self.critic}")

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # rollout-time LSTM state (h, c), [layers, num_envs, 256]; not part of the state dict
        self.hidden_state_a = None
        self.last_hidden_states = None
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

    # -- recurrent state (rollout time) --
    def get_hidden_states(self, num_envs=None, device=None):
        if self.hidden_state_a is None and num_envs is not None:
            h = torch.zeros(TAR_RNN_LAYERS, num_envs, TAR_RNN_HIDDEN, device=device)
            self.hidden_state_a = (h, h.clone())
        return self.hidden_state_a

    def set_hidden_states(self, hidden_state_a):
        self.hidden_state_a = hidden_state_a

    def reset(self, dones=None):
        if self.hidden_state_a is None:
            return
        if dones is None:
            self.hidden_state_a = None
        else:
            self.encoder.reset(dones, self.hidden_state_a)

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

    def encode(self, hist4, masks=None, hidden_states=None):
        """Student encoder (with gradients): z, new hidden state, v_hat, newest frame.
        Rollout: hist4 [E, 188]. Update: padded hist4 [T, N, 188] + masks -> [T, B, .]."""
        prop = hist4[..., -SINGLE_OBS_DIM:]
        z, hidden_states = self.encoder(prop, masks, hidden_states)
        if masks is not None:
            hist4 = unpad_trajectories(hist4, masks)
            prop = hist4[..., -SINGLE_OBS_DIM:]
        else:
            z = z.squeeze(0)
        vel = self.vel_estimator(torch.cat([z, hist4], dim=-1))
        return z, hidden_states, vel, prop

    def encode_critic(self, c):
        """Teacher encoder on the TAR-layout critic view: z^c and the true velocity."""
        return self.encoder_critic(c), c[..., 0:3]

    def update_distribution(self, mean):
        self.distribution = Normal(mean, mean * 0.0 + torch.clamp(self.std, min=1e-6))

    def act(self, observations, masks=None, hidden_states=None, **kwargs):
        z, new_hidden, vel, prop = self.encode(observations, masks, hidden_states)
        self.last_hidden_states = new_hidden
        mean = self.actor.actor_net(torch.cat([z.detach(), prop, vel.detach()], dim=-1))
        self.update_distribution(mean)
        return torch.clamp(self.distribution.sample(), -self.clip_action, self.clip_action)

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate(self, critic_observations, **kwargs):
        c = critic_observations
        if c.shape[-1] != TAR_CRITIC_DIM:
            c = self.normalize_critic(c, update=False)
        z, vel = self.encode_critic(c)
        prop = c[..., 3:3 + SINGLE_OBS_DIM]
        return self.critic(torch.cat([z, prop, vel], dim=-1))
'''

_PPO_CONTENT = '''\
import torch.nn.functional as F
from .actor_critic_custom import TAR_CRITIC_DIM, TAR_HIST_DIM, tar_critic_view

# TARLoco tar_algo_cfg (rsl_rl_cfg.py:109-126) = arXiv:2503.20839 Table I. gamma, the
# rollout geometry and the iteration budget are the task's.
TAR_LR_MAX = 1.0e-3
TAR_LR_MIN = 5.0e-5
TAR_NUM_LEARNING_EPOCHS = 5
TAR_NUM_MINI_BATCHES = 4
TAR_CLIP_PARAM = 0.2
TAR_LAM = 0.95
TAR_VALUE_LOSS_COEF = 1.0
TAR_ENTROPY_COEF = 0.01
TAR_MAX_GRAD_NORM = 1.0
TAR_DESIRED_KL = 0.01
TAR_ADAM_BETAS = (0.9, 0.999)
TAR_AUX_LOSS_COEF = [1.0]
TAR_NUM_ENVS = 4096           # PPOTAR.num_envs (negative-index constraint)
# Released recurrent reduction of the triplet loss (sum over the trajectory axis); False =
# per-sample squared norm over the latent, as in the paper's Eq. 4 and the MLP path.
TAR_RNN_RELEASED_TRIPLET_REDUCTION = False


class PPO:
    """TARLoco's recurrent PPO + PPOTAR auxiliary loss, on the task's rollout harness."""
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
        # TARLoco's optimisation recipe; only gamma comes from the task config.
        self.desired_kl = TAR_DESIRED_KL
        self.schedule = "adaptive"
        self.max_lr = TAR_LR_MAX
        self.min_lr = TAR_LR_MIN
        self.lr = (TAR_LR_MAX + TAR_LR_MIN) / 2.0      # TARLoco PPO: start at the mean
        self.learning_rate = self.lr
        self.kl_estimate = 0.0

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=self.lr, betas=TAR_ADAM_BETAS)
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = TAR_CLIP_PARAM
        self.num_learning_epochs = TAR_NUM_LEARNING_EPOCHS
        self.num_mini_batches = TAR_NUM_MINI_BATCHES
        self.value_loss_coef = TAR_VALUE_LOSS_COEF
        self.entropy_coef = TAR_ENTROPY_COEF
        self.gamma = gamma
        self.lam = TAR_LAM
        self.max_grad_norm = TAR_MAX_GRAD_NORM
        self.use_clipped_value_loss = True
        self.num_learning_iterations = None
        self.num_envs = TAR_NUM_ENVS
        self.aux_loss_coef = TAR_AUX_LOSS_COEF
        print(f"TAR-LSTM PPO recipe: lr {self.lr:.3g} adaptive in [{self.min_lr}, {self.max_lr}], "
              f"{self.num_learning_epochs} epochs x {self.num_mini_batches} mini-batches, lambda {self.lam}, "
              f"entropy {self.entropy_coef}, gamma {self.gamma}")

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        # stored: the normalised last 4 frames (188), TAR's normalised critic view (73),
        # the raw successor critic view (73), the LSTM state before each step
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, [TAR_HIST_DIM], [TAR_CRITIC_DIM], action_shape,
                                      self.device, next_obs_dim=TAR_CRITIC_DIM)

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
        hist4 = obs_n[:, -TAR_HIST_DIM:]
        hidden = self.actor_critic.get_hidden_states(obs.shape[0], obs.device)
        self.transition.hidden_states = hidden
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act(hist4, hidden_states=hidden).detach()
        self.transition.values = self.actor_critic.evaluate(critic_n).detach()
        self.actor_critic.set_hidden_states(self.actor_critic.last_hidden_states)
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = hist4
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

    def update_schedules(self):
        """TARLoco PPO.update_schedules, schedule "adaptive"."""
        with torch.inference_mode():
            for param_group in self.optimizer.param_groups:
                kl_mean = self.kl_estimate
                if kl_mean > self.desired_kl * 2.0:
                    self.lr = max(self.min_lr, self.lr / 1.5)
                elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                    self.lr = min(self.max_lr, self.lr * 1.5)
                param_group["lr"] = self.lr
        self.learning_rate = self.lr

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

    def _compute_auxiliary_loss(self, obs_batch, masks_batch, hid_batch, actions_batch, critic_obs_batch,
                                next_critic_obs_batch):
        """TARLoco PPOTAR._compute_auxiliary_loss, recurrent path: [T, B, .] tensors,
        negatives drawn across the mini-batch's envs at the same time step."""
        z_a, _, vel_estimated, _ = self.actor_critic.encode(obs_batch, masks_batch, hid_batch)
        pred_next_z = self.actor_critic.trans(torch.cat([z_a, actions_batch], dim=-1))
        _, vel_c = self.actor_critic.encode_critic(critic_obs_batch)
        next_z_c, _ = self.actor_critic.encode_critic(next_critic_obs_batch)

        batch_size = next_z_c.size(1)
        next_neg_indices = self.get_valid_negative_indices(batch_size)
        next_neg_z = next_z_c[:, next_neg_indices, :].detach()

        pos_diff = next_z_c - pred_next_z
        neg_diff = next_z_c - next_neg_z
        red = 1 if TAR_RNN_RELEASED_TRIPLET_REDUCTION else -1
        pos_loss = (pos_diff.pow(2)).sum(red).mean()
        neg_loss = (neg_diff.pow(2)).sum(red)
        zeros = torch.zeros_like(pos_loss)
        neg_loss = torch.max(zeros, 1.0 - neg_loss).mean()
        triplet_loss = pos_loss + neg_loss
        vel_loss = F.mse_loss(vel_c, vel_estimated)
        return triplet_loss * self.aux_loss_coef[0], vel_loss * self.aux_loss_coef[-1]

    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0

        generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
                obs_batch, masks_batch = batch["obs"], batch["masks"]
                hid_batch = (batch["hid_a"][0], batch["hid_a"][1])
                actions_batch = batch["actions"]
                old_mu_batch, old_sigma_batch = batch["old_mu"], batch["old_sigma"]

                self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_batch)
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(batch["critic_obs"])
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy

                # KL estimate for the adaptive schedule (TARLoco PPO.update)
                with torch.inference_mode():
                    safe_sigma_ratio = torch.clamp(sigma_batch / old_sigma_batch, min=1e-5, max=1e5)
                    kl = torch.sum(
                        torch.log(safe_sigma_ratio)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        dim=-1,
                    )
                    self.kl_estimate = kl.mean().item()
                self.update_schedules()

                # Surrogate loss (clamped to +-100, TARLoco PPO._compute_surrogate_loss)
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(batch["old_actions_log_prob"]))
                advantages = torch.squeeze(batch["advantages"]).clone()
                surrogate = advantages * ratio
                surrogate_clipped = advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                surrogate_loss = torch.clamp(-torch.min(surrogate, surrogate_clipped).mean(), -1e2, 1e2)

                # Value function loss
                target_values_batch, returns_batch = batch["values"], batch["returns"]
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                self.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()

                tar_loss, vel_loss = self._compute_auxiliary_loss(obs_batch, masks_batch, hid_batch, actions_batch,
                                                                  batch["critic_obs"], batch["next_obs"])

                loss = (surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()
                        + tar_loss + vel_loss)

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

# Recurrent rollout storage: the stock buffers, a successor slot per transition
# (`next_observations`, filled by set_next_observation() from the following act() /
# compute_returns()), the actor's recurrent state before every step, and rsl_rl's
# recurrent mini-batch generator (trajectories split at episode ends and padded).
_ROLLOUT_STORAGE_CONTENT = '''\
def split_and_pad_trajectories(tensor, dones):
    """rsl_rl utils.split_and_pad_trajectories (verbatim): [T, E, D] -> padded [T, N, D]
    with one column per trajectory (split at dones), and the validity masks [T, N]."""
    dones = dones.clone()
    dones[-1] = 1
    # Permute the buffers to have order (num_envs, num_transitions_per_env, ...), for correct reshaping
    flat_dones = dones.transpose(1, 0).reshape(-1, 1)
    # Get length of trajectory by counting the number of successive not done elements
    done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero()[:, 0]))
    trajectory_lengths = done_indices[1:] - done_indices[:-1]
    trajectory_lengths_list = trajectory_lengths.tolist()
    # Extract the individual trajectories
    trajectories = torch.split(tensor.transpose(1, 0).flatten(0, 1), trajectory_lengths_list)
    # add at least one full length trajectory
    trajectories = trajectories + (torch.zeros(tensor.shape[0], tensor.shape[-1], device=tensor.device),)
    # pad the trajectories to the length of the longest trajectory
    padded_trajectories = torch.nn.utils.rnn.pad_sequence(trajectories)
    # remove the added tensor
    padded_trajectories = padded_trajectories[:, :-1]
    trajectory_masks = trajectory_lengths > torch.arange(0, tensor.shape[0], device=tensor.device).unsqueeze(1)
    return padded_trajectories, trajectory_masks


def unpad_trajectories(trajectories, masks):
    """rsl_rl utils.unpad_trajectories (verbatim): the inverse of split_and_pad_trajectories."""
    # Need to transpose before and after the masking to have proper reshaping
    return trajectories.transpose(1, 0)[masks.transpose(1, 0)].view(-1, trajectories.shape[0], trajectories.shape[-1]).transpose(1, 0)


class RolloutStorage:
    """Stock rollout storage plus a successor slot per transition, the actor's recurrent
    state before every step, and a recurrent (trajectory) mini-batch generator."""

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

        def clear(self):
            self.__init__()

    def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape, actions_shape, device='cpu',
                 next_obs_dim=0):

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

        # Successor slot
        self.next_observations = (torch.zeros(num_transitions_per_env, num_envs, next_obs_dim, device=self.device)
                                  if next_obs_dim > 0 else None)
        self.next_pending = False

        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs

        # rnn: the actor's state before each step, list (h[, c]) of [T, layers, E, H]
        self.saved_hidden_states_a = None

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
        self._save_hidden_states(transition.hidden_states)
        self.step += 1
        self.next_pending = True

    def set_next_observation(self, next_obs_frame):
        """Record the successor of the most recently added transition. Called from the
        following act() and, for the rollout's last step, from compute_returns()."""
        if self.next_observations is None or not self.next_pending or self.step == 0:
            return
        self.next_observations[self.step - 1].copy_(next_obs_frame)
        self.next_pending = False

    def _save_hidden_states(self, hidden_states):
        if hidden_states is None:
            return
        hid_a = hidden_states if isinstance(hidden_states, (tuple, list)) else (hidden_states,)
        if self.saved_hidden_states_a is None:
            self.saved_hidden_states_a = [torch.zeros(self.observations.shape[0], *hid_a[i].shape, device=self.device)
                                          for i in range(len(hid_a))]
        for i in range(len(hid_a)):
            self.saved_hidden_states_a[i][self.step].copy_(hid_a[i])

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

    def recurrent_mini_batch_generator(self, num_mini_batches, num_epochs=8):
        """rsl_rl RolloutStorage.reccurent_mini_batch_generator: mini-batches of whole envs
        (contiguous env slices, the same in every epoch); the observations come as padded
        trajectories [T, N, D] with masks and the actor state at every trajectory start,
        every other buffer as the env slice [T, B, .]."""
        padded_obs_trajectories, trajectory_masks = split_and_pad_trajectories(self.observations, self.dones)
        mini_batch_size = self.num_envs // num_mini_batches
        for ep in range(num_epochs):
            first_traj = 0
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size

                dones = self.dones.squeeze(-1)
                last_was_done = torch.zeros_like(dones, dtype=torch.bool)
                last_was_done[1:] = dones[:-1]
                last_was_done[0] = True
                trajectories_batch_size = torch.sum(last_was_done[:, start:stop])
                last_traj = first_traj + trajectories_batch_size

                masks_batch = trajectory_masks[:, first_traj:last_traj]
                obs_batch = padded_obs_trajectories[:, first_traj:last_traj]

                # [T, layers, E, H] -> [E, T, layers, H], the states at trajectory starts,
                # this mini-batch's trajectories, back to [layers, N, H]
                last_was_done = last_was_done.permute(1, 0)
                hid_a_batch = [saved_hidden_states.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj]
                               .transpose(1, 0).contiguous()
                               for saved_hidden_states in self.saved_hidden_states_a]

                batch = {
                    "obs": obs_batch,
                    "masks": masks_batch,
                    "hid_a": hid_a_batch,
                    "critic_obs": (self.privileged_observations[:, start:stop]
                                   if self.privileged_observations is not None else None),
                    "actions": self.actions[:, start:stop],
                    "old_mu": self.mu[:, start:stop],
                    "old_sigma": self.sigma[:, start:stop],
                    "returns": self.returns[:, start:stop],
                    "advantages": self.advantages[:, start:stop],
                    "values": self.values[:, start:stop],
                    "old_actions_log_prob": self.actions_log_prob[:, start:stop],
                    "dones": self.dones[:, start:stop],
                    "next_obs": (self.next_observations[:, start:stop]
                                 if self.next_observations is not None else None),
                }
                yield batch

                first_traj = last_traj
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
