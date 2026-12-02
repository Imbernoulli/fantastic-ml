"""`l2t` baseline: Learn to Teach, RL variant (L2T-RL; Wu, Nal, Jang, Zhu, Gu, Wu, Zhao;
IEEE RA-L 2025, arXiv:2402.06783 v3), ported from the authors' code: the project page's
"Code" link (GTLIDAR/IsaacLab, branch dev) trains with `RecurrentL2T` from the first
author's library (fei-yang-wu/RLOpt); reference = RLOpt @ 215e585 (the last
revision of the SB3-based RecurrentL2T before the torchrl rewrite) with the Digit L2T
config GTLIDAR/IsaacLab @ 7712e943d2 (agents/rlopt_l2t_cfg.yaml).

Method (Sec. III, Alg. 1, Fig. 2): one stage, two agents trained together on the SAME
rollouts. An MLP teacher on the noise-free privileged state is trained with PPO; an LSTM
student on the noisy proprioceptive frame is trained by imitation, L_IL = ||a_s - a_t||^2
(Eq. 3; the paper's best student loss, Sec. III end, Fig. 4b), on every mini-batch of the
teacher's PPO update. Sample mixing (Eq. 1): at each control step the action comes from
the student with probability alpha_mix (linear 0 -> 0.2 over training) and from the teacher
otherwise; student transitions are pooled into the teacher's PPO batch.

Deployment: the student, stateful -- `initial_state()` = zero LSTM (h, c), `step(obs_705,
carry)` = one LSTM step on the newest frame, MLP, deterministic mean; exported by tracing.

Provenance:
  RLOpt rlopt/agent/l2t/recurrent_l2t.py:413-586     collect_rollouts: per-step mixture
                                                      coin (one draw for all envs, p =
                                                      mixture_coeff x (1 - progress)), the
                                                      student LSTM advanced every step,
                                                      time-out bootstrapping, GAE
  RLOpt rlopt/agent/l2t/recurrent_l2t.py:620-837     train(): teacher PPO (per-mini-batch
                                                      advantage normalisation, unclipped value
                                                      MSE, entropy) and student
                                                      F.mse_loss(student sampled action,
                                                      stored action) on each mini-batch, two
                                                      Adam optimisers, grad clip each
  RLOpt rlopt/agent/l2t/policies.py:25-345, 653-710  RecurrentActorCriticPolicy (LSTM ->
                                                      MlpExtractor -> action net + log std),
                                                      predict_whole_sequence
  RLOpt rlopt/common/buffer.py:1744-2089             RLOptDictRecurrentReplayBuffer: GAE,
                                                      env-slice mini-batches, padded student
                                                      trajectories, LSTM state at trajectory
                                                      starts
  stable-baselines3 ActorCriticPolicy / MlpExtractor / DiagGaussianDistribution (teacher;
                                                      orthogonal init sqrt(2) / 0.01 / 1,
                                                      log std init 0, Adam eps 1e-5)
  GTLIDAR/IsaacLab@7712e943d2 rlopt_l2t_cfg.yaml     lr lin_3e-4 (linear decay to 0), 5
                                                      epochs, 5 mini-batches, entropy 0.01,
                                                      vf coef 1.0, max grad norm 1.0, clip
                                                      0.2, gae lambda 0.95, mixture_coeff
                                                      0.2, target_kl 0.01; teacher net
                                                      [512, 256, 128] ELU ortho; student
                                                      LSTM 128 + [512, 256, 128] ELU ortho
  arXiv:2402.06783 Fig. 2 caption                     teacher MLP [512, 256, 128]; student
                                                      LSTM 128 + [512, 256, 128]
  arXiv:2402.06783 Sec. III (p. 4)                    alpha_mix linear from 0 to 0.2

PPO recipe: L2T's own (above), except gamma = the task's 0.994 (config 0.99), the rollout
geometry (4096 x 60; config n_steps 12) and the iteration budget, which the task fixes. The
paper itself states no learning rate or epoch count; both come from the released config.

Deviations:
  (1) Observation layout (the environment is fixed): student input = the newest noisy
      47-float actor frame (L2T's student additionally reads base linear velocity, which
      this environment's actor frame does not carry); teacher input = the newest noise-free
      73-float privileged frame + the newest noisy actor frame (120; L2T's teacher reads the
      privileged state plus the student's noisy terms, Sec. IV-A), single step as in L2T.
  (2) Values stored for student-acted steps come from the teacher critic. The released
      collect_rollouts stores the STUDENT policy's value head there, a head no loss ever
      trains (the student loss is the imitation MSE only), so up to 20 % of the GAE
      baselines late in training would be an untrained network's output. The student
      therefore has no critic LSTM / value head here (~0.32 M dead parameters not built).
      The behaviour log-probability of student-acted steps is the student's, as released.
  (3) LSTM state at trajectory starts: zero (the state the student actually acts from after
      a reset). The released buffer stores the state BEFORE the episode-start reset, so its
      BPTT starts new episodes from the previous episode's final state.
  (4) target_kl: the released train() computes a KL-adjusted lr that it never applies (the
      linear schedule is set on every mini-batch); dropped, no effect.
  (5) The released rollout clamps actions to the environment's action-space bounds; this
      environment clips actions itself (clip_actions 18), so no policy-side clamp.
"""

_ACTOR_CRITIC_FILE = "humanoid-gym/humanoid/algo/ppo/actor_critic_custom.py"
_PPO_FILE = "humanoid-gym/humanoid/algo/ppo/ppo_custom.py"
_ROLLOUT_STORAGE_FILE = "humanoid-gym/humanoid/algo/ppo/rollout_storage_custom.py"

_ACTOR_CRITIC_CONTENT = '''\
import math
from typing import List, Tuple


def unpad_trajectories(trajectories, masks):
    """rsl_rl utils.unpad_trajectories (verbatim): padded [T, N, D] -> [T, B, D]."""
    return trajectories.transpose(1, 0)[masks.transpose(1, 0)].view(-1, trajectories.shape[0], trajectories.shape[-1]).transpose(1, 0)


# L2T networks (GTLIDAR/IsaacLab@7712e943d2 rlopt_l2t_cfg.yaml; arXiv:2402.06783 Fig. 2)
L2T_TEACHER_NET = [512, 256, 128]
L2T_STUDENT_NET = [512, 256, 128]
L2T_LSTM_HIDDEN = 128
L2T_LSTM_LAYERS = 1
L2T_LOG_STD_INIT = 0.0
L2T_TEACHER_DIM = SINGLE_PRIV_DIM + SINGLE_OBS_DIM   # privileged frame + noisy actor frame


def l2t_teacher_obs(critic_obs, obs):
    """Teacher input: newest noise-free privileged frame + newest noisy actor frame."""
    return torch.cat([critic_obs[..., -SINGLE_PRIV_DIM:], obs[..., -SINGLE_OBS_DIM:]], dim=-1)


def sb3_mlp(input_dim, net_arch):
    """stable-baselines3 MlpExtractor branch: Linear + ELU after every layer."""
    layers, last = [], input_dim
    for dim in net_arch:
        layers += [nn.Linear(last, dim), nn.ELU()]
        last = dim
    return nn.Sequential(*layers)


def sb3_ortho_init(module, gain):
    """stable-baselines3 BasePolicy.init_weights applied to every Linear of `module`."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=gain)
            if m.bias is not None:
                m.bias.data.fill_(0.0)


class L2TStudentPolicy(nn.Module):
    """Deployed student (stateful): LSTM(47 -> 128) on the newest noisy frame, MLP, mean
    action. carry = [h, c], each [layers, 1, 128]."""

    def __init__(self, lstm, pi_net, action_net):
        super().__init__()
        self.lstm = lstm
        self.pi_net = pi_net
        self.action_net = action_net

    def initial_state(self) -> List[torch.Tensor]:
        p = self.action_net.weight
        return [torch.zeros(L2T_LSTM_LAYERS, 1, L2T_LSTM_HIDDEN, device=p.device, dtype=p.dtype),
                torch.zeros(L2T_LSTM_LAYERS, 1, L2T_LSTM_HIDDEN, device=p.device, dtype=p.dtype)]

    def step(self, observations: torch.Tensor, carry: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        frame = observations[:, -SINGLE_OBS_DIM:]
        out, (h, c) = self.lstm(frame.unsqueeze(0), (carry[0], carry[1]))
        return self.action_net(self.pi_net(out.squeeze(0))), [h, c]

    def forward(self, observations):
        """First step of an episode (zero carry), for any batch size."""
        h0 = torch.zeros(L2T_LSTM_LAYERS, observations.shape[0], L2T_LSTM_HIDDEN,
                         device=observations.device, dtype=observations.dtype)
        return self.step(observations, [h0, h0.clone()])[0]


class ActorCritic(nn.Module):
    """L2T teacher (MLP actor-critic on the privileged state, stable-baselines3
    ActorCriticPolicy) and student (LSTM policy, RLOpt RecurrentActorCriticPolicy actor
    path). `self.actor` is the deployed student."""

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

        # teacher: separate policy / value MLPs (SB3 net_arch list), action net, log std, value net
        self.teacher_pi = sb3_mlp(L2T_TEACHER_DIM, L2T_TEACHER_NET)
        self.teacher_vf = sb3_mlp(L2T_TEACHER_DIM, L2T_TEACHER_NET)
        self.teacher_action = nn.Linear(L2T_TEACHER_NET[-1], num_actions)
        self.teacher_value = nn.Linear(L2T_TEACHER_NET[-1], 1)
        self.teacher_log_std = nn.Parameter(torch.ones(num_actions) * L2T_LOG_STD_INIT)
        sb3_ortho_init(self.teacher_pi, math.sqrt(2)); sb3_ortho_init(self.teacher_vf, math.sqrt(2))
        sb3_ortho_init(self.teacher_action, 0.01); sb3_ortho_init(self.teacher_value, 1.0)

        # student: LSTM -> policy MLP -> action net, log std (orthogonal init as SB3; LSTM default)
        student_pi = sb3_mlp(L2T_LSTM_HIDDEN, L2T_STUDENT_NET)
        student_action = nn.Linear(L2T_STUDENT_NET[-1], num_actions)
        sb3_ortho_init(student_pi, math.sqrt(2)); sb3_ortho_init(student_action, 0.01)
        student_lstm = nn.LSTM(SINGLE_OBS_DIM, L2T_LSTM_HIDDEN, num_layers=L2T_LSTM_LAYERS)
        self.student_log_std = nn.Parameter(torch.ones(num_actions) * L2T_LOG_STD_INIT)
        self.actor = L2TStudentPolicy(student_lstm, student_pi, student_action)

        print(f"L2T teacher policy: {self.teacher_pi} -> {self.teacher_action}")
        print(f"L2T teacher value: {self.teacher_vf} -> {self.teacher_value}")
        print(f"L2T student (deployed): {self.actor}")

        self.distribution = None
        # rollout-time student LSTM state (h, c), [layers, num_envs, 128]; not in the state dict
        self.hidden_state_a = None
        self.last_hidden_states = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @property
    def std(self):
        """Teacher action std (the runner logs it)."""
        return self.teacher_log_std.exp()

    def teacher_parameters(self):
        return (list(self.teacher_pi.parameters()) + list(self.teacher_vf.parameters())
                + list(self.teacher_action.parameters()) + list(self.teacher_value.parameters()) + [self.teacher_log_std])

    def student_parameters(self):
        return list(self.actor.parameters()) + [self.student_log_std]

    # -- recurrent state (rollout time) --
    def get_hidden_states(self, num_envs=None, device=None):
        if self.hidden_state_a is None and num_envs is not None:
            h = torch.zeros(L2T_LSTM_LAYERS, num_envs, L2T_LSTM_HIDDEN, device=device)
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
            for hidden_state in self.hidden_state_a:
                hidden_state[..., dones.bool(), :] = 0.0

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

    # -- teacher (SB3 ActorCriticPolicy) --
    def teacher_distribution(self, teacher_obs):
        mean = self.teacher_action(self.teacher_pi(teacher_obs))
        self.distribution = Normal(mean, torch.ones_like(mean) * self.teacher_log_std.exp())
        return self.distribution

    def evaluate(self, teacher_obs, **kwargs):
        return self.teacher_value(self.teacher_vf(teacher_obs))

    # -- student (RLOpt RecurrentActorCriticPolicy, actor path) --
    def student_lstm(self, frames, hidden_states, masks=None):
        """Rollout: frames [E, 47] -> latent [E, 128]. Update: padded [T, N, 47] -> [T, N, 128]
        (no unpadding here: the released student samples on the padded sequence)."""
        if masks is None:
            out, hidden = self.actor.lstm(frames.unsqueeze(0), hidden_states)
            return out.squeeze(0), hidden
        out, hidden = self.actor.lstm(frames, hidden_states)
        return out, hidden

    def student_distribution(self, latent):
        mean = self.actor.action_net(self.actor.pi_net(latent))
        self.distribution = Normal(mean, torch.ones_like(mean) * self.student_log_std.exp())
        return self.distribution

    def act(self, teacher_obs, **kwargs):
        return self.teacher_distribution(teacher_obs).sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)
'''

_PPO_CONTENT = '''\
import torch.nn.functional as F
from .actor_critic_custom import L2T_TEACHER_DIM, SINGLE_OBS_DIM, SINGLE_PRIV_DIM, l2t_teacher_obs
from .rollout_storage_custom import unpad_trajectories

# GTLIDAR/IsaacLab@7712e943d2 rlopt_l2t_cfg.yaml (RLOpt RecurrentL2T); gamma, rollout
# geometry and iteration budget are the task's.
L2T_LEARNING_RATE = 3.0e-4    # lin_3e-4: lr = 3e-4 x progress_remaining
L2T_NUM_EPOCHS = 5
L2T_NUM_MINI_BATCHES = 5      # n_batches: contiguous env slices of n_envs // 5
L2T_GAE_LAMBDA = 0.95
L2T_ENT_COEF = 0.01
L2T_VF_COEF = 1.0
L2T_CLIP_RANGE = 0.2
L2T_MAX_GRAD_NORM = 1.0
L2T_MIXTURE_COEFF = 0.2       # alpha_mix, linear from 0 (arXiv:2402.06783 Sec. III)
L2T_ADAM_EPS = 1e-5           # stable-baselines3 policy optimiser default


class PPO:
    """L2T-RL: teacher PPO + student imitation on every mini-batch, sample mixing."""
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
        self.learning_rate = L2T_LEARNING_RATE

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later
        # two optimisers, as the two SB3 policies have; `optimizer` (checkpointed) = teacher
        self.optimizer = optim.Adam(self.actor_critic.teacher_parameters(), lr=self.learning_rate, eps=L2T_ADAM_EPS)
        self.student_optimizer = optim.Adam(self.actor_critic.student_parameters(), lr=self.learning_rate, eps=L2T_ADAM_EPS)
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = L2T_CLIP_RANGE
        self.num_learning_epochs = L2T_NUM_EPOCHS
        self.num_mini_batches = L2T_NUM_MINI_BATCHES
        self.value_loss_coef = L2T_VF_COEF
        self.entropy_coef = L2T_ENT_COEF
        self.gamma = gamma
        self.lam = L2T_GAE_LAMBDA
        self.max_grad_norm = L2T_MAX_GRAD_NORM
        self.mixture_coeff = L2T_MIXTURE_COEFF
        self.num_learning_iterations = None
        self.iteration = 0
        print(f"L2T recipe: lr {self.learning_rate} linear to 0, {self.num_learning_epochs} epochs x "
              f"{self.num_mini_batches} env mini-batches, lambda {self.lam}, entropy {self.entropy_coef}, "
              f"mixture {self.mixture_coeff} (linear from 0), gamma {self.gamma}")

    def _progress_remaining(self, completed_iterations):
        total = self.num_learning_iterations or 3001
        return 1.0 - float(completed_iterations) / float(total)

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        # stored: the newest noisy frame (student input, 47), the newest privileged frame
        # (73; teacher input = both), the student LSTM state before each step
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, [SINGLE_OBS_DIM], [SINGLE_PRIV_DIM], action_shape,
                                      self.device)

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs):
        ac = self.actor_critic
        frame = obs[:, -SINGLE_OBS_DIM:]
        priv = critic_obs[:, -SINGLE_PRIV_DIM:]
        teacher_obs = l2t_teacher_obs(critic_obs, obs)
        hidden = ac.get_hidden_states(obs.shape[0], obs.device)
        self.transition.hidden_states = hidden
        # Eq. 1: one draw per control step for all envs; p = alpha_mix x (1 - progress)
        coin = torch.rand(1)[0]
        use_student = bool(coin < self.mixture_coeff * (1.0 - self._progress_remaining(self.iteration))) and self.iteration > 0
        latent, new_hidden = ac.student_lstm(frame, hidden)
        if use_student:
            dist = ac.student_distribution(latent)
        else:
            dist = ac.teacher_distribution(teacher_obs)
        actions = dist.sample()
        self.transition.actions = actions.detach()
        self.transition.actions_log_prob = dist.log_prob(actions).sum(dim=-1).detach()
        self.transition.action_mean = dist.mean.detach()
        self.transition.action_sigma = dist.stddev.detach()
        self.transition.values = ac.evaluate(teacher_obs).detach()
        ac.set_hidden_states(new_hidden)
        # need to record obs and critic_obs before env.step()
        self.transition.observations = frame
        self.transition.critic_observations = priv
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
        last_values = self.actor_critic.evaluate(l2t_teacher_obs(last_critic_obs, last_obs)).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self):
        ac = self.actor_critic
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_student_loss = 0

        # lin_3e-4, progress updated after the rollout (SB3 _update_current_progress_remaining)
        self.learning_rate = L2T_LEARNING_RATE * self._progress_remaining(self.iteration + 1)
        num_updates = 0
        generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
                for opt in (self.optimizer, self.student_optimizer):
                    for param_group in opt.param_groups:
                        param_group["lr"] = self.learning_rate
                actions_batch = batch["actions"]
                teacher_obs = torch.cat([batch["critic_obs"], batch["obs_flat"]], dim=-1)

                # teacher PPO (SB3 / RLOpt train())
                dist_t = ac.teacher_distribution(teacher_obs)
                log_prob = dist_t.log_prob(actions_batch).sum(dim=-1)
                entropy = dist_t.entropy().sum(dim=-1)
                values = ac.evaluate(teacher_obs).squeeze(-1)
                advantages = batch["advantages"].squeeze(-1)
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                value_loss = F.mse_loss(batch["returns"].squeeze(-1), values)
                ratio = torch.exp(log_prob - batch["old_actions_log_prob"].squeeze(-1))
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                entropy_loss = -torch.mean(entropy)
                loss = policy_loss + self.entropy_coef * entropy_loss + self.value_loss_coef * value_loss

                # student imitation (Eq. 3): sampled student action vs the stored action
                latent, _ = ac.student_lstm(batch["obs"], (batch["hid_a"][0], batch["hid_a"][1]), masks=batch["masks"])
                student_action = ac.student_distribution(latent).rsample()
                student_action = unpad_trajectories(student_action, batch["masks"])
                student_loss = F.mse_loss(student_action, actions_batch.detach())

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.teacher_parameters(), self.max_grad_norm)
                self.optimizer.step()

                self.student_optimizer.zero_grad()
                student_loss.backward()
                nn.utils.clip_grad_norm_(ac.student_parameters(), self.max_grad_norm)
                self.student_optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += policy_loss.item()
                mean_student_loss += student_loss.item()
                num_updates += 1

        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        self.iteration += 1
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss
'''

# Recurrent rollout storage (as in tar_lstm / dwl): the stock buffers, the student's LSTM
# state before every step, rsl_rl's recurrent mini-batch generator (also yielding the
# unpadded env slice of the observations for the teacher); advantages are NOT normalised
# over the rollout (SB3 normalises per mini-batch).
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
    """Stock rollout storage plus the student's recurrent state before every step and a
    recurrent (trajectory) mini-batch generator."""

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

    def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape, actions_shape, device='cpu'):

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

        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs

        # rnn: the student's state before each step, list (h, c) of [T, layers, E, H]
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

    def compute_returns(self, last_values, gamma, lam):
        """GAE(lambda) as in RLOptDictRecurrentReplayBuffer / SB3 (time-out bootstrapping is
        in the rewards); the advantages are normalised per mini-batch by the PPO."""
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
        self.advantages = self.returns - self.values

    def get_statistics(self):
        done = self.dones
        done[-1] = 1
        flat_dones = done.permute(1, 0, 2).reshape(-1, 1)
        done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero(as_tuple=False)[:, 0]))
        trajectory_lengths = (done_indices[1:] - done_indices[:-1])
        return trajectory_lengths.float().mean(), self.rewards.mean()

    def recurrent_mini_batch_generator(self, num_mini_batches, num_epochs=8):
        """rsl_rl RolloutStorage.reccurent_mini_batch_generator (= RLOpt get_generator):
        mini-batches of whole envs (contiguous env slices of num_envs // num_mini_batches,
        the same in every epoch); observations as padded trajectories [T, N, D] with masks
        and the student state at every trajectory start, every buffer as the env slice."""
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
                    "obs_flat": self.observations[:, start:stop],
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
