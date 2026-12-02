"""`dwl` baseline: Denoising World Model Learning (Gu, Wang, Zhu, Shi, Guo, Liu, Chen;
RSS 2024, arXiv:2408.14472 v1), implemented from the paper -- the authors released no
code. Same robot (XBot-L), same simulator and same observation design as Humanoid-Gym
(both from RobotEra).

Method (Sec. IV-A, Fig. 3): a recurrent encoder (GRU) reads ONE noisy 47-float
observation frame per control step and produces a 24-d latent z_t; a decoder reconstructs
the full (privileged, noise-free) state s_t from z_t; the actor is a small MLP on z_t
alone; an asymmetric critic reads the true state s_t. Everything is trained end to end on
one loss (Eq. 5):  L = L_denoise + lambda_pi L_pi + lambda_v L_v, with
L_denoise = ||s~_t - s_t||^2 + lambda_r ||z_t||_1 (Eq. 2, deterministic, L1-sparse
latent), L_pi the clipped PPO surrogate (Eq. 3) and L_v the value loss (Eq. 4). The
policy gradient reaches the encoder (pi(a | P_Encoder(z | o<=t)), Sec. IV-A2). Recurrent
PPO: the GRU is trained by truncated BPTT over the rollout's trajectories (rsl_rl
recurrent mini-batches, hidden state carried across iterations, zeroed at episode ends).

Deployment: stateful -- `initial_state()` = zero GRU state, `step(obs_705, carry)` = one
GRU step on the newest frame of the stack, embedding, policy MLP; exported by tracing.

Architecture (Table VI, appendix p. 12):
  encoder   GRU(47 -> 256); emb Linear(256 -> 256), ELU, Linear(256 -> 24)
  decoder   Linear(24 -> 64), ELU, Linear(64 -> |s|)              (paper |s| = 184)
  actor     Linear(24 -> 48), ELU, Linear(48 -> 12)
  critic    Linear(|s| -> 512), ELU, Linear(512 -> 512), ELU, Linear(512 -> 256), ELU,
            Linear(256 -> 1)
  Deployed parameters here 307,988 (GRU 234,240 + emb 71,960 + actor 1,788); the paper
  quotes "about 320,192" for the DWL actor (Sec. V-A, p. 6).
Observation (Table I): one frame = clock (2), commands (3), joint pos (12), joint vel (12),
  angular velocity (3), orientation (3), last actions (12) = 47 -- exactly the
  environment's actor frame.
Hyperparameters (Table VIII, appendix p. 12):
  learning rate 1e-5; epochs 2; GAE lambda 0.95; entropy coefficient 0.005; clip
  c1 = 0.8, c2 = 1.2 (ratio clip 0.2); lambda_r 0.002; lambda_pi 5; lambda_v 5;
  Adam (Sec. IV-C).  Discount 0.995 -> the task's fixed 0.994; 12288 envs x 24 steps ->
  the task's fixed 4096 x 60; episode length 2400 steps -> the environment's.

Deviations (choices the paper leaves open):
  (1) State s_t = the paper's 184-float state (Table I; decoder target and critic input,
      the paper's "unified state definition"), read through the harness's opt-in full
      state (REQUEST_FULL_STATE; layout in humanoid_env_custom.py): the noise-free actor
      frame (47), base linear velocity (3), friction (1), push force + torque (6), cycle
      time (1), stance mask (2), feet movement (12), feet contact (2), body mass (1),
      current reward (1), torques (12), 96-point height scan (flat plane). One step, as
      in the paper. Choices where the paper is silent: feet movement = per-foot
      position relative to the base + linear velocity; torques divided by the joint
      torque limits; the other channels in the environment's observation scales.
  (2) Number of mini-batches: not given (Table VIII lists the batch 12288 x 24 and 2
      epochs only) -> 4, Humanoid-Gym's (same authors' released codebase) value.
  (3) Learning-rate schedule: Table VIII gives "1e-5" only -> Humanoid-Gym's KL-adaptive
      schedule (desired KL 0.01, lr in [1e-5, 1e-2], starting at 1e-5), which is what
      Humanoid-Gym runs from the same 1e-5. A fixed 1e-5 is the other reading.
  (4) Where the entropy term sits: L_DWL (Eq. 5) has no entropy term; Table VIII gives its
      coefficient 0.005. Added as -0.005 H outside lambda_pi (rsl_rl convention; 0.005 =
      5 x Humanoid-Gym's 0.001, i.e. Humanoid-Gym's loss scaled by lambda_pi = lambda_v =
      5). Inside lambda_pi would make it 0.025.
  (5) Reduction of L_denoise: ||.||^2 and ||.||_1 summed over the state / latent
      dimensions, averaged over samples (the norms as written). A per-element mean would
      weaken the reconstruction term 184x against the PPO terms. The target state is
      un-normalised beyond the fixed scales of deviation 1 (the paper does not normalise it).
  (6) Value loss: Humanoid-Gym's clipped value loss (Eq. 4 writes the plain squared
      error); max grad norm 1.0 (Humanoid-Gym; not given); action noise = Humanoid-Gym's
      state-independent std, init 1.0 (not given); GRU one layer (Table VI lists one).
"""

_ACTOR_CRITIC_FILE = "humanoid-gym/humanoid/algo/ppo/actor_critic_custom.py"
_PPO_FILE = "humanoid-gym/humanoid/algo/ppo/ppo_custom.py"
_ROLLOUT_STORAGE_FILE = "humanoid-gym/humanoid/algo/ppo/rollout_storage_custom.py"

_ACTOR_CRITIC_CONTENT = '''\
from typing import List, Tuple


def unpad_trajectories(trajectories, masks):
    """rsl_rl utils.unpad_trajectories (verbatim): padded [T, N, D] -> [T, B, D]."""
    return trajectories.transpose(1, 0)[masks.transpose(1, 0)].view(-1, trajectories.shape[0], trajectories.shape[-1]).transpose(1, 0)


# DWL architecture, arXiv:2408.14472 Table VI
DWL_RNN_HIDDEN = 256          # GRU(47 -> 256)
DWL_RNN_LAYERS = 1
DWL_EMB_HIDDEN = 256          # emb Linear(256 -> 256), ELU
DWL_LATENT_DIM = 24           # emb Linear(256 -> 24)
DWL_DECODER_HIDDEN = 64       # denoise net Linear(24 -> 64), ELU, Linear(64 -> |s|)
DWL_ACTOR_HIDDEN = 48         # policy net Linear(24 -> 48), ELU, Linear(48 -> 12)
DWL_CRITIC_HIDDEN = [512, 512, 256]
DWL_STATE_DIM = 184               # s_t = the paper's full state (Table I; deviation 1)




class DWLEncoder(nn.Module):
    """Recurrent encoder: GRU over one observation frame per step + embedding MLP."""

    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(input_size=SINGLE_OBS_DIM, hidden_size=DWL_RNN_HIDDEN, num_layers=DWL_RNN_LAYERS)
        self.emb = nn.Sequential(nn.Linear(DWL_RNN_HIDDEN, DWL_EMB_HIDDEN), nn.ELU(),
                                 nn.Linear(DWL_EMB_HIDDEN, DWL_LATENT_DIM))

    def forward(self, frames, masks=None, hidden_states=None):
        if masks is not None:
            # padded trajectories [T, N, 47] from the hidden state at each trajectory start
            out, hidden_states = self.rnn(frames, hidden_states)
            out = unpad_trajectories(out, masks)
        else:
            out, hidden_states = self.rnn(frames.unsqueeze(0), hidden_states)
            out = out.squeeze(0)
        return self.emb(out), hidden_states


class DWLPolicy(nn.Module):
    """Deployed policy (stateful): GRU encoder + policy MLP on z. carry = [h], [1, 1, 256]."""

    def __init__(self, encoder, policy_net):
        super().__init__()
        self.encoder = encoder
        self.policy_net = policy_net

    def initial_state(self) -> List[torch.Tensor]:
        p = self.policy_net[0].weight
        return [torch.zeros(DWL_RNN_LAYERS, 1, DWL_RNN_HIDDEN, device=p.device, dtype=p.dtype)]

    def step(self, observations: torch.Tensor, carry: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        frame = observations[:, -SINGLE_OBS_DIM:]
        out, h = self.encoder.rnn(frame.unsqueeze(0), carry[0])
        z = self.encoder.emb(out.squeeze(0))
        return self.policy_net(z), [h]

    def forward(self, observations):
        """First step of an episode (zero carry), for any batch size."""
        h0 = torch.zeros(DWL_RNN_LAYERS, observations.shape[0], DWL_RNN_HIDDEN,
                         device=observations.device, dtype=observations.dtype)
        return self.step(observations, [h0])[0]


class ActorCritic(nn.Module):
    """DWL encoder-decoder actor-critic. act() takes the newest observation frame
    ([E, 47] at rollout time with every env's GRU state; padded trajectories [T, N, 47]
    with masks and the states at trajectory starts in the update); evaluate() takes the
    state s_t. `self.actor` is the deployed (stateful) module, on the 705-float stack."""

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

        self.encoder = DWLEncoder()
        self.decoder = nn.Sequential(nn.Linear(DWL_LATENT_DIM, DWL_DECODER_HIDDEN), nn.ELU(),
                                     nn.Linear(DWL_DECODER_HIDDEN, DWL_STATE_DIM))
        policy_net = nn.Sequential(nn.Linear(DWL_LATENT_DIM, DWL_ACTOR_HIDDEN), nn.ELU(),
                                   nn.Linear(DWL_ACTOR_HIDDEN, num_actions))
        self.actor = DWLPolicy(self.encoder, policy_net)

        critic_layers = [nn.Linear(DWL_STATE_DIM, DWL_CRITIC_HIDDEN[0]), nn.ELU()]
        for l in range(len(DWL_CRITIC_HIDDEN) - 1):
            critic_layers += [nn.Linear(DWL_CRITIC_HIDDEN[l], DWL_CRITIC_HIDDEN[l + 1]), nn.ELU()]
        critic_layers.append(nn.Linear(DWL_CRITIC_HIDDEN[-1], 1))
        self.critic = nn.Sequential(*critic_layers)

        print(f"DWL encoder: {self.encoder}")
        print(f"DWL decoder: {self.decoder}")
        print(f"DWL actor: {policy_net}")
        print(f"DWL critic: {self.critic}")

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        self.latent = None
        # rollout-time GRU state [layers, num_envs, 256]; not part of the state dict
        self.hidden_state_a = None
        self.last_hidden_states = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    # -- recurrent state (rollout time) --
    def get_hidden_states(self, num_envs=None, device=None):
        if self.hidden_state_a is None and num_envs is not None:
            self.hidden_state_a = torch.zeros(DWL_RNN_LAYERS, num_envs, DWL_RNN_HIDDEN, device=device)
        return self.hidden_state_a

    def set_hidden_states(self, hidden_state_a):
        self.hidden_state_a = hidden_state_a

    def reset(self, dones=None):
        if self.hidden_state_a is None:
            return
        if dones is None:
            self.hidden_state_a = None
        else:
            self.hidden_state_a[..., dones.bool(), :] = 0.0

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

    def update_distribution(self, mean):
        self.distribution = Normal(mean, mean * 0. + self.std)

    def act(self, frames, masks=None, hidden_states=None, **kwargs):
        z, new_hidden = self.encoder(frames, masks, hidden_states)
        self.latent = z
        self.last_hidden_states = new_hidden
        self.update_distribution(self.actor.policy_net(z))
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def decode(self, z):
        return self.decoder(z)

    def evaluate(self, critic_observations, **kwargs):
        return self.critic(critic_observations)   # s_t (184), not the 219-float critic stack
'''

_PPO_CONTENT = '''\
from .actor_critic_custom import DWL_STATE_DIM, SINGLE_OBS_DIM

# arXiv:2408.14472 Table VIII; gamma / rollout geometry / iteration budget are the task's.
DWL_LEARNING_RATE = 1.0e-5
DWL_SCHEDULE = "adaptive"     # deviation 3 (Humanoid-Gym's schedule from the same 1e-5)
DWL_DESIRED_KL = 0.01
DWL_NUM_LEARNING_EPOCHS = 2
DWL_NUM_MINI_BATCHES = 4      # deviation 2 (not given; Humanoid-Gym's)
DWL_LAM = 0.95                # GAE discount factor
DWL_ENTROPY_COEF = 0.005
DWL_CLIP_PARAM = 0.2          # c1 = 0.8, c2 = 1.2
DWL_LAMBDA_R = 0.002          # L1 regularisation of the latent
DWL_LAMBDA_PI = 5.0           # policy coefficient
DWL_LAMBDA_V = 5.0            # value coefficient
DWL_MAX_GRAD_NORM = 1.0       # not given; Humanoid-Gym's


class PPO:
    """Recurrent PPO with the DWL loss L = L_denoise + lambda_pi L_pi + lambda_v L_v."""
    actor_critic: ActorCritic
    REQUEST_FULL_STATE = True     # s_t = the paper's 184-float state (deviation 1)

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
        # DWL's optimisation recipe; only gamma comes from the task config.
        self.desired_kl = DWL_DESIRED_KL
        self.schedule = DWL_SCHEDULE
        self.learning_rate = DWL_LEARNING_RATE

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=self.learning_rate)
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = DWL_CLIP_PARAM
        self.num_learning_epochs = DWL_NUM_LEARNING_EPOCHS
        self.num_mini_batches = DWL_NUM_MINI_BATCHES
        self.value_loss_coef = DWL_LAMBDA_V
        self.policy_loss_coef = DWL_LAMBDA_PI
        self.entropy_coef = DWL_ENTROPY_COEF
        self.gamma = gamma
        self.lam = DWL_LAM
        self.max_grad_norm = DWL_MAX_GRAD_NORM
        self.use_clipped_value_loss = True
        self.num_learning_iterations = None
        print(f"DWL PPO recipe: lr {self.learning_rate} ({self.schedule}), {self.num_learning_epochs} epochs x "
              f"{self.num_mini_batches} mini-batches, lambda {self.lam}, entropy {self.entropy_coef}, "
              f"lambda_pi {self.policy_loss_coef}, lambda_v {self.value_loss_coef}, lambda_r {DWL_LAMBDA_R}, gamma {self.gamma}")

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        # stored: the newest noisy frame (47), the state s_t (184), the GRU state before each step
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, [SINGLE_OBS_DIM], [DWL_STATE_DIM], action_shape,
                                      self.device)

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs, full_state=None):
        frame = obs[:, -SINGLE_OBS_DIM:]
        state = full_state
        hidden = self.actor_critic.get_hidden_states(obs.shape[0], obs.device)
        self.transition.hidden_states = hidden
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act(frame, hidden_states=hidden).detach()
        self.transition.values = self.actor_critic.evaluate(state).detach()
        self.actor_critic.set_hidden_states(self.actor_critic.last_hidden_states)
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = frame
        self.transition.critic_observations = state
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

    def compute_returns(self, last_critic_obs, last_obs=None, full_state=None):
        last_values = self.actor_critic.evaluate(full_state).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_denoise_loss = 0

        generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
                obs_batch, masks_batch, hid_batch = batch["obs"], batch["masks"], batch["hid_a"][0]
                state_batch, actions_batch = batch["critic_obs"], batch["actions"]
                old_mu_batch, old_sigma_batch = batch["old_mu"], batch["old_sigma"]

                self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_batch)
                z_batch = self.actor_critic.latent
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(state_batch)
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy

                # KL (Humanoid-Gym's adaptive schedule)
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

                # Surrogate loss (Eq. 3)
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(batch["old_actions_log_prob"], -1))
                advantages = torch.squeeze(batch["advantages"], -1)
                surrogate = -advantages * ratio
                surrogate_clipped = -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss (Eq. 4)
                target_values_batch, returns_batch = batch["values"], batch["returns"]
                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                    self.clip_param)
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                # Denoising loss (Eq. 2): reconstruct the true state, L1-sparse latent
                state_tilde = self.actor_critic.decode(z_batch)
                denoise_loss = ((state_tilde - state_batch).pow(2).sum(dim=-1).mean()
                                + DWL_LAMBDA_R * z_batch.abs().sum(dim=-1).mean())

                # Eq. 5
                loss = (denoise_loss + self.policy_loss_coef * surrogate_loss + self.value_loss_coef * value_loss
                        - self.entropy_coef * entropy_batch.mean())

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                mean_denoise_loss += denoise_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss
'''

# Recurrent rollout storage (as in tar_lstm, without the successor slot): the stock
# buffers, the actor's recurrent state before every step and rsl_rl's recurrent
# mini-batch generator.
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
    """Stock rollout storage plus the actor's recurrent state before every step and a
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
