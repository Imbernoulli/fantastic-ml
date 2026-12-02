"""`pvp` baseline: Proprioceptive-Privileged contrastive representations (Yuan et al.,
CVPR 2026, arXiv:2512.13093), ported from the authors' code (myismyname/SRL4Humanoid
@ 0845074).

Method: an asymmetric PPO actor-critic whose policy encoder f is shaped by an auxiliary
SimSiam-style objective between two views of the same state: the proprioceptive view
s~ = [o_t, 0] (the privileged slot zero-masked, which is exactly what the deployed policy
sees) and the full view s = [o_t, p_t] (the slot filled with the privileged state). Both
views go through the SAME policy encoder; a predictor h (Linear-BN-ReLU-Linear) maps each
embedding to the other's, with stop-gradient on the target and a symmetric negative
cosine loss (paper Eq. 3-4). L = L_PPO + lambda * L_PvP (Eq. 5), computed on every PPO
mini-batch (synchronised updates). The value network reads the privileged state.

Provenance (reference = SRL4Humanoid @ 0845074):
  srl4humanoid/pvp.py:15-112                 PvP module: predictor Linear(d, 512, bias=False),
                                             BatchNorm1d(512), ReLU, Linear(512, d); key view =
                                             cat(obs[:, :-P], priv); normalised symmetric cosine
                                             loss with detached targets, x loss_coef (verbatim)
  rsl_rl_lib/rsl_rl/modules/actor_critic.py:15-130
                                             actor_encoder Linear(in,512)-ELU-Linear(512,256)-ELU-
                                             Linear(256,128), actor head Linear(128,128)-ELU-
                                             Linear(128,a); value_encoder / critic head likewise
                                             on the privileged observation; log-std noise
                                             (BasePPORunnerCfg noise_std_type "log")
  rsl_rl_lib/rsl_rl/algorithms/ppo_srl.py:120-125, 375-392
                                             one Adam over policy + predictor parameters; SRL loss
                                             added on every mini-batch while srl_step <=
                                             srl_time_prop, every srl_interval updates, on the rows
                                             selected by rand < srl_data_prop; grad-norm clip on
                                             the policy parameters only
  scripts/rsl_rl/wrappers.py:29-52           zero padding of the actor observation (the deployed
                                             policy's privileged slot is zeros)
  run.sh (ppo_pvp)                           pvp_hidden_dim 512, pvp_loss_coef 0.5, srl_data_prop
                                             2.0 (all rows), srl_time_prop 50000, srl_interval 1

Deviations:
  (1) PPO recipe = the task's fixed Humanoid-Gym recipe (lr 1e-5 adaptive in [1e-5, 1e-2],
      2 epochs x 4 mini-batches, entropy 0.001, gamma 0.994, lambda 0.9, clip 0.2, max grad
      norm 1.0) -- task protocol, identical for every arm -- not SRL4Humanoid's IsaacLab recipe
      (lr 1e-3, 5 epochs, entropy 0.01, gamma 0.99, lambda 0.95).
  (2) The privileged slot follows the PAPER (Eq. 2: the privileged state, zero-masked in the
      proprioceptive view, of the SAME time step): here the 26 privileged-only floats of the
      newest privileged frame (q - q_ref, base linear velocity, push force/torque, friction,
      mass, stance and contact masks). The released G1 wrapper fills a 15-float slot with
      critic_obs[:, :15] (on G1's critic layout: angular velocity, gravity, command and six
      joint positions -- not privileged) and takes it from the post-step observation
      (infos after env.step, i.e. time t+1); both are taken to be artefacts of that release.
  (3) Actor input = the environment's 15-frame stack (705) + the 26-float slot; the paper's
      velocity task stacks 5 frames of its own observation. The value network reads the
      environment's privileged critic observation (3 frames, 219).
  Equivalence (same weights, same inputs, SRL4Humanoid modules imported from 0845074): policy
  mean, value, action log-prob, PvP loss and encoder gradients identical (max |diff| 0).
"""

_ACTOR_CRITIC_FILE = "humanoid-gym/humanoid/algo/ppo/actor_critic_custom.py"
_PPO_FILE = "humanoid-gym/humanoid/algo/ppo/ppo_custom.py"

_ACTOR_CRITIC_CONTENT = '''\
# PvP's privileged slot: the privileged-only channels of ONE privileged frame
# (q - q_ref, base linear velocity, push force/torque, friction, mass, stance, contact).
PVP_PRIV_INDICES = (list(range(PRIV_Q_DIFF.start, PRIV_LIN_VEL.stop))
                    + list(range(PRIV_PUSH_FORCE.start, SINGLE_PRIV_DIM)))
PVP_PART_SIZE = len(PVP_PRIV_INDICES)     # 26


def pvp_privileged_part(critic_obs):
    """Privileged slot of the NEWEST privileged frame (same time step as the actor obs)."""
    frame = critic_obs[:, -SINGLE_PRIV_DIM:]
    idx = torch.as_tensor(PVP_PRIV_INDICES, device=critic_obs.device)
    return frame.index_select(1, idx)


class PvPPolicy(nn.Module):
    """Deployed policy: actor head(actor_encoder([o_t, zeros(P)]))."""

    def __init__(self, actor_encoder, actor_head, pad_size):
        super().__init__()
        self.actor_encoder = actor_encoder
        self.actor_head = actor_head
        self.pad_size = pad_size

    def forward(self, observations):
        padded = torch.cat([observations, observations.new_zeros(observations.shape[0], self.pad_size)], dim=-1)
        return self.actor_head(self.actor_encoder(padded))


class ActorCritic(nn.Module):
    """SRL4Humanoid ActorCritic (actor/value encoders + heads, log-std), with the PvP
    zero-padded actor input."""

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

        self.pvp_part_size = PVP_PART_SIZE
        mlp_input_dim_a = num_actor_obs + self.pvp_part_size
        mlp_input_dim_c = num_critic_obs
        self.action_dim = num_actions

        self.actor_encoder = nn.Sequential(
            nn.Linear(mlp_input_dim_a, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
        )
        self.actor_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, num_actions),
        )
        self.actor = PvPPolicy(self.actor_encoder, self.actor_head, self.pvp_part_size)

        self.value_encoder = nn.Sequential(
            nn.Linear(mlp_input_dim_c, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
        )
        self.critic = nn.Sequential(
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

        print(f"Actor encoder: {self.actor_encoder}")
        print(f"Actor head: {self.actor_head}")
        print(f"Value encoder: {self.value_encoder}")
        print(f"Critic head: {self.critic}")

        # Action noise (noise_std_type "log")
        self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @property
    def std(self):
        return torch.exp(self.log_std)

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

    def update_distribution(self, observations):
        mean = self.actor(observations)
        std = torch.exp(self.log_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate(self, critic_observations, **kwargs):
        return self.critic(self.value_encoder(critic_observations))
'''

_PPO_CONTENT = '''\
import torch.nn.functional as F
from .actor_critic_custom import pvp_privileged_part

# SRL4Humanoid run.sh (ppo_pvp) / scripts/rsl_rl/process.py defaults
PVP_CFG = {
    "pvp_hidden_dim": 512,
    "pvp_loss_coef": 0.5,
    "srl_data_prop": 2.0,
    "srl_time_prop": 50000,
    "srl_interval": 1,
}


class PvP(nn.Module):
    """SRL4Humanoid srl4humanoid/pvp.py PvP (verbatim maths)."""

    def __init__(self, encoder_online, srl_cfg):
        super().__init__()
        self.encoder_online = encoder_online
        self.loss_coef = srl_cfg["pvp_loss_coef"]
        self.hidden_dim = srl_cfg["pvp_hidden_dim"]
        out_features = self.encoder_online[-1].out_features
        self.predictor = nn.Sequential(
            nn.Linear(out_features, self.hidden_dim, bias=False),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, out_features),
        )
        self.params = list(self.predictor.parameters())

    def compute_loss(self, proprioceptive_obs, privileged_obs):
        x_q = proprioceptive_obs
        pvp_part_dim = privileged_obs.shape[-1]
        x_k = torch.cat((torch.clone(proprioceptive_obs[:, :-pvp_part_dim]), privileged_obs), dim=-1)
        z1 = self.encoder_online(x_q)
        z2 = self.encoder_online(x_k)
        p1 = self.predictor(z1)
        p2 = self.predictor(z2)
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        p1 = F.normalize(p1, dim=1)
        p2 = F.normalize(p2, dim=1)
        loss = -(F.cosine_similarity(p1, z2.detach()).mean() +
                 F.cosine_similarity(p2, z1.detach()).mean()) * 0.5
        return loss * self.loss_coef


class PPO:
    """The task's PPO step plus PvP's auxiliary loss (SRL4Humanoid SrlPPO, ppo_pvp)."""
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

        # SRL module: the online encoder is the policy encoder; one Adam over both
        self.srl_cfg = dict(PVP_CFG)
        self.srl = PvP(self.actor_critic.actor_encoder, self.srl_cfg).to(self.device)
        self.srl_step = 0
        params = [
            {"params": self.actor_critic.parameters()},
            {"params": self.srl.params},
        ]
        self.optimizer = optim.Adam(params, lr=learning_rate)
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

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device)

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs):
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
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_srl_loss = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \\
            old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch in generator:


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

                # PvP loss (ppo_srl.py: synchronised with the RL mini-batches)
                if self.srl_step <= self.srl_cfg["srl_time_prop"] and self.srl_step % self.srl_cfg["srl_interval"] == 0:
                    mask = torch.rand(obs_batch.shape[0], device=self.device) < self.srl_cfg["srl_data_prop"]
                    padded_obs = torch.cat([obs_batch, obs_batch.new_zeros(obs_batch.shape[0], self.actor_critic.pvp_part_size)], dim=-1)
                    srl_loss = self.srl.compute_loss(proprioceptive_obs=padded_obs[mask],
                                                     privileged_obs=pvp_privileged_part(critic_obs_batch)[mask])
                    loss = loss + srl_loss
                else:
                    srl_loss = torch.scalar_tensor(0.0)

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                mean_srl_loss += srl_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        self.storage.clear()
        self.srl_step += 1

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
