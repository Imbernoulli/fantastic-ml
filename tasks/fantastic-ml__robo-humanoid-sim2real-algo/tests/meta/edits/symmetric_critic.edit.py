"""`symmetric_critic` baseline: the critic sees only what the policy sees.

Pinto et al. (2017, arXiv:1710.06542) introduce the asymmetric actor-critic --
critic on the full simulator state, actor on partial observations -- and compare
it against the SYMMETRIC actor-critic, where both networks get the same partial
observation. Humanoid-Gym's stock PPO (`default`) is the asymmetric variant
(privileged 219-float critic input); this arm is the symmetric control: the value
function is conditioned on the same 705-float frame-stacked noisy proprioception
the policy receives and never sees privileged simulator state. It is what rsl_rl's
OnPolicyRunner does when `num_privileged_obs is None` (critic_obs := obs).

Reference (port): leggedrobotics/rsl_rl OnPolicyRunner -- `num_critic_obs =
self.env.num_obs` when no privileged observations are provided; the vendored
humanoid-gym runner (on_policy_runner.py:62-65) carries the same branch. The only
change to the stock class body is the critic input dimension and `evaluate()`
reading the actor observation that the harness hands it (`obs=` keyword).
PPO and rollout storage: stock (template).
"""

_ACTOR_CRITIC_FILE = "humanoid-gym/humanoid/algo/ppo/actor_critic_custom.py"

_ACTOR_CRITIC_CONTENT = '''\
class ActorCritic(nn.Module):
    """Symmetric actor-critic: value function on the policy's own observation."""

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


        mlp_input_dim_a = num_actor_obs
        # SYMMETRIC: the critic consumes the actor observation, not the privileged
        # state. num_critic_obs (219) is accepted for the harness contract and ignored.
        mlp_input_dim_c = num_actor_obs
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
        self.actor = nn.Sequential(*actor_layers)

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

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP (symmetric, on actor obs): {self.critic}")

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False


    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]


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
        self.distribution = Normal(mean, mean*0. + self.std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        actions_mean = self.actor(observations)
        return actions_mean

    def evaluate(self, critic_observations, obs=None, **kwargs):
        # The privileged `critic_observations` are deliberately unused: the value
        # function is conditioned on the policy's own (noisy, proprioceptive)
        # observation, which the harness passes as `obs=`.
        if obs is None:
            raise ValueError("symmetric critic: evaluate() needs the actor observation (obs=...)")
        value = self.critic(obs)
        return value
'''

OPS = [
    {
        "op": "replace",
        "file": _ACTOR_CRITIC_FILE,
        "start_line": 73,
        "end_line": 165,
        "content": _ACTOR_CRITIC_CONTENT,
    },
]
