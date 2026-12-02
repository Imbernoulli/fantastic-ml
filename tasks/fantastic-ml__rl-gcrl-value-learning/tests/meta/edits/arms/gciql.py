"""GCIQL: goal-conditioned implicit Q-learning (one-step TD with an expectile value).

Port of OGBench impls/agents/gciql.py (seohongpark/ogbench@1d41409): Q(s, a, g) ensemble of two
MLPs, V(s, g) fitted by expectile regression (kappa 0.9) on min target Q, Q regressed on
r + gamma * m * V(s', g) with r = 1[s = g] - 1, m = 1 - 1[s = g]; value goals (cur, geom-traj,
random) = (0.2, 0.5, 0.3); target critic by Polyak 0.005 from the pre-update parameters.
Per-setting alpha / discount from OGBench hyperparameters.sh.
"""
import copy

import jax
import jax.numpy as jnp

from gcrl_harness import GCValue, ema

SETTINGS = {
    # setting: (alpha, discount), one entry per OGBench environment (see the task description)
    'humanoidmaze-giant-navigate-v0': (0.1, 0.995),
    'antmaze-large-navigate-v0': (0.1, 0.99),
    'humanoidmaze-medium-navigate-v0': (0.1, 0.995),
    'antmaze-giant-navigate-v0': (0.1, 0.995),
    'antmaze-large-stitch-v0': (0.3, 0.99),
    'antmaze-medium-stitch-v0': (0.3, 0.99),
    'humanoidmaze-large-stitch-v0': (0.3, 0.995),
    'scene-play-v0': (1.0, 0.99),
    'cube-double-play-v0': (1.0, 0.99),
    'puzzle-3x3-play-v0': (1.0, 0.99),
}


class ValueRule:
    def __init__(self, setting, obs_dim, action_dim):
        self.alpha, self.discount = SETTINGS[setting]
        self.batch_size = 1024
        self.goal_encoder = None
        self.hidden = (512, 512, 512)
        self.expectile = 0.9
        self.tau = 0.005
        self.p_cur, self.p_traj, self.p_rand = 0.2, 0.5, 0.3

    def networks(self, ex_observations, ex_actions, ex_goals):
        value_def = GCValue(hidden_dims=self.hidden, layer_norm=True, ensemble=False)
        critic_def = GCValue(hidden_dims=self.hidden, layer_norm=True, ensemble=True)
        return dict(
            value=(value_def, (ex_observations, ex_goals)),
            critic=(critic_def, (ex_observations, ex_goals, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_goals, ex_actions)),
        )

    def init_params(self, params):
        params['modules_target_critic'] = params['modules_critic']
        return params

    def make_batch(self, data, idxs):
        goal_idxs = data.sample_goals(idxs, self.p_cur, self.p_traj, self.p_rand, True, self.discount)
        successes = (idxs == goal_idxs).astype(float)
        return dict(value_goals=data.obs(goal_idxs), masks=1.0 - successes, rewards=successes - 1.0)

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff ** 2)

    def critic_loss(self, network, batch, grad_params, rng):
        # value loss
        q1, q2 = network.select('target_critic')(batch['observations'], batch['value_goals'], batch['actions'])
        q = jnp.minimum(q1, q2)
        v = network.select('value')(batch['observations'], batch['value_goals'], params=grad_params)
        value_loss = self.expectile_loss(q - v, q - v, self.expectile).mean()
        # critic loss
        next_v = network.select('value')(batch['next_observations'], batch['value_goals'])
        q = batch['rewards'] + self.discount * batch['masks'] * next_v
        q1, q2 = network.select('critic')(batch['observations'], batch['value_goals'], batch['actions'],
                                          params=grad_params)
        critic_loss = ((q1 - q) ** 2 + (q2 - q) ** 2).mean()
        return value_loss + critic_loss, {'value_loss': value_loss, 'critic_loss': critic_loss,
                                          'v_mean': v.mean(), 'q_mean': q.mean()}

    def actor_q(self, network, observations, actions, goals):
        q1, q2 = network.select('critic')(observations, goals, actions)
        return jnp.minimum(q1, q2)

    def after_update(self, old_params, new_params):
        new_params = dict(new_params)
        new_params['modules_target_critic'] = ema(old_params['modules_critic'],
                                                  old_params['modules_target_critic'], self.tau)
        return new_params
