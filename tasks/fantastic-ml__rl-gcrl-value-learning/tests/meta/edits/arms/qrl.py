"""QRL: quasimetric RL (Wang et al., 2023).

Port of OGBench impls/agents/qrl.py (seohongpark/ogbench@1d41409): an IQE quasimetric
d(s, g) on 512-d latents, trained to push d(s, g_random) up (softplus shaping, as the original)
under the local constraint d(s, s') <= 1 enforced by a dual variable (LogParam, eps 0.05); a latent
dynamics model gives the actor its Q: q(s, a, g) = -d(phi(s) + f(phi(s), a), phi(g)).  Value goals
are random dataset states.  Per-setting alpha from OGBench hyperparameters.sh (the discount is
unused by QRL).
"""
import jax
import jax.numpy as jnp
import numpy as np

from gcrl_harness import MLP, GCIQEValue, LogParam

SETTINGS = {'humanoidmaze-giant-navigate-v0': 0.001, 'antmaze-large-navigate-v0': 0.001, 'humanoidmaze-medium-navigate-v0': 0.001, 'antmaze-giant-navigate-v0': 0.001, 'antmaze-large-stitch-v0': 0.003, 'antmaze-medium-stitch-v0': 0.003, 'humanoidmaze-large-stitch-v0': 0.003, 'scene-play-v0': 0.3, 'cube-double-play-v0': 0.3, 'puzzle-3x3-play-v0': 0.3}


class ValueRule:
    def __init__(self, setting, obs_dim, action_dim):
        self.alpha = SETTINGS[setting]
        self.batch_size = 1024
        self.goal_encoder = None
        self.hidden = (512, 512, 512)
        self.latent_dim = 512
        self.eps = 0.05

    def networks(self, ex_observations, ex_actions, ex_goals):
        value_def = GCIQEValue(hidden_dims=self.hidden, latent_dim=self.latent_dim, dim_per_component=8,
                               layer_norm=True)
        dynamics_def = MLP(hidden_dims=(*self.hidden, self.latent_dim), layer_norm=True)
        ex_latents = np.zeros((ex_observations.shape[0], self.latent_dim), dtype=np.float32)
        return dict(
            value=(value_def, (ex_observations, ex_goals)),
            lam=(LogParam(), ()),
            dynamics=(dynamics_def, np.concatenate([ex_latents, ex_actions], axis=-1)),
        )

    def init_params(self, params):
        return params

    def make_batch(self, data, idxs):
        goal_idxs = data.sample_goals(idxs, 0.0, 0.0, 1.0, True)
        return dict(value_goals=data.obs(goal_idxs))

    def critic_loss(self, network, batch, grad_params, rng):
        d_neg = network.select('value')(batch['observations'], batch['value_goals'], params=grad_params)
        d_pos = network.select('value')(batch['observations'], batch['next_observations'], params=grad_params)
        lam = network.select('lam')(params=grad_params)
        d_neg_loss = (100 * jax.nn.softplus(5 - d_neg / 100)).mean()
        d_pos_loss = (jax.nn.relu(d_pos - 1) ** 2).mean()
        value_loss = d_neg_loss + d_pos_loss * jax.lax.stop_gradient(lam)
        lam_loss = lam * (self.eps - jax.lax.stop_gradient(d_pos_loss))
        # latent dynamics model
        _, ob_reps, next_ob_reps = network.select('value')(
            batch['observations'], batch['next_observations'], info=True, params=grad_params)
        pred_next_ob_reps = ob_reps + network.select('dynamics')(
            jnp.concatenate([ob_reps, batch['actions']], axis=-1), params=grad_params)
        dist1 = network.select('value')(next_ob_reps, pred_next_ob_reps, is_phi=True, params=grad_params)
        dist2 = network.select('value')(pred_next_ob_reps, next_ob_reps, is_phi=True, params=grad_params)
        dynamics_loss = (dist1 + dist2).mean() / 2
        total = value_loss + lam_loss + dynamics_loss
        return total, {'value_loss': value_loss, 'lam': lam, 'd_neg_mean': d_neg.mean(),
                       'd_pos_mean': d_pos.mean(), 'dynamics_loss': dynamics_loss}

    def actor_q(self, network, observations, actions, goals):
        _, ob_reps, goal_reps = network.select('value')(observations, goals, info=True)
        pred_next_ob_reps = ob_reps + network.select('dynamics')(jnp.concatenate([ob_reps, actions], axis=-1))
        return -network.select('value')(pred_next_ob_reps, goal_reps, is_phi=True)

    def after_update(self, old_params, new_params):
        return new_params
