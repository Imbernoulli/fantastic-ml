"""CRL + dual goal representation (Park, Mann & Levine, ICLR 2026).

Port of deepindermann/dual-goal-representations@516c73b agents/crl/dual.py (rep_type bilinear):
a goal g is represented by psi(g) (256-d, mean of a two-member ensemble) taken from a bilinear
temporal-distance value V_rep(s, g) = phi(s)^T psi(g) / sqrt(256), fitted IQL-style (expectile
kappa against a separate MLP Q_rep with a Polyak target; rep goals (0.2, 0.5 geometric, 0.3),
r = 1[s = g] - 1).  Downstream: contrastive RL on the represented goals, a bilinear critic
phi'(s, a)^T psi'(psi(g)) / sqrt(512) trained with binary NCE over geometric future goals; the
actor is conditioned on stop_grad(psi(g)) (the harness's goal encoder holds psi) and maximises
the min-ensemble logit.  Per-setting (alpha, kappa, gamma) from the release's hyperparameters.sh
(the commands for the closest standard datasets).
"""
import copy

import jax
import jax.numpy as jnp
import numpy as np
import optax

from gcrl_harness import MLP, GCBilinearValue, GCValue, ema, ensemblize
import flax.linen as nn

SETTINGS = {
    # setting: (alpha, rep_expectile, discount)
    'humanoidmaze-giant-navigate-v0': (0.1, 0.9, 0.995),
    'antmaze-large-navigate-v0': (0.1, 0.9, 0.995),
    'humanoidmaze-medium-navigate-v0': (0.1, 0.9, 0.995),
    'antmaze-giant-navigate-v0': (0.1, 0.9, 0.995),
    'antmaze-large-stitch-v0': (0.1, 0.9, 0.99),
    'antmaze-medium-stitch-v0': (0.1, 0.9, 0.99),
    'humanoidmaze-large-stitch-v0': (0.1, 0.9, 0.99),
    'scene-play-v0': (3.0, 0.7, 0.99),
    'cube-double-play-v0': (3.0, 0.7, 0.99),
    'puzzle-3x3-play-v0': (3.0, 0.7, 0.99),
}
GOALREP_DIM = 256


class RepPhi(nn.Module):
    """phi half of the dual GCBilinearValue (ensemble of two MLPs); psi is the harness goal encoder."""

    hidden_dims: tuple
    latent_dim: int

    def setup(self):
        self.phi = ensemblize(MLP, 2)((*self.hidden_dims, self.latent_dim), activate_final=False, layer_norm=True)

    def __call__(self, observations):
        return self.phi(observations)


class ValueRule:
    def __init__(self, setting, obs_dim, action_dim):
        self.alpha, self.rep_expectile, self.discount = SETTINGS[setting]
        self.batch_size = 1024
        self.hidden = (512, 512, 512)
        self.latent_dim = 512
        self.tau = 0.005
        self.goal_encoder = dict(hidden_dims=self.hidden, out_dim=GOALREP_DIM, layer_norm=True, num_members=2)

    def networks(self, ex_observations, ex_actions, ex_goals):
        ex_reps = np.zeros((ex_observations.shape[0], GOALREP_DIM), dtype=np.float32)
        rep_critic_def = GCValue(hidden_dims=self.hidden, layer_norm=True, ensemble=True)
        critic_def = GCBilinearValue(hidden_dims=self.hidden, latent_dim=self.latent_dim, layer_norm=True,
                                     ensemble=True, value_exp=False)
        return dict(
            rep_phi=(RepPhi(hidden_dims=self.hidden, latent_dim=GOALREP_DIM), (ex_observations,)),
            rep_critic=(rep_critic_def, (ex_observations, ex_observations, ex_actions)),
            target_rep_critic=(copy.deepcopy(rep_critic_def), (ex_observations, ex_observations, ex_actions)),
            critic=(critic_def, (ex_observations, ex_reps, ex_actions)),
        )

    def init_params(self, params):
        params['modules_target_rep_critic'] = params['modules_rep_critic']
        return params

    def make_batch(self, data, idxs):
        value_goal_idxs = data.sample_goals(idxs, 0.0, 1.0, 0.0, True, self.discount)
        rep_goal_idxs = data.sample_goals(idxs, 0.2, 0.5, 0.3, True, self.discount)
        successes = (idxs == rep_goal_idxs).astype(float)
        return dict(value_goals=data.obs(value_goal_idxs), rep_goals=data.obs(rep_goal_idxs),
                    rep_masks=1.0 - successes, rep_rewards=successes - 1.0)

    def rep_value(self, network, observations, goals, grad_params=None):
        phi = network.select('rep_phi')(observations, params=grad_params)
        psi = network.select('goal_encoder')(goals, members=True, params=grad_params)
        return (phi * psi / jnp.sqrt(GOALREP_DIM)).sum(axis=-1)

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff ** 2)

    def critic_loss(self, network, batch, grad_params, rng):
        # dual representation (IQL on the bilinear temporal-distance value)
        q1, q2 = network.select('target_rep_critic')(batch['observations'], batch['rep_goals'], batch['actions'])
        q = jnp.minimum(q1, q2)
        v = self.rep_value(network, batch['observations'], batch['rep_goals'], grad_params)
        value_loss = self.expectile_loss(q - v, q - v, self.rep_expectile).mean()
        next_v = self.rep_value(network, batch['next_observations'], batch['rep_goals'])
        q = batch['rep_rewards'] + self.discount * batch['rep_masks'] * next_v
        q1, q2 = network.select('rep_critic')(batch['observations'], batch['rep_goals'], batch['actions'],
                                              params=grad_params)
        rep_critic_loss = ((q1 - q) ** 2 + (q2 - q) ** 2).mean()
        # downstream CRL on the (stop-gradient) represented goals
        batch_size = batch['observations'].shape[0]
        goal_reps = network.select('goal_encoder')(batch['value_goals'])
        _, phi, psi = network.select('critic')(batch['observations'], goal_reps, actions=batch['actions'],
                                               info=True, params=grad_params)
        logits = jnp.einsum('eik,ejk->ije', phi, psi) / jnp.sqrt(phi.shape[-1])
        eye = jnp.eye(batch_size)
        contrastive_loss = jax.vmap(
            lambda _logits: optax.sigmoid_binary_cross_entropy(logits=_logits, labels=eye),
            in_axes=-1, out_axes=-1,
        )(logits)
        contrastive_loss = jnp.mean(contrastive_loss)
        total = contrastive_loss + value_loss + rep_critic_loss
        return total, {'contrastive_loss': contrastive_loss, 'rep_value_loss': value_loss,
                       'rep_critic_loss': rep_critic_loss, 'rep_v_mean': v.mean()}

    def actor_q(self, network, observations, actions, goals):
        goal_reps = network.select('goal_encoder')(goals)
        q1, q2 = network.select('critic')(observations, goal_reps, actions)
        return jnp.minimum(q1, q2)

    def after_update(self, old_params, new_params):
        new_params = dict(new_params)
        new_params['modules_target_rep_critic'] = ema(old_params['modules_rep_critic'],
                                                      old_params['modules_target_rep_critic'], self.tau)
        return new_params
