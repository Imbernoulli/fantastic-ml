"""MQE: multistep quasimetric estimation (Zheng et al., ICLR 2026).

Port of WJ2003B/mqe-release@04c2697 impls/agents/mqe.py and its GCDataset waypoint sampler
(impls/utils/datasets.py): an MRN quasimetric d(phi(s, a), psi(g)) (8 components, 512-d latents,
ensemble of two; distances scaled by 1/sqrt(512)) fitted with a multistep backup -- a LINEX
(Bregman) divergence between d(phi(s, a), psi(g)) and d(psi(w), psi(g)) + k * (-log gamma) for a
waypoint w that is either s' (probability 0.2) or a geometric(lambda = 0.95) future state k steps
ahead, capped at the value goal (a geometric(gamma = 0.995) future state) -- with diagonal weight
dw, plus the action-invariance term (exp(-d(psi(s), phi(s, a))) - 1)^2.  The actor maximises
min_ensemble -d(phi(s, a), psi(g)).
Hyperparameters from the paper (Table 2: batch 256, gamma 0.995, lambda 0.95, next-state
probability 0.2; Table 3: alpha) and the release (t 5; diag_backup, which the paper does not
tabulate, follows the release's guidance "0.2-0.4 for locomotion tasks, 0.5-1 for manipulation
tasks": its default 0.5 on the two locomotion settings, 1.0 on the manipulation setting).
"""
import jax
import jax.numpy as jnp
import numpy as np

from gcrl_harness import MLP, ensemblize
import flax.linen as nn

SETTINGS = {
    # setting: (alpha, diag_backup)
    'humanoidmaze-giant-navigate-v0': (0.01, 0.5),
    'antmaze-large-navigate-v0': (0.01, 0.5),
    'humanoidmaze-medium-navigate-v0': (0.01, 0.5),
    'antmaze-giant-navigate-v0': (0.01, 0.5),
    'antmaze-large-stitch-v0': (0.03, 0.5),
    'antmaze-medium-stitch-v0': (0.03, 0.5),
    'humanoidmaze-large-stitch-v0': (0.03, 0.5),
    'scene-play-v0': (1.0, 1.0),
    'cube-double-play-v0': (1.0, 1.0),
    'puzzle-3x3-play-v0': (1.0, 1.0),
}


class StateRepresentation(nn.Module):
    """mqe-release utils/networks.py StateRepresentation (ensemble of two MLPs)."""

    hidden_dims: tuple
    latent_dim: int
    layer_norm: bool = True

    def setup(self):
        mlp_module = ensemblize(MLP, 2)
        self.phi = mlp_module((*self.hidden_dims, self.latent_dim), activate_final=False, layer_norm=self.layer_norm)

    def __call__(self, observations, actions=None):
        phi_inputs = observations if actions is None else jnp.concatenate([observations, actions], axis=-1)
        return self.phi(phi_inputs)


class ValueRule:
    def __init__(self, setting, obs_dim, action_dim):
        self.alpha, self.diag_backup = SETTINGS[setting]
        self.batch_size = 256
        self.goal_encoder = None
        self.hidden = (512, 512, 512)
        self.latent_dim = 512
        self.components = 8
        self.discount = 0.995
        self.lambda_ = 0.95
        self.next_state_sample = 0.2
        self.t = 5.0

    def networks(self, ex_observations, ex_actions, ex_goals):
        phi_def = StateRepresentation(hidden_dims=self.hidden, latent_dim=self.latent_dim, layer_norm=True)
        psi_def = StateRepresentation(hidden_dims=self.hidden, latent_dim=self.latent_dim, layer_norm=True)
        return dict(phi=(phi_def, (ex_observations, ex_actions)), psi=(psi_def, (ex_goals,)))

    def init_params(self, params):
        return params

    @staticmethod
    def _sample_traj_goals(data, idxs, discount):
        """mqe-release GCDataset.sample_goals(..., return_offset=True) with value goals (0, 1, 0), geometric."""
        batch_size = len(idxs)
        random_goal_idxs = data.random_idxs(batch_size)
        final_state_idxs = data.final_state_idxs(idxs)
        offsets = np.random.geometric(p=1 - discount, size=batch_size)
        middle_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
        offsets = np.minimum(offsets, final_state_idxs - idxs)
        p_curgoal, p_trajgoal = 0.0, 1.0
        goal_idxs = np.where(np.random.rand(batch_size) < p_trajgoal / (1.0 - p_curgoal + 1e-6),
                             middle_goal_idxs, random_goal_idxs)
        cur_goal_mask = np.random.rand(batch_size) < p_curgoal
        goal_idxs = np.where(cur_goal_mask, idxs, goal_idxs)
        offsets = np.where(cur_goal_mask, 0, offsets)
        return goal_idxs, offsets

    def make_batch(self, data, idxs):
        value_goal_idxs, value_offsets = self._sample_traj_goals(data, idxs, self.discount)
        mid_idxs, mid_offsets = self._sample_traj_goals(data, idxs, self.lambda_)
        mid_idxs = np.where(mid_idxs < value_goal_idxs, mid_idxs, value_goal_idxs)
        mid_offsets = np.where(value_offsets < mid_offsets, value_offsets, mid_offsets)
        return dict(value_goals=data.obs(value_goal_idxs),
                    intermediate_value_goals=data.obs(mid_idxs),
                    intermediate_value_goals_offsets=mid_offsets.astype(np.float32))

    def mrn_distance(self, x, y):
        k = self.components

        def component(x, y):
            eps = 1e-8
            d = x.shape[-1]
            mask = jnp.arange(d) < d // 2
            max_component = jax.nn.relu(jnp.max((x - y) * mask, axis=-1))
            l2_component = jnp.linalg.norm((x - y) * (1 - mask) + eps, axis=-1)
            return max_component + l2_component

        x_split = jnp.stack(jnp.split(x, k, axis=-1), axis=-1)
        y_split = jnp.stack(jnp.split(y, k, axis=-1), axis=-1)
        dists = jax.vmap(component, in_axes=(-1, -1), out_axes=-1)(x_split, y_split)
        return dists.mean(axis=-1) / jnp.sqrt(x.shape[-1])

    def critic_loss(self, network, batch, grad_params, rng):
        batch_size = batch['observations'].shape[0]
        key = jax.random.PRNGKey(rng[1])
        use_next_state = jax.random.bernoulli(key, p=self.next_state_sample, shape=(batch_size,))
        use_next_state_mask = jnp.reshape(use_next_state, (batch_size, *[1] * (len(batch['observations'].shape) - 1)))
        intermediate_value_goals = jnp.where(use_next_state_mask, batch['next_observations'],
                                             batch['intermediate_value_goals'])

        phi = network.select('phi')(batch['observations'], batch['actions'], params=grad_params)
        psi_s = network.select('psi')(batch['observations'], params=grad_params)
        psi_next = network.select('psi')(intermediate_value_goals, params=grad_params)
        psi_g = network.select('psi')(batch['value_goals'], params=grad_params)

        dist = self.mrn_distance(phi[:, :, None], psi_g[:, None, :])
        dist_next = self.mrn_distance(psi_next[:, :, None], psi_g[:, None, :])
        action_dist = self.mrn_distance(psi_s, phi)
        action_invariance_loss = jnp.mean(jnp.square(jnp.exp(-action_dist) - 1))

        dist_next = jax.lax.stop_gradient(dist_next)
        t, gamma, dw = self.t, self.discount, self.diag_backup
        delta = dist - dist_next
        mask = delta > t
        delta_clipped = jnp.where(mask, t, delta)
        one_step = jnp.where(use_next_state_mask.reshape(batch_size), 1.0,
                             batch['intermediate_value_goals_offsets'])[None, :, None]
        s = gamma ** one_step
        divergence = jnp.where(mask, delta, s * jnp.exp(delta_clipped) - dist)
        diag = jnp.diagonal(divergence, axis1=1, axis2=2)[..., None] * dw
        divergence = divergence * (1 - dw) + diag
        backup_loss = jnp.mean(divergence)

        critic_loss = backup_loss + action_invariance_loss
        eye = jnp.eye(batch_size)
        logits = jnp.mean(-dist, axis=0)
        correct = jnp.argmax(logits, axis=1) == jnp.argmax(eye, axis=1)
        return critic_loss, {'backup_loss': backup_loss, 'action_invariance_loss': action_invariance_loss,
                             'categorical_accuracy': jnp.mean(correct), 'dist': dist.mean()}

    def actor_q(self, network, observations, actions, goals):
        phi = network.select('phi')(observations, actions)
        psi_g = network.select('psi')(goals)
        q1, q2 = -self.mrn_distance(phi, psi_g)
        return jnp.minimum(q1, q2)

    def after_update(self, old_params, new_params):
        return new_params
