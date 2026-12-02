"""TMD: temporal metric distillation (Myers et al., 2025).

Port of vivekmyers/tmd-release@69b6e35 impls/agents/tmd.py: an MRN quasimetric
d(phi(s, a), psi(g)) (8 components, 512-d latents, ensemble of two) trained with an InfoNCE
contrastive loss over geometric future goals, an action-invariance term d(psi(s), phi(s, a)) and
the T-backup (LINEX divergence between d(phi(s,a), psi(g)) and d(psi(s'), psi(g)) with discount
gamma, clipped at t, diagonal weight dw), weighted by zeta.  The actor maximises
min_ensemble -d(phi(s, a), psi(g)).
Hyperparameters from the paper (Tables 2-3, App. D): batch 256, gamma 0.995, zeta 0.1, t 5,
diagonal weight 1 or 0.5 per dataset as released; alpha = CRL's per-dataset value
("we generally found TMD to work well with similar alpha values to those used by CRL").
"""
import jax
import jax.numpy as jnp
import optax

from gcrl_harness import MLP, ensemblize
import flax.linen as nn

SETTINGS = {
    # setting: (alpha, diag_backup)
    'humanoidmaze-giant-navigate-v0': (0.1, 1.0),
    'antmaze-large-navigate-v0': (0.1, 1.0),
    'humanoidmaze-medium-navigate-v0': (0.1, 1.0),
    'antmaze-giant-navigate-v0': (0.1, 1.0),
    'antmaze-large-stitch-v0': (0.1, 0.5),
    'antmaze-medium-stitch-v0': (0.1, 0.5),
    'humanoidmaze-large-stitch-v0': (0.1, 0.5),
    'scene-play-v0': (3.0, 1.0),
    'cube-double-play-v0': (3.0, 1.0),
    'puzzle-3x3-play-v0': (3.0, 1.0),
}


class StateRepresentation(nn.Module):
    """tmd-release utils/networks.py StateRepresentation (ensemble of two MLPs)."""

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
        self.zeta = 0.1
        self.t = 5.0
        self.stopgrad_psi_backup = False
        self.stopgrad_phi_invariance = False

    def networks(self, ex_observations, ex_actions, ex_goals):
        phi_def = StateRepresentation(hidden_dims=self.hidden, latent_dim=self.latent_dim, layer_norm=True)
        psi_def = StateRepresentation(hidden_dims=self.hidden, latent_dim=self.latent_dim, layer_norm=True)
        return dict(phi=(phi_def, (ex_observations, ex_actions)), psi=(psi_def, (ex_goals,)))

    def init_params(self, params):
        return params

    def make_batch(self, data, idxs):
        goal_idxs = data.sample_goals(idxs, 0.0, 1.0, 0.0, True, self.discount)
        return dict(value_goals=data.obs(goal_idxs))

    def mrn_distance(self, x, y):
        k = self.components

        def component(x, y):
            eps = 1e-6
            d = x.shape[-1]
            mask = jnp.arange(d) < d // 2
            max_component = jnp.max(jax.nn.relu((x - y) * mask), axis=-1)
            l2_component = jnp.sqrt(jnp.square((x - y) * (1 - mask)).sum(axis=-1) + eps)
            return max_component + l2_component

        x_split = jnp.stack(jnp.split(x, k, axis=-1), axis=-1)
        y_split = jnp.stack(jnp.split(y, k, axis=-1), axis=-1)
        dists = jax.vmap(component, in_axes=(-1, -1), out_axes=-1)(x_split, y_split)
        return dists.mean(axis=-1)

    def distance(self, x, y):
        x, y = jnp.broadcast_arrays(x, y)
        return self.mrn_distance(x, y)

    def critic_loss(self, network, batch, grad_params, rng):
        batch_size = batch['observations'].shape[0]
        phi = network.select('phi')(batch['observations'], batch['actions'], params=grad_params)
        psi_s = network.select('psi')(batch['observations'], params=grad_params)
        psi_next = network.select('psi')(batch['next_observations'], params=grad_params)
        psi_g = network.select('psi')(batch['value_goals'], params=grad_params)

        dist = self.distance(phi[:, :, None], psi_g[:, None, :])
        logits = -dist / jnp.sqrt(phi.shape[-1])
        eye = jnp.eye(batch_size)
        contrastive_loss = jax.vmap(lambda _logits: optax.softmax_cross_entropy(logits=_logits.T, labels=eye))(logits)
        contrastive_loss = jnp.mean(contrastive_loss)
        if self.stopgrad_phi_invariance:
            action_dist = self.distance(psi_s, jax.lax.stop_gradient(phi))
        else:
            action_dist = self.distance(psi_s, phi)
        action_invariance_loss = jnp.mean(action_dist)

        dist_next = self.distance(psi_next[:, :, None], psi_g[:, None, :])
        if self.stopgrad_psi_backup:
            dist = self.distance(phi[:, :, None], jax.lax.stop_gradient(psi_g[:, None, :]))
        dist_next = jax.lax.stop_gradient(dist_next)
        delta = dist - dist_next
        mask = delta > self.t
        delta_clipped = jnp.where(mask, self.t, delta)
        divergence = jnp.where(mask, delta, self.discount * jnp.exp(delta_clipped) - dist)
        dw = self.diag_backup
        divergence = divergence * (1 - dw) + jnp.diagonal(divergence, axis1=1, axis2=2)[..., None] * dw
        backup_loss = jnp.mean(divergence)

        critic_loss = contrastive_loss + action_invariance_loss + self.zeta * backup_loss
        lg = jnp.mean(logits, axis=0)
        correct = jnp.argmax(lg, axis=1) == jnp.argmax(eye, axis=1)
        return critic_loss, {'contrastive_loss': contrastive_loss, 'action_invariance_loss': action_invariance_loss,
                             'backup_loss': backup_loss, 'categorical_accuracy': jnp.mean(correct),
                             'dist': dist.mean()}

    def actor_q(self, network, observations, actions, goals):
        phi = network.select('phi')(observations, actions)
        psi = network.select('psi')(goals)
        q1, q2 = -self.distance(phi, psi)
        return jnp.minimum(q1, q2)

    def after_update(self, old_params, new_params):
        return new_params
