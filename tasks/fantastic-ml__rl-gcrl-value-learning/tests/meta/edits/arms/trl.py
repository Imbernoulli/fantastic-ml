"""TRL: transitive RL, divide-and-conquer value learning (Park, Oberai et al., ICLR 2026).

Port of aoberai/trl@adfec6f agents/trl.py and its GCDataset sampler (utils/datasets.py): a
Q(s, a, g) ensemble of two MLPs with sigmoid outputs, regressed (BCE, expectile kappa 0.7) onto
the transitive target Q_bar(s, a, w) * Q_bar(w, a_w, g) for a midpoint w drawn uniformly between
s and a geometric future goal g of the same trajectory (a factor whose offset is <= 1 is replaced
by gamma^offset), with distance re-weighting (1 / (1 + d))^lambda, d = log(target) / log(gamma);
target network by Polyak 0.005.  The actor maximises min_ensemble Q (reparameterised gradients).
Transitions for the value loss are drawn from TRL's own valid set (every state but the last two
of each stored trajectory), as in the original sampler.
Per-setting (alpha, gamma, lambda) from the release's hyperparameters.sh for the closest standard
dataset; full-state goals, so no oracle distillation.
"""
import copy

import jax
import jax.numpy as jnp
import numpy as np

from gcrl_harness import GCValue, ema

SETTINGS = {
    # setting: (alpha, discount, lam)
    'humanoidmaze-giant-navigate-v0': (0.1, 0.995, 0.1),
    'antmaze-large-navigate-v0': (0.1, 0.995, 0.1),
    'humanoidmaze-medium-navigate-v0': (0.1, 0.995, 0.1),
    'antmaze-giant-navigate-v0': (0.1, 0.995, 0.1),
    'antmaze-large-stitch-v0': (0.7, 0.99, 0.0),
    'antmaze-medium-stitch-v0': (0.7, 0.99, 0.0),
    'humanoidmaze-large-stitch-v0': (0.7, 0.99, 0.0),
    'scene-play-v0': (1.0, 0.99, 1.0),
    'cube-double-play-v0': (1.0, 0.99, 1.0),
    'puzzle-3x3-play-v0': (1.0, 0.99, 1.0),
}


class ValueRule:
    def __init__(self, setting, obs_dim, action_dim):
        self.alpha, self.discount, self.lam = SETTINGS[setting]
        self.batch_size = 1024
        self.goal_encoder = None
        self.hidden = (512, 512, 512)
        self.expectile = 0.7
        self.tau = 0.005
        self._valid = None

    def networks(self, ex_observations, ex_actions, ex_goals):
        critic_def = GCValue(hidden_dims=self.hidden, layer_norm=True, ensemble=True)
        return dict(
            critic=(critic_def, (ex_observations, ex_goals, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_goals, ex_actions)),
        )

    def init_params(self, params):
        params['modules_target_critic'] = params['modules_critic']
        return params

    def _valid_idxs(self, data):
        if self._valid is None:
            cur, segs = 0, []
            for terminal_idx in data.terminal_locs:
                segs.append(np.arange(cur, terminal_idx))
                cur = terminal_idx + 1
            self._valid = np.concatenate(segs)
        return self._valid

    def make_batch(self, data, idxs):
        valid = self._valid_idxs(data)
        n = len(idxs)
        idxs = valid[np.random.randint(len(valid), size=n)]
        # value goals: geometric future state of the same trajectory (value_p_trajgoal = 1)
        random_goal_idxs = valid[np.random.randint(len(valid), size=n)]
        final_state_idxs = data.final_state_idxs(idxs)
        offsets = np.random.geometric(p=1 - self.discount, size=n)
        traj_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
        goal_idxs = np.where(np.random.rand(n) < 1.0, traj_goal_idxs, random_goal_idxs)
        goal_idxs = np.where(np.random.rand(n) < 0.0, idxs, goal_idxs)
        mid_idxs = np.random.randint(idxs, goal_idxs)
        return dict(
            trl_observations=data.obs(idxs),
            trl_actions=data.actions[idxs],
            value_goals=data.obs(goal_idxs),
            value_offsets=(goal_idxs - idxs).astype(np.float32),
            value_midpoint_offsets=(mid_idxs - idxs).astype(np.float32),
            value_midpoint_goals=data.obs(mid_idxs),
            value_midpoint_actions=data.actions[mid_idxs],
        )

    @staticmethod
    def bce_loss(pred_logit, target):
        log_pred = jax.nn.log_sigmoid(pred_logit)
        log_not_pred = jax.nn.log_sigmoid(-pred_logit)
        return -(log_pred * target + log_not_pred * (1 - target))

    def critic_loss(self, network, batch, grad_params, rng):
        obs, act = batch['trl_observations'], batch['trl_actions']
        q_logits = network.select('critic')(obs, batch['value_goals'], act, params=grad_params)
        qs = jax.nn.sigmoid(q_logits)
        first_q_logits = network.select('target_critic')(obs, batch['value_midpoint_goals'], act)
        first_q = jnp.where((batch['value_midpoint_offsets'] <= 1)[None, ...],
                            self.discount ** batch['value_midpoint_offsets'][None, ...],
                            jax.nn.sigmoid(first_q_logits))
        second_q_logits = network.select('target_critic')(batch['value_midpoint_goals'], batch['value_goals'],
                                                          batch['value_midpoint_actions'])
        second_offset = batch['value_offsets'][None, ...] - batch['value_midpoint_offsets']
        second_q = jnp.where((second_offset <= 1)[None, ...], self.discount ** second_offset[None, ...],
                             jax.nn.sigmoid(second_q_logits))
        target = first_q * second_q
        expectile_weight = jnp.where(target >= qs, self.expectile, (1 - self.expectile))
        dist = jax.lax.stop_gradient(jnp.log(target) / jnp.log(self.discount))
        dist_weight = (1 / (1 + dist)) ** self.lam
        q_loss = expectile_weight * dist_weight * self.bce_loss(q_logits, target)
        total_loss = q_loss.mean()
        return total_loss, {'q_loss': total_loss, 'q_mean': qs.mean(), 'q_max': qs.max(), 'q_min': qs.min()}

    def actor_q(self, network, observations, actions, goals):
        q1, q2 = network.select('critic')(observations, goals, actions)
        return jnp.minimum(q1, q2)

    def after_update(self, old_params, new_params):
        new_params = dict(new_params)
        new_params['modules_target_critic'] = ema(old_params['modules_critic'],
                                                  old_params['modules_target_critic'], self.tau)
        return new_params
