"""Fixed harness for offline goal-conditioned value learning (read-only).

Everything here is held fixed for every value-learning rule:

  * the offline dataset (OGBench compact format, loaded with numpy only) and its trajectory
    bookkeeping (``GCData``);
  * the actor-goal relabelling (``sample_actor_goals``: uniform future states of the same
    trajectory, mixed with random dataset states on some datasets -- the setting decides);
  * the actor: ``GCActor`` (an MLP of width 512 x 3, GELU, constant unit std), conditioned on
    ``[s, g]`` or, if the rule declares a goal encoder, on ``[s, stop_grad(enc(g))]``;
  * policy extraction: DDPG+BC,
        L_actor = -mean(q) / stop_grad(mean|q| + 1e-6) - alpha * mean(log pi(a_data | s, g)),
    where ``q = rule.actor_q(network, s, clip(mode(pi(s, g)), -1, 1), g)`` uses the critic's
    stored parameters (no gradient into the critic) and ``alpha`` is the rule's BC coefficient;
  * one Adam optimiser (lr 3e-4) over every parameter, 1M gradient steps, one batch per step;
  * the exported checkpoints (actor + optional goal encoder at 80 / 90 / 100 % of training),
    which are all the evaluation ever sees.

The value-learning rule lives in value_rule.py (see its header for the interface).
"""
import os
import random
import time

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field  # noqa: F401  (re-exported)
from utils.networks import (  # noqa: F401  (re-exported for value rules)
    MLP,
    GCActor,
    GCBilinearValue,
    GCIQEValue,
    GCMRNValue,
    GCValue,
    LengthNormalize,
    LogParam,
    Param,
    default_init,
    ensemblize,
)

ACTOR_HIDDEN_DIMS = (512, 512, 512)
LEARNING_RATE = 3e-4
TRAIN_STEPS = 1_000_000
SAVE_FRACTIONS = (0.8, 0.9, 1.0)
MAX_BATCH_SIZE = 1024
RESERVED_MODULES = ('actor', 'goal_encoder')
# limits of the optional goal encoder (it feeds the deployed actor)
ENC_MAX_MEMBERS = 4
ENC_MAX_LAYERS = 6
ENC_MAX_WIDTH = 1024


class GCData:
    """Read-only view of an offline goal-conditioned dataset (OGBench compact format).

    Arrays (numpy, not writable): ``observations`` (N, obs_dim), ``actions`` (N, act_dim),
    ``terminals`` (N,), ``valids`` (N,).  Following OGBench's compact format, the last state of
    each trajectory is stored but is not a valid transition start (valids = 0 there) and
    ``terminals`` is 1 on the last two states of every trajectory, so
    ``observations[i + 1]`` is the next state of every valid ``i``.

    ``valid_idxs``: indices that start a transition; ``terminal_locs``: positions with
    terminals = 1; ``initial_locs``: OGBench's trajectory starts (kept for parity with its
    GCDataset); ``final_state_idxs(idxs)``: the last valid state of each index's trajectory.
    """

    @classmethod
    def view(cls, other):
        """A second instance sharing the (read-only) arrays: the rule gets its own object."""
        v = cls.__new__(cls)
        v.__dict__.update(other.__dict__)
        return v

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            obs = f['observations'][...].astype(np.float32, copy=False)
            act = f['actions'][...].astype(np.float32, copy=False)
            term = f['terminals'][...].astype(np.float32)
        valids = 1.0 - term
        new_term = np.concatenate([term[1:], [1.0]])
        term = np.minimum(term + new_term, 1.0).astype(np.float32)
        self.observations = obs
        self.actions = act
        self.terminals = term
        self.valids = valids.astype(np.float32)
        for a in (self.observations, self.actions, self.terminals, self.valids):
            a.setflags(write=False)
        self.size = len(obs)
        (self.valid_idxs,) = np.nonzero(self.valids > 0)
        (self.terminal_locs,) = np.nonzero(self.terminals > 0)
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])
        assert self.terminal_locs[-1] == self.size - 1
        self.valid_idxs.setflags(write=False)
        self.terminal_locs.setflags(write=False)
        self.initial_locs.setflags(write=False)
        self.obs_dim = obs.shape[-1]
        self.action_dim = act.shape[-1]

    def random_idxs(self, n, rs=np.random):
        """``n`` uniformly random valid transition indices (np.random, as OGBench)."""
        return self.valid_idxs[rs.randint(len(self.valid_idxs), size=n)]

    def final_state_idxs(self, idxs):
        return self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]

    def obs(self, idxs):
        return self.observations[idxs]

    def next_obs(self, idxs):
        return self.observations[np.minimum(idxs + 1, self.size - 1)]

    def sample_goals(self, idxs, p_curgoal, p_trajgoal, p_randomgoal, geom_sample, discount=0.99, rs=np.random):
        """OGBench GCDataset.sample_goals: current state / future state of the same trajectory
        (geometric with parameter 1 - discount, or uniform) / random dataset state."""
        assert np.isclose(p_curgoal + p_trajgoal + p_randomgoal, 1.0)
        batch_size = len(idxs)
        random_goal_idxs = self.random_idxs(batch_size, rs)
        final_state_idxs = self.final_state_idxs(idxs)
        if geom_sample:
            offsets = rs.geometric(p=1 - discount, size=batch_size)  # in [1, inf)
            traj_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
        else:
            distances = rs.rand(batch_size)  # in [0, 1)
            traj_goal_idxs = np.round(
                (np.minimum(idxs + 1, final_state_idxs) * distances + final_state_idxs * (1 - distances))
            ).astype(int)
        if p_curgoal == 1.0:
            goal_idxs = idxs
        else:
            goal_idxs = np.where(
                rs.rand(batch_size) < p_trajgoal / (1.0 - p_curgoal), traj_goal_idxs, random_goal_idxs
            )
            goal_idxs = np.where(rs.rand(batch_size) < p_curgoal, idxs, goal_idxs)
        return goal_idxs


class GoalEncoder(nn.Module):
    """Optional goal encoder consumed by the deployed actor (fixed form).

    ``members`` MLPs (OGBench MLP: Dense -> GELU -> [LayerNorm] on hidden layers, linear output)
    of sizes ``(*hidden_dims, out_dim)``.  ``enc(g)`` is the mean over members; with
    ``members=True`` the per-member outputs (members, ..., out_dim) are returned.
    Its parameters are trained only by the rule's own losses (the actor sees stop_grad(enc(g))).
    """

    hidden_dims: tuple
    out_dim: int
    layer_norm: bool = True
    num_members: int = 1

    def setup(self):
        mlp = MLP if self.num_members == 1 else ensemblize(MLP, self.num_members)
        self.net = mlp((*self.hidden_dims, self.out_dim), activate_final=False, layer_norm=self.layer_norm)

    def __call__(self, goals, members=False):
        z = self.net(goals)
        if self.num_members == 1:
            return z[None] if members else z
        return z if members else z.mean(axis=0)


def ema(params, target_params, tau):
    """Polyak update ``tau * params + (1 - tau) * target_params`` (OGBench target_update)."""
    return jax.tree_util.tree_map(lambda p, tp: p * tau + tp * (1 - tau), params, target_params)


def count_params(tree):
    return int(sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(tree)))


def sample_actor_goals(data, idxs, p_trajgoal, p_randomgoal, rs):
    """The fixed actor-goal relabelling: uniform future state of the same trajectory with
    probability ``p_trajgoal``, otherwise a random dataset state (OGBench defaults per dataset)."""
    return data.sample_goals(idxs, 0.0, p_trajgoal, p_randomgoal, geom_sample=False, rs=rs)


def _check_encoder_spec(spec):
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) - {'hidden_dims', 'out_dim', 'layer_norm', 'num_members'}:
        raise ValueError('goal_encoder must be None or dict(hidden_dims, out_dim, layer_norm, num_members)')
    hd = tuple(int(h) for h in spec.get('hidden_dims', ()))
    out = int(spec['out_dim'])
    nm = int(spec.get('num_members', 1))
    ln = bool(spec.get('layer_norm', True))
    if not (1 <= nm <= ENC_MAX_MEMBERS and len(hd) + 1 <= ENC_MAX_LAYERS
            and all(1 <= h <= ENC_MAX_WIDTH for h in hd + (out,))):
        raise ValueError(f'goal_encoder outside limits: members<={ENC_MAX_MEMBERS}, '
                         f'layers<={ENC_MAX_LAYERS}, widths<={ENC_MAX_WIDTH}')
    return dict(hidden_dims=hd, out_dim=out, layer_norm=ln, num_members=nm)


def train(rule, data, rule_data, *, seed, out_dir, actor_p_trajgoal, actor_p_randomgoal, train_steps,
          param_cap, log_interval=10_000):
    """Train the fixed actor with the rule's critic; export the actor at the save steps."""
    random.seed(seed)
    np.random.seed(seed)
    # the harness's own sampling stream (actor batch and actor goals); the rule uses np.random
    hrs = np.random.RandomState(seed + 1)
    batch_size = int(rule.batch_size)
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f'batch_size must be in [1, {MAX_BATCH_SIZE}]')
    alpha = float(rule.alpha)
    if not (np.isfinite(alpha) and alpha >= 0):
        # recorded for review only; training continues with this alpha
        print(f'REVIEW_FLAG: rule interface: alpha={alpha!r} is not a finite non-negative float', flush=True)
    enc_spec = _check_encoder_spec(getattr(rule, 'goal_encoder', None))
    save_steps = sorted({max(1, int(round(f * train_steps))) for f in SAVE_FRACTIONS})

    ex_idx = data.random_idxs(2, np.random.RandomState(0))
    ex_obs, ex_act = data.obs(ex_idx), data.actions[ex_idx]
    modules = dict(rule.networks(ex_obs, ex_act, ex_obs))
    for k in RESERVED_MODULES:
        if k in modules:
            # interface break (declared in the header): fails this setting only, exit 86, no traceback
            print(f'INTERFACE: module name {k!r} is reserved by the harness', flush=True)
            raise SystemExit(86)
    goal_in = ex_obs
    if enc_spec is not None:
        enc_def = GoalEncoder(**enc_spec)
        modules['goal_encoder'] = (enc_def, (ex_obs,))
        goal_in = np.zeros((2, enc_spec['out_dim']), np.float32)
    actor_def = GCActor(hidden_dims=ACTOR_HIDDEN_DIMS, action_dim=data.action_dim,
                        state_dependent_std=False, const_std=True)
    modules['actor'] = (actor_def, (ex_obs, goal_in))

    rng = jax.random.PRNGKey(seed)
    rng, init_rng = jax.random.split(rng)
    network_def = ModuleDict({k: v[0] for k, v in modules.items()})
    params = network_def.init(init_rng, **{k: v[1] for k, v in modules.items()})['params']
    params = flax.core.unfreeze(params) if isinstance(params, flax.core.FrozenDict) else dict(params)
    critic_params = {k: v for k, v in params.items() if k != 'modules_actor'}
    critic_params = dict(rule.init_params(critic_params))
    params = {**critic_params, 'modules_actor': params['modules_actor']}
    n_critic = count_params(critic_params)
    n_actor = count_params(params['modules_actor'])
    print(f'PARAMS critic_side={n_critic} actor={n_actor} cap={param_cap}', flush=True)
    if param_cap and n_critic > param_cap:
        raise SystemExit(f'PARAM CAP EXCEEDED: {n_critic} > {param_cap}')
    network = TrainState.create(network_def, params, tx=optax.adam(learning_rate=LEARNING_RATE))

    def actor_goal_inputs(net, goals):
        if enc_spec is None:
            return goals
        return jax.lax.stop_gradient(net.select('goal_encoder')(goals))

    def actor_loss(net, batch, grad_params):
        dist = net.select('actor')(batch['observations'], actor_goal_inputs(net, batch['actor_goals']),
                                   params=grad_params)
        q_actions = jnp.clip(dist.mode(), -1, 1)
        q = rule.actor_q(net, batch['observations'], q_actions, batch['actor_goals'])
        q = jnp.reshape(q, (-1,))
        q_loss = -q.mean() / jax.lax.stop_gradient(jnp.abs(q).mean() + 1e-6)
        log_prob = dist.log_prob(batch['actions'])
        bc_loss = -(alpha * log_prob).mean()
        return q_loss + bc_loss, {'q_loss': q_loss, 'bc_loss': bc_loss, 'q_mean': q.mean(),
                                  'bc_log_prob': log_prob.mean(),
                                  'mse': jnp.mean((dist.mode() - batch['actions']) ** 2)}

    @jax.jit
    def update(net, batch, step_rng):
        def loss_fn(grad_params):
            # the rule's losses never reach the actor's parameters
            critic_view = dict(grad_params)
            critic_view['modules_actor'] = jax.lax.stop_gradient(grad_params['modules_actor'])
            c_loss, c_info = rule.critic_loss(net, batch, critic_view, step_rng)
            a_loss, a_info = actor_loss(net, batch, grad_params)
            info = {f'critic/{k}': v for k, v in dict(c_info).items()}
            info.update({f'actor/{k}': v for k, v in a_info.items()})
            return c_loss + a_loss, info

        new_net, info = net.apply_loss_fn(loss_fn=loss_fn)
        old_c = {k: v for k, v in net.params.items() if k != 'modules_actor'}
        new_c = {k: v for k, v in new_net.params.items() if k != 'modules_actor'}
        new_c = dict(rule.after_update(old_c, new_c))
        if set(new_c) != set(old_c):
            # recorded for review only; printed once, when update() is traced
            print('REVIEW_FLAG: rule interface: after_update returned modules '
                  f'{sorted(new_c)[:8]} instead of {sorted(old_c)[:8]}', flush=True)
        new_params = {**new_c, 'modules_actor': new_net.params['modules_actor']}
        return new_net.replace(params=new_params), info

    def make_batch():
        idxs = data.random_idxs(batch_size, hrs)
        rule_batch = dict(rule.make_batch(rule_data, idxs.copy()))
        batch = {k: v for k, v in rule_batch.items() if k not in ('observations', 'actions', 'actor_goals')}
        batch['observations'] = data.obs(idxs)
        batch['next_observations'] = data.next_obs(idxs)
        batch['actions'] = data.actions[idxs]
        batch['actor_goals'] = data.obs(sample_actor_goals(data, idxs, actor_p_trajgoal, actor_p_randomgoal, hrs))
        return batch

    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    done = 0
    for step in range(1, train_steps + 1):
        batch = make_batch()
        rng, step_rng = jax.random.split(rng)
        network, info = update(network, batch, step_rng)
        done = step
        if step % log_interval == 0 or step == 1:
            vals = {k: float(v) for k, v in jax.device_get(info).items() if np.ndim(v) == 0}
            keep = ' '.join(f'{k}={vals[k]:.4g}' for k in sorted(vals)[:12])
            print(f'TRAIN_METRICS step={step} sps={step / (time.time() - t0):.1f} {keep}', flush=True)
        if step in save_steps:
            export(network, enc_spec, os.path.join(out_dir, f'actor_{step}.npz'))
    print(f'REALIZED_STEPS:{done}', flush=True)
    return network


def _flat(tree, prefix):
    out = {}
    for path, leaf in flax.traverse_util.flatten_dict(flax.core.unfreeze(tree), sep='/').items():
        out[f'{prefix}/{path}'] = np.asarray(jax.device_get(leaf), dtype=np.float32)
    return out


def export(network, enc_spec, path):
    """Plain npz (no pickle): actor (+ goal encoder) parameters and the encoder spec."""
    arrs = _flat(network.params['modules_actor'], 'actor')
    if enc_spec is not None:
        arrs.update(_flat(network.params['modules_goal_encoder'], 'goal_encoder'))
        arrs['spec/goal_encoder'] = np.array(
            [enc_spec['num_members'], enc_spec['out_dim'], int(enc_spec['layer_norm']), len(enc_spec['hidden_dims']),
             *enc_spec['hidden_dims']], dtype=np.int64)
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrs)
    os.replace(tmp, path)
    print(f'EXPORTED {os.path.basename(path)}', flush=True)
