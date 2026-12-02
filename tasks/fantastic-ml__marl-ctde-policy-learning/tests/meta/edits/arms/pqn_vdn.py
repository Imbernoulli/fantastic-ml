"""CTDE training algorithm -- baseline arm 'pqn_vdn'.

PQN-VDN (Gallici, Fellows, Ellis, Pou, Masmitja, Foerster, Martin, "Simplifying Deep
Temporal Difference Learning", ICLR 2025): parallelised Q-learning without a replay
buffer or target network -- many vectorised environments, epsilon-greedy rollouts, Q(lambda)
targets computed from the online network itself over each rollout, normalisation layers
(BatchNorm) in the Q-network for stability -- with a VDN joint value (the sum of the agents'
Q-values) for cooperative multi-agent tasks; each agent acts greedily on its own Q at
execution.

Port of the authors' release mttga/purejaxql @ 47af6d7 ``purejaxql/pqn_vdn_rnn_jaxmarl.py``
(identical to FLAIROx/JaxMARL ``baselines/QLearning/pqn_vdn_rnn.py``), config
``pqn_vdn_rnn_smax.yaml``: 128 environments x 128 steps per update, a memory window of the
previous rollout's last 4 steps prepended for the recurrent state, Q-network = input BatchNorm
-> 2 x (Dense 512 -> BatchNorm -> ReLU) -> GRU 512 -> Dense(n_actions), shared over agents
(one-hot id in the observation); 4 epochs x 16 minibatches per update; RAdam, lr 2.5e-4
decayed linearly to 1e-10, gradient-norm clip 1; epsilon 1 -> 0.01 over the first 10 % of
updates; gamma 0.99, lambda 0.85; rewards x 10 ("the original scale of SMAC"). The learner
(_learn_epoch / _learn_phase / _compute_targets / preprocess_transition) is the release's,
line for line; one update is checked against the release code executed verbatim.


Harness mapping. The release's first MEMORY_WINDOW + NUM_STEPS steps are a random-action
pre-roll outside its step count; here every environment step is budgeted, so the first
harness update is that pre-roll (epsilon 1, no gradient step) and the remaining
info.num_updates - 1 updates train; the epsilon and learning-rate schedules run over those.
The team reward is the agents' mean (Mava broadcasts the team reward to every agent; for SMAX
this equals JaxMARL's global reward, agent 0's). Deployment: BatchNorm in inference mode is an
affine map, folded exactly into the adjacent Dense layers, so the exported actor is the
actor family's "rec" member (MLP 512-512 -> GRU 512 -> head) acting greedily (``greedy``).
"""
from functools import partial
from typing import Any, Dict, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import tree

from mava.systems.ctde.actor_family import DeployedActor

COMMON = dict(MEMORY_WINDOW=4, HIDDEN_SIZE=512, NUM_LAYERS=2, NORM_INPUT=True, EPS_START=1.0,
              EPS_FINISH=0.01, EPS_DECAY=0.1, MAX_GRAD_NORM=1.0, NUM_MINIBATCHES=16, NUM_EPOCHS=4,
              LR=0.00025, LR_LINEAR_DECAY=True, GAMMA=0.99, LAMBDA=0.85)
# SMAX maps: the release's SMAX config (REW_SCALE 10). RWARE / Connector (no published
# config): REW_SCALE selected by training-time return / win rate.
HPARAMS: Dict[str, Dict[str, Any]] = {
    "smacv2_5_units": dict(REW_SCALE=10.0),
    "large-4ag-hard": dict(REW_SCALE=10.0),
    "con-7x7x5a": dict(REW_SCALE=1.0),
    "smacv2_10_units": dict(REW_SCALE=10.0),
    "tiny-4ag-hard": dict(REW_SCALE=10.0),
    "con-15x15x23a": dict(REW_SCALE=1.0),
    "smacv2_20_units": dict(REW_SCALE=10.0),
    "medium-4ag-hard": dict(REW_SCALE=10.0),
    "small-4ag-hard": dict(REW_SCALE=10.0),
    "con-10x10x10a": dict(REW_SCALE=1.0),
}


def actor_spec(cfg):
    return dict(kind="rec", torso="mava", pre=[cfg["HIDDEN_SIZE"]] * cfg["NUM_LAYERS"], post=[],
                activation="relu", layer_norm=False, input_norm=False, shared=True,
                add_agent_id=True, greedy=True)


# ---- the release's networks (pqn_vdn_rnn_jaxmarl.py) ----------------------------------
class ScannedRNN(nn.Module):
    @partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0,
             split_rngs={"params": False})
    @nn.compact
    def __call__(self, carry, x):
        rnn_state = carry
        ins, resets = x
        hidden_size = rnn_state.shape[-1]
        rnn_state = jnp.where(resets[:, np.newaxis],
                              self.initialize_carry(hidden_size, *resets.shape), rnn_state)
        new_rnn_state, y = nn.GRUCell(hidden_size)(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(hidden_size, *batch_size):
        return nn.GRUCell(hidden_size, parent=None).initialize_carry(
            jax.random.PRNGKey(0), (*batch_size, hidden_size))


class QNetwork(nn.Module):
    action_dim: int
    hidden_size: int = 512
    num_layers: int = 4
    norm_input: bool = False
    norm_type: str = "layer_norm"
    dueling: bool = False

    @nn.compact
    def __call__(self, hidden, x, dones, train: bool = False):
        if self.norm_type == "layer_norm":
            normalize = lambda x: nn.LayerNorm()(x)
        elif self.norm_type == "batch_norm":
            normalize = lambda x: nn.BatchNorm(use_running_average=not train)(x)
        else:
            normalize = lambda x: x
        if self.norm_input:
            x = nn.BatchNorm(use_running_average=not train)(x)
        else:
            x_dummy = nn.BatchNorm(use_running_average=not train)(x)  # noqa: F841
        for _ in range(self.num_layers):
            x = nn.Dense(self.hidden_size)(x)
            x = normalize(x)
            x = nn.relu(x)
        rnn_in = (x, dones)
        hidden, x = ScannedRNN()(hidden, rnn_in)
        if self.dueling:
            adv = nn.Dense(self.action_dim)(x)
            val = nn.Dense(1)(x)
            q_vals = val + adv - jnp.mean(adv, axis=-1, keepdims=True)
        else:
            q_vals = nn.Dense(self.action_dim)(x)
        return hidden, q_vals


class Transition(NamedTuple):
    """Release layout: leading (time, agents, envs) except reward / done (time, 1, envs)."""

    last_hs: Any
    obs: Any
    action: Any
    reward: Any
    done: Any
    last_done: Any
    avail_actions: Any


class TrainState(NamedTuple):
    params: Any
    batch_stats: Any
    opt_state: Any
    memory: Transition
    n_updates: Any        # harness updates done (the first is the pre-roll)


class ActCarry(NamedTuple):
    hidden_state: Any     # (num_envs, A, H)


class Algorithm:
    ADD_AGENT_ID = True
    ROLLOUT = {"num_envs": 128, "rollout_length": 128, "update_batch_size": 1}

    def __init__(self, info):
        self.info = info
        self.config = c = {**COMMON, **HPARAMS[info.setting]}
        c["NUM_ENVS"], c["NUM_STEPS"] = info.num_envs, info.rollout_length
        c["NUM_UPDATES"] = info.num_updates - 1          # training updates (first = pre-roll)
        assert c["NUM_ENVS"] % c["NUM_MINIBATCHES"] == 0
        self.num_agents, self.action_dim = info.num_agents, info.action_dim
        self.network = QNetwork(action_dim=info.action_dim, hidden_size=c["HIDDEN_SIZE"],
                                num_layers=c["NUM_LAYERS"], norm_type="batch_norm",
                                norm_input=c["NORM_INPUT"], dueling=False)
        self.eps_scheduler = optax.linear_schedule(c["EPS_START"], c["EPS_FINISH"],
                                                   c["EPS_DECAY"] * c["NUM_UPDATES"])
        lr = optax.linear_schedule(c["LR"], 1e-10,
                                   c["NUM_EPOCHS"] * c["NUM_MINIBATCHES"] * c["NUM_UPDATES"]) \
            if c["LR_LINEAR_DECAY"] else c["LR"]
        self.tx = optax.chain(optax.clip_by_global_norm(c["MAX_GRAD_NORM"]), optax.radam(learning_rate=lr))
        self.spec = actor_spec(c)
        self.actor = DeployedActor(self.spec, info.action_dim, info.num_agents)

    # ---- harness interface --------------------------------------------------------
    def init(self, key):
        c = self.config
        ex = self.info.observation_example
        F = ex.agents_view.shape[-1]
        init_hs = ScannedRNN.initialize_carry(c["HIDDEN_SIZE"], 1)
        v = self.network.init(key, init_hs, jnp.zeros((1, 1, F)), jnp.zeros((1, 1)), train=False)
        T, A, E = c["MEMORY_WINDOW"] + c["NUM_STEPS"], self.num_agents, c["NUM_ENVS"]
        memory = Transition(jnp.zeros((T, A, E, c["HIDDEN_SIZE"])), jnp.zeros((T, A, E, F)),
                            jnp.zeros((T, A, E), jnp.int32), jnp.zeros((T, 1, E)),
                            jnp.zeros((T, 1, E), bool), jnp.zeros((T, A, E), bool),
                            jnp.zeros((T, A, E, self.action_dim)))
        ts = TrainState(v["params"], v["batch_stats"], self.tx.init(v["params"]), memory,
                        jnp.zeros((), jnp.int32))
        return ts, ActCarry(jnp.zeros((E, A, c["HIDDEN_SIZE"])))

    def _q(self, params, batch_stats, hs, obs, dones):
        """hs (E, A, H), obs (E, A, F), dones (E, A) -> per agent (release vmap over agents)."""
        h, q = jax.vmap(self.network.apply, in_axes=(None, 1, 2, 2, None), out_axes=(1, 2))(
            {"params": params, "batch_stats": batch_stats}, hs, obs[None], dones[None], False)
        return h, q[0]

    def act(self, train_state, carry, observation, prev_done, key):
        c = self.config
        h, q = self._q(train_state.params, train_state.batch_stats, carry.hidden_state,
                       observation.agents_view, prev_done)
        n = train_state.n_updates
        eps = jnp.where(n == 0, 1.0, self.eps_scheduler(jnp.maximum(n - 1, 0)))
        valid = observation.action_mask.astype(jnp.float32)          # (E, A, nA)
        rng_a, rng_e = jax.random.split(key)
        greedy = jnp.argmax(q - (1 - valid) * 1e10, axis=-1)
        flat = valid.reshape(-1, valid.shape[-1])
        rand = jax.vmap(lambda k, va: jax.random.choice(k, jnp.arange(va.shape[-1]), p=va / jnp.sum(va)))(
            jax.random.split(rng_a, flat.shape[0]), flat).reshape(greedy.shape)
        action = jnp.where(jax.random.uniform(rng_e, greedy.shape) < eps, rand, greedy)
        return action, ActCarry(h), {}

    def export_actor(self, train_state):
        return dict(self.spec), self.fold(train_state.params, train_state.batch_stats)

    def fold(self, params, batch_stats, eps=1e-5):
        """BatchNorm (inference) folded into the Dense layers -> actor-family rec params."""
        p, s = params, batch_stats
        L = self.config["NUM_LAYERS"]

        def affine(i):
            a = p[f"BatchNorm_{i}"]["scale"] / jnp.sqrt(s[f"BatchNorm_{i}"]["var"] + eps)
            return a, p[f"BatchNorm_{i}"]["bias"] - s[f"BatchNorm_{i}"]["mean"] * a

        torso = {}
        a_in, b_in = affine(0)
        for l in range(L):
            W, c0 = p[f"Dense_{l}"]["kernel"], p[f"Dense_{l}"]["bias"]
            if l == 0:                       # input BatchNorm before the first Dense
                c0 = b_in @ W + c0
                W = a_in[:, None] * W
            a, b = affine(l + 1)             # BatchNorm after Dense l
            torso[f"Dense_{l}"] = {"kernel": W * a[None, :], "bias": c0 * a + b}
        gru = p["ScannedRNN_0"]["GRUCell_0"]
        head = p[f"Dense_{L}"]
        return {"params": {"_Torso_0": torso, "Scan_GRUStep_0": {"GRUCell_0": gru}, "Dense_0": head}}

    # ---- learner: the release's _update_step after the rollout -----------------------
    def update(self, train_state, traj, last_observation, last_done, last_carry, key):
        c = self.config
        sw = lambda x: jnp.swapaxes(x, 1, 2)                       # (T, E, A, ..) -> (T, A, E, ..)
        transitions = Transition(
            last_hs=sw(traj.act_carry.hidden_state), obs=sw(traj.obs.agents_view),
            action=sw(traj.action).astype(jnp.int32),
            reward=c["REW_SCALE"] * jnp.mean(traj.reward, axis=-1)[:, None],
            done=traj.next_done[..., 0][:, None], last_done=sw(traj.done),
            avail_actions=sw(traj.obs.action_mask).astype(jnp.float32))
        memory = tree.map(lambda x, y: jnp.concatenate([x[c["NUM_STEPS"]:], y], axis=0),
                          train_state.memory, transitions)
        pre_roll = jax.lax.pmax((train_state.n_updates == 0).astype(jnp.int32), "batch") > 0

        def learn(_):
            params, batch_stats, opt_state, loss, qvals = self.learn(
                train_state.params, train_state.batch_stats, train_state.opt_state, memory, key)
            return params, batch_stats, opt_state, {"loss": loss.mean(), "qvals": qvals.mean()}

        def skip(_):
            return (train_state.params, train_state.batch_stats, train_state.opt_state,
                    {"loss": jnp.zeros(()), "qvals": jnp.zeros(())})

        params, batch_stats, opt_state, info = jax.lax.cond(pre_roll, skip, learn, None)
        return TrainState(params, batch_stats, opt_state, memory, train_state.n_updates + 1), info

    def learn(self, params, batch_stats, opt_state, memory_transitions, rng):
        config, network, num_agents = self.config, self.network, self.num_agents

        def _learn_epoch(carry, _):
            params, batch_stats, opt_state, rng = carry

            def _learn_phase(carry, minibatch):
                params, batch_stats, opt_state, rng = carry
                hs = minibatch.last_hs[0].reshape(-1, config["HIDDEN_SIZE"])
                agent_in = (minibatch.obs, minibatch.last_done)
                agent_in = tree.map(lambda x: x.reshape(x.shape[0], -1, *x.shape[3:]), agent_in)

                def _compute_targets(last_q, q_vals, reward, done):
                    def _get_target(lambda_returns_and_next_q, rew_q_done):
                        reward, q, done = rew_q_done
                        lambda_returns, next_q = lambda_returns_and_next_q
                        target_bootstrap = reward + config["GAMMA"] * (1 - done) * next_q
                        delta = lambda_returns - next_q
                        lambda_returns = target_bootstrap + config["GAMMA"] * config["LAMBDA"] * delta
                        lambda_returns = (1 - done) * lambda_returns + done * reward
                        next_q = jnp.max(q, axis=-1)
                        next_q = jnp.sum(next_q, axis=0)
                        return (lambda_returns, next_q), lambda_returns

                    lambda_returns = reward[-1] + config["GAMMA"] * (1 - done[-1]) * last_q
                    last_q = jnp.max(q_vals[-1], axis=-1)
                    last_q = jnp.sum(last_q, axis=0)
                    _, targets = jax.lax.scan(_get_target, (lambda_returns, last_q),
                                              tree.map(lambda x: x[:-1], (reward, q_vals, done)),
                                              reverse=True)
                    return jnp.concatenate([targets, lambda_returns[np.newaxis]])

                def _loss_fn(params):
                    (_, q_vals), updates = partial(network.apply, train=True, mutable=["batch_stats"])(
                        {"params": params, "batch_stats": batch_stats}, hs, *agent_in)
                    q_vals = q_vals.reshape(q_vals.shape[0], num_agents, -1, q_vals.shape[-1])
                    q_target = jax.lax.stop_gradient(q_vals)
                    unavailable_actions = 1 - minibatch.avail_actions
                    valid_q_vals = q_target - (unavailable_actions * 1e10)
                    last_q = valid_q_vals[-1].max(axis=-1)
                    last_q = last_q.sum(axis=0)
                    target = _compute_targets(last_q, valid_q_vals[:-1], minibatch.reward[:-1, 0],
                                              minibatch.done[:-1, 0]).reshape(-1)
                    chosen_action_qvals = jnp.take_along_axis(
                        q_vals, jnp.expand_dims(minibatch.action, axis=-1), axis=-1).squeeze(axis=-1)
                    vdn_chosen_action_qvals = jnp.sum(chosen_action_qvals, axis=1)[:-1].reshape(-1)
                    loss = jnp.mean((vdn_chosen_action_qvals - jax.lax.stop_gradient(target)) ** 2)
                    return loss, (updates, chosen_action_qvals)

                (loss, (updates, qvals)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)
                grads = jax.lax.pmean(jax.lax.pmean(grads, "device"), "batch")   # size-1 axes here
                upd, opt_state = self.tx.update(grads, opt_state, params)
                params = optax.apply_updates(params, upd)
                return (params, updates["batch_stats"], opt_state, rng), (loss, qvals)

            def preprocess_transition(x, rng):
                x = jax.random.permutation(rng, x, axis=2)
                x = x.reshape(*x.shape[:2], config["NUM_MINIBATCHES"], -1, *x.shape[3:])
                new_order = [2, 0, 1, 3] + list(range(4, x.ndim))
                return jnp.transpose(x, new_order)

            rng, _rng = jax.random.split(rng)
            minibatches = tree.map(lambda x: preprocess_transition(x, _rng), memory_transitions)
            rng, _rng = jax.random.split(rng)
            (params, batch_stats, opt_state, rng), (loss, qvals) = jax.lax.scan(
                _learn_phase, (params, batch_stats, opt_state, rng), minibatches)
            return (params, batch_stats, opt_state, rng), (loss, qvals)

        rng, _rng = jax.random.split(rng)
        (params, batch_stats, opt_state, _), (loss, qvals) = jax.lax.scan(
            _learn_epoch, (params, batch_stats, opt_state, rng), None, config["NUM_EPOCHS"])
        return params, batch_stats, opt_state, loss, qvals
