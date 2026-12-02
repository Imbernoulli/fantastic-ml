"""CTDE training algorithm -- baseline arm 'qmix'.

QMIX (Rashid et al., ICML 2018; JMLR 2020): per-agent recurrent Q-networks on each
agent's own observation (+ one-hot id), combined by a monotonic mixing network whose
weights are produced by hypernetworks from the global state, trained end to end by
off-policy TD learning from a replay buffer with target networks; every agent acts
greedily on its own Q-values at execution (the individual-global-max property of
the monotonic mixer).

A port of Mava's ``mava/systems/q_learning/anakin/rec_qmix.py`` (instadeepai/Mava @
160ecf94) into the harness interface, line for line where the interface allows:

  * act      ``select_eps_greedy_action``: MaskedEpsGreedyDistribution over the online
             Q-network's values, eps = max(eps_min, 1 - t / eps_decay * (1 - eps_min)),
             t = environment steps of this learner copy (+ num_envs per step);
  * update   the rollout is appended to a trajectory replay buffer kept in train_state
             (flashbax 0.1.3 ``make_trajectory_buffer`` semantics, re-implemented below
             because algorithm.py may not import flashbax: same ring buffer, same
             ``sample``), then ``epochs`` times: sample, ``update_q`` (double-Q target
             with the target mixer on the next global state, MSE on the mixed online
             value, Adam, pmean over device then batch -- Mava's order), periodic hard
             target update -- Mava's ``train`` exactly;
  * export   the online Q-network as the deployed actor: Mava's RecQNetwork
             (MLP 256 -> GRU 256 -> MLP 256 -> Dense(n_actions, orth 0.01)) is the
             actor family's "rec" member with the same layers, so its masked head
             output IS the per-agent Q; ``greedy: True`` makes the evaluator take the
             highest-Q available action, as Mava's QMIX evaluator does (eps 0).

Mava stores ``terminal`` and ``next_obs`` in the buffer but its learner reads neither;
they are not stored here. The global state is stored once per environment step
(Mava's wrapper repeats it per agent; the learner reads agent 0's copy).

Hyperparameters. The Sable benchmark (Mahjoub et al., ICML 2025) is the published
tuning of this exact JAX QMIX on SMAX: release ``hyperparameters/qmix_params.csv`` and
``experiments_launcher/launcher_utils.py create_q_learning_script`` (32 vectorised
environments, rollout_length 2, epochs 2, 312,500 updates = the 20M-step budget,
sample_batch_size / update_period / buffer_size / q_lr from the csv, qmix_embed_dim 32;
the rest Mava's rec_qmix.yaml defaults: sample_sequence_length 20, gamma 0.99, eps_min
0.05, eps_decay 1e5, hard target updates, embed of the hypernetworks 64). Sable ran
QMIX on SMAX only; the RWARE / Connector values below were selected by training-time
performance among the configurations Sable's tuning chose on SMAX. Mava's optimiser is
plain Adam (its ``max_grad_norm`` config is not applied); kept.

"""
from typing import Any, Dict, NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import tree

from mava.networks.base import QMixingNetwork
from mava.networks.distributions import MaskedEpsGreedyDistribution
from mava.systems.ctde.actor_family import DeployedActor

# Mava rec_qmix.yaml / qmix_rnn.yaml defaults (pinned commit) used by Sable's launcher.
COMMON = dict(gamma=0.99, eps_min=0.05, eps_decay=1e5, sample_sequence_length=20,
              hard_update=True, tau=0.01, epochs=2, hyper_hidden_dim=64, qmix_embed_dim=32)
# SMAX maps: the Sable release configuration (qmix_params.csv, rec_qmix, SMACv2 row).
# Others: selected among four of Sable's SMAX-tuned configurations (the csv rows of smacv2_*,
# 2s3z / 27m_vs_30m, 10m_vs_11m, 6h_vs_8z) by the training-time return / win rate of the last
# 10% of training, never by the scored evaluation.
HPARAMS: Dict[str, Dict[str, Any]] = {
    "smacv2_5_units": dict(sample_batch_size=64, update_period=200, buffer_size=4000, q_lr=3e-5),
    "large-4ag-hard": dict(sample_batch_size=128, update_period=100, buffer_size=4000, q_lr=3e-4),
    "con-7x7x5a": dict(sample_batch_size=64, update_period=200, buffer_size=4000, q_lr=3e-5),
    "smacv2_10_units": dict(sample_batch_size=64, update_period=200, buffer_size=4000, q_lr=3e-5),
    "tiny-4ag-hard": dict(sample_batch_size=64, update_period=200, buffer_size=4000, q_lr=3e-5),
    "con-15x15x23a": dict(sample_batch_size=64, update_period=200, buffer_size=4000, q_lr=3e-5),
    "smacv2_20_units": dict(sample_batch_size=64, update_period=200, buffer_size=4000, q_lr=3e-5),
    "medium-4ag-hard": dict(sample_batch_size=128, update_period=100, buffer_size=4000, q_lr=3e-4),
    "small-4ag-hard": dict(sample_batch_size=64, update_period=200, buffer_size=4000, q_lr=3e-5),
    "con-10x10x10a": dict(sample_batch_size=64, update_period=200, buffer_size=4000, q_lr=3e-5),
}

# Mava's RecQNetwork with qmix_rnn.yaml (pre [256], GRU 256, post [256], relu, no LayerNorm).
ACTOR_SPEC = dict(kind="rec", torso="mava", pre=[256], post=[256], activation="relu",
                  layer_norm=False, input_norm=False, shared=True, add_agent_id=True,
                  greedy=True)


class Exp(NamedTuple):
    """One stored time step (leading axes: env, time)."""

    agents_view: Any       # (N, F)
    action_mask: Any       # (N, n_actions)
    global_state: Any      # (S,)
    action: Any            # (N,)
    reward: Any            # (1,) mean team reward of the step
    term_or_trunc: Any     # (1,) done flag of this observation (RNN reset)


class Buffer(NamedTuple):
    experience: Exp
    current_index: Any
    is_full: Any


class QMIXParams(NamedTuple):
    online: Any
    target: Any
    mixer_online: Any
    mixer_target: Any


class TrainState(NamedTuple):
    buffer: Buffer
    params: QMIXParams
    opt_state: Any
    train_steps: Any


class ActCarry(NamedTuple):
    hidden_state: Any      # (num_envs, N, 256)
    time_steps: Any        # environment steps of this learner copy (epsilon schedule)


# ---- flashbax 0.1.3 trajectory buffer (flashbax/buffers/trajectory_buffer.py) ---------
def buffer_init(example: Exp, add_batch_size: int, max_length_time_axis: int) -> Buffer:
    exp = tree.map(lambda x: jnp.broadcast_to(jnp.empty_like(x)[None, None, ...],
                                              (add_batch_size, max_length_time_axis, *x.shape)),
                   example)
    return Buffer(exp, jnp.array(0), jnp.array(False, dtype=bool))


def buffer_add(state: Buffer, batch: Exp) -> Buffer:
    max_len = jax.tree.leaves(state.experience)[0].shape[1]
    seq_len = jax.tree.leaves(batch)[0].shape[1]
    indices = (jnp.arange(seq_len) + state.current_index) % max_len
    new_exp = tree.map(lambda e, b: e.at[:, indices].set(b), state.experience, batch)
    new_index = state.current_index + seq_len
    is_full = state.is_full | (new_index >= max_len)
    return Buffer(new_exp, new_index % max_len, is_full)


def buffer_sample(state: Buffer, rng_key, batch_size: int, sequence_length: int, period: int = 1) -> Exp:
    add_batch_size, max_len = jax.tree.leaves(state.experience)[0].shape[:2]
    max_time = jnp.where(state.is_full, max_len, state.current_index)
    head = jnp.where(state.is_full, state.current_index, 0)
    max_start = max_time - sequence_length
    num_valid_items = jnp.where(max_start >= 0, (max_start // period) + 1, 0)
    rng_key, subkey_items = jax.random.split(rng_key)
    rng_key, subkey_batch = jax.random.split(rng_key)
    sampled_item_idx = jax.random.randint(subkey_items, (batch_size,), 0, num_valid_items)
    physical_start = (head + sampled_item_idx * period) % max_len
    sampled_batch_indices = jax.random.randint(subkey_batch, (batch_size,), 0, add_batch_size)
    traj_time_indices = (physical_start[:, None] + jnp.arange(sequence_length)) % max_len
    return tree.map(lambda x: x[sampled_batch_indices[:, None], traj_time_indices], state.experience)


class Algorithm:
    ADD_AGENT_ID = True
    # Sable's QMIX launch: 32 vectorised environments, 2 steps per update, one learner copy.
    ROLLOUT = {"num_envs": 32, "rollout_length": 2, "update_batch_size": 1}

    def __init__(self, info):
        self.info = info
        self.cfg = {**COMMON, **HPARAMS[info.setting]}
        self.num_agents = info.num_agents
        self.num_envs = info.num_envs
        self.action_dim = info.action_dim
        self.q_net = DeployedActor(ACTOR_SPEC, info.action_dim, info.num_agents)
        self.hidden_dim = ACTOR_SPEC["pre"][-1]
        self.mixer = QMixingNetwork(num_actions=info.action_dim, num_agents=info.num_agents,
                                    hyper_hidden_dim=self.cfg["hyper_hidden_dim"],
                                    embed_dim=self.cfg["qmix_embed_dim"], norm_env_states=True)
        self.opt = optax.chain(optax.adam(learning_rate=self.cfg["q_lr"]))

    # ---- Q-values (unmasked, as RecQNetwork.get_q_values) ---------------------------
    def q_values(self, params, hidden, agents_view, done):
        """agents_view (T, B, N, F), done (T, B, N) -> (hidden, Q (T, B, N, n_actions))."""
        ones = jnp.ones(agents_view.shape[:-1] + (self.action_dim,), bool)
        return self.q_net.logits_rec(params, hidden, agents_view, ones, done)

    def _zero_hidden(self, batch):
        return jnp.zeros((batch, self.num_agents, self.hidden_dim), jnp.float32)

    # ---- harness interface ----------------------------------------------------------
    def init(self, key):
        c = self.cfg
        q_key, mix_key = jax.random.split(key)
        ex = self.info.observation_example
        online = self.q_net.init(q_key, ex.agents_view, ex.action_mask)
        dummy_qs = jnp.zeros((c["sample_batch_size"], c["sample_sequence_length"] - 1, self.num_agents))
        dummy_gs = jnp.zeros((c["sample_batch_size"], c["sample_sequence_length"] - 1,
                              *ex.global_state[0, :].shape))
        mixer_online = self.mixer.init(mix_key, dummy_qs, dummy_gs)
        params = QMIXParams(online, tree.map(jnp.copy, online), mixer_online,
                            tree.map(jnp.copy, mixer_online))
        opt_state = self.opt.init((params.online, params.mixer_online))
        example = Exp(ex.agents_view, ex.action_mask, ex.global_state[0],
                      jnp.zeros((self.num_agents,), jnp.int32), jnp.zeros((1,), jnp.float32),
                      jnp.zeros((1,), bool))
        buffer = buffer_init(example, self.num_envs, c["buffer_size"])
        ts = TrainState(buffer, params, opt_state, jnp.zeros((), jnp.int32))
        carry = ActCarry(self._zero_hidden(self.num_envs), jnp.zeros((), jnp.int32))
        return ts, carry

    def act(self, train_state, carry, observation, prev_done, key):
        c = self.cfg
        t = carry.time_steps
        eps = jnp.maximum(c["eps_min"], 1 - (t / c["eps_decay"]) * (1 - c["eps_min"]))
        h, q = self.q_values(train_state.params.online, carry.hidden_state,
                             observation.agents_view[None], prev_done[None])
        dist = MaskedEpsGreedyDistribution(q, eps, observation.action_mask[None])
        action = dist.sample(seed=key)[0]
        return action, ActCarry(h, t + self.num_envs), {}

    def export_actor(self, train_state):
        return dict(ACTOR_SPEC), train_state.params.online

    # ---- learner (Mava rec_qmix make_update_fns: q_loss_fn / update_q / train) --------
    def _prep(self, agents_view, term_or_trunc):
        """(B, T, ...) buffer data -> RNN inputs (T, B, ...) and a zero hidden state."""
        av = jnp.swapaxes(agents_view, 0, 1)
        done = jnp.broadcast_to(jnp.swapaxes(term_or_trunc, 0, 1), av.shape[:3])
        return self._zero_hidden(agents_view.shape[0]), av, done

    def q_loss_fn(self, online_params, data, target):
        q_online_params, online_mixer_params = online_params
        h0, av, done = self._prep(data.agents_view, data.term_or_trunc)
        _, q_online = self.q_values(q_online_params, h0, av, done)
        q_online = jnp.swapaxes(q_online, 0, 1)
        q_online = jnp.squeeze(jnp.take_along_axis(q_online, data.action[..., None], axis=-1), axis=-1)
        q_online = self.mixer.apply(online_mixer_params, q_online, data.global_state)
        q_loss = jnp.mean((q_online - target) ** 2)
        q_error = q_online - target
        info = {"q_loss": q_loss, "mean_q": jnp.mean(q_online),
                "max_q_error": jnp.max(jnp.abs(q_error) ** 2),
                "min_q_error": jnp.min(jnp.abs(q_error) ** 2), "mean_target": jnp.mean(target)}
        return q_loss, info

    def target_value(self, params, data_full):
        """Double-Q TD target for every transition of the sampled sequences."""
        c = self.cfg
        data = tree.map(lambda x: x[:, :-1, ...], data_full)
        data_next = tree.map(lambda x: x[:, 1:, ...], data_full)
        h0, av, done = self._prep(data_full.agents_view, data_full.term_or_trunc)
        _, q_next_online = self.q_values(params.online, h0, av, done)
        mask = jnp.swapaxes(data_full.action_mask, 0, 1)
        next_action = MaskedEpsGreedyDistribution(q_next_online, 0, mask).mode()
        next_action = jnp.swapaxes(next_action, 0, 1)[:, 1:, ...]
        _, q_next_target = self.q_values(params.target, h0, av, done)
        q_next_target = jnp.swapaxes(q_next_target, 0, 1)[:, 1:, ...]
        next_q_val = jnp.squeeze(jnp.take_along_axis(q_next_target, next_action[..., None], axis=-1),
                                 axis=-1)
        next_q_val = self.mixer.apply(params.mixer_target, next_q_val, data_next.global_state)
        target = data.reward + (1.0 - data_next.term_or_trunc) * c["gamma"] * next_q_val
        return data, target, next_q_val

    def update_q(self, params, opt_state, data_full, t_train):
        c = self.cfg
        data, target, next_q_val = self.target_value(params, data_full)
        grads, info = jax.grad(self.q_loss_fn, has_aux=True)(
            (params.online, params.mixer_online), data, target)
        info["mean_reward_t0"] = jnp.mean(data.reward)
        info["mean_next_qval"] = jnp.mean(next_q_val)
        info["done"] = jnp.mean(data_full.term_or_trunc)
        grads, info = jax.lax.pmean((grads, info), axis_name="device")
        grads, info = jax.lax.pmean((grads, info), axis_name="batch")
        updates, new_opt_state = self.opt.update(grads, opt_state)
        new_online, new_mixer = optax.apply_updates((params.online, params.mixer_online), updates)
        if c["hard_update"]:
            new_target = optax.periodic_update(new_online, params.target, t_train, c["update_period"])
            new_mixer_target = optax.periodic_update(new_mixer, params.mixer_target, t_train,
                                                     c["update_period"])
        else:
            new_target = optax.incremental_update(new_online, params.target, c["tau"])
            new_mixer_target = optax.incremental_update(new_mixer, params.mixer_target, c["tau"])
        return QMIXParams(new_online, new_target, new_mixer, new_mixer_target), new_opt_state, info

    def train_epochs(self, buffer, params, opt_state, train_steps, key):
        """Mava's scanned ``train``: ``epochs`` x (sample, update_q)."""
        c = self.cfg

        def train(state, _):
            params, opt_state, t_train, key = state
            next_key, buff_key = jax.random.split(key, 2)
            data = buffer_sample(buffer, buff_key, c["sample_batch_size"], c["sample_sequence_length"])
            params, opt_state, info = self.update_q(params, opt_state, data, t_train)
            return (params, opt_state, t_train + 1, next_key), info

        (params, opt_state, train_steps, _), info = jax.lax.scan(
            train, (params, opt_state, train_steps, key), None, c["epochs"])
        return params, opt_state, train_steps, info

    def transitions(self, traj):
        """The rollout (time-major, harness layout) as buffer rows (env, time, ...)."""
        obs = traj.obs
        exp = Exp(obs.agents_view, obs.action_mask, obs.global_state[:, :, 0, ...],
                  traj.action.astype(jnp.int32),
                  jnp.mean(traj.reward, axis=-1, keepdims=True),
                  traj.done[..., :1])
        return tree.map(lambda x: jnp.swapaxes(x, 0, 1), exp)

    def update(self, train_state, traj, last_observation, last_done, last_carry, key):
        buffer = buffer_add(train_state.buffer, self.transitions(traj))
        params, opt_state, train_steps, info = self.train_epochs(
            buffer, train_state.params, train_state.opt_state, train_state.train_steps, key)
        return TrainState(buffer, params, opt_state, train_steps), info
