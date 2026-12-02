"""CTDE training algorithm -- baseline arm 'qplex'.

QPLEX (Wang, Ren, Liu, Yu, Zhang, "QPLEX: Duplex Dueling Multi-Agent Q-Learning", ICLR
2021): the joint action-value is factorised in a dueling form, Q_tot = V_tot + A_tot,
with per-agent values / advantages transformed by state-conditioned positive weights,
V_tot = sum_i (w_i(s) Q_i + v_i(s)) and A_tot = sum_i (lambda_i(s, a) - 1) * w_i(s)
(Q_i - max_a Q_i) (advantage stop-gradient), lambda_i > 0 from multi-head attention over
the state and the joint action. This realises the full IGM function class (not only the
monotonic one of QMIX); every agent acts greedily on its own Q at execution.

Mixer and learner: ported from the authors' release wjh720/QPLEX @ 6c0a7ba
(pymarl-master/src/modules/mixers/dmaq_general.py ``DMAQer``, dmaq_si_weight.py
``DMAQ_SI_Weight``, learners/dmaq_qatten_learner.py ``sub_train``: double-Q target
through the target mixer with the online greedy next action and the target's max next Q,
chosen Q_tot = mixer(is_v) + mixer(adv), 1-step TD, MSE; RMSprop (alpha 0.99, eps 1e-5)
with gradient-norm clipping 10, hard target copies every 200 training steps; config
qplex_sc2.yaml: hypernet_embed 64, adv_hypernet_layers 1, adv_hypernet_embed 64,
num_kernel 4, is_minus_one, weighted_head, double_q, lr 5e-4, epsilon 1.0 -> 0.05 over
50,000 steps). The mixer and the loss match the PyTorch code on random inputs with
copied weights.

One addition to the release's mixer: the global state is layer-normalised before the
hypernetworks (``norm_env_states``, exactly as Mava's QMixingNetwork in the QMIX arm does).
QPLEX was built on SMAC, whose state vector is normalised to [-1, 1]; the JAX SMAX state is
not (|values| up to ~34, feature std up to ~11), and on it the unnormalised duplex mixer
diverged in every configuration tried; with ``norm_env_states=False`` (selected on
medium-4ag-hard and con-10x10x10a) the mixer is the release's exactly.

Everything else is the task's QMIX arm (Mava rec_qmix infrastructure, same file layout):
the per-agent recurrent Q-network (Mava RecQNetwork, deployed greedily as the actor
family's "rec" member), the trajectory replay buffer of 20-step sequences, Sable's
data geometry for this JAX Q-learning family (32 environments, 2 steps and 2 gradient
steps per update), the TD target cut at the episode end. Like pymarl's ``can_sample``,
training starts once the buffer holds a full sequence (Mava's QMIX trains on the
zero-filled buffer for the first updates, which the max-Q advantage term of QPLEX turns
into 1e7-scale targets).
"""
from typing import Any, Dict, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from jax import tree

from mava.networks.distributions import MaskedEpsGreedyDistribution
from mava.systems.ctde.actor_family import DeployedActor

COMMON = dict(gamma=0.99, eps_min=0.05, eps_decay=50000.0, sample_sequence_length=20, epochs=2,
              update_period=200, hypernet_embed=64, adv_hypernet_layers=1, adv_hypernet_embed=64,
              num_kernel=4, is_minus_one=True, weighted_head=True, norm_env_states=True)
# Replay geometry: the QMIX arm's values. Optimiser and state normalisation selected per setting
# by the training-time return / win rate of the last 10 % of training among: the release's
# RMSprop 5e-4 (+ clip 10), Adam 3e-5 and Adam 3e-4 (the QMIX arm's family), with and without
# the state LayerNorm.
HPARAMS: Dict[str, Dict[str, Any]] = {
    "smacv2_5_units": dict(sample_batch_size=64, buffer_size=4000, optim="adam", lr=3e-5,
                            norm_env_states=True),
    "large-4ag-hard": dict(sample_batch_size=64, buffer_size=4000, optim="adam", lr=3e-5,
                            norm_env_states=False),
    "con-7x7x5a": dict(sample_batch_size=64, buffer_size=4000, optim="adam", lr=3e-5,
                          norm_env_states=False),
    "smacv2_10_units": dict(sample_batch_size=64, buffer_size=4000, optim="adam", lr=3e-5,
                            norm_env_states=True),
    "tiny-4ag-hard": dict(sample_batch_size=64, buffer_size=4000, optim="adam", lr=3e-5,
                          norm_env_states=True),
    "con-15x15x23a": dict(sample_batch_size=64, buffer_size=4000, optim="adam", lr=3e-5,
                          norm_env_states=False),
    "smacv2_20_units": dict(sample_batch_size=64, buffer_size=4000, optim="adam", lr=3e-5,
                            norm_env_states=True),
    "medium-4ag-hard": dict(sample_batch_size=64, buffer_size=4000, optim="adam", lr=3e-5,
                            norm_env_states=False),
    "small-4ag-hard": dict(sample_batch_size=64, buffer_size=4000, optim="adam", lr=3e-5,
                          norm_env_states=True),
    "con-10x10x10a": dict(sample_batch_size=64, buffer_size=4000, optim="adam", lr=3e-5,
                          norm_env_states=False),
}
NEG = -9999999.0   # pymarl's value for unavailable actions in the max / argmax

ACTOR_SPEC = dict(kind="rec", torso="mava", pre=[256], post=[256], activation="relu",
                  layer_norm=False, input_norm=False, shared=True, add_agent_id=True,
                  greedy=True)


class _MLP(nn.Module):
    """nn.Sequential(Linear, ReLU, Linear[, ReLU, Linear]) as in the release."""

    sizes: tuple

    @nn.compact
    def __call__(self, x):
        for i, s in enumerate(self.sizes):
            x = nn.Dense(s, name=f"l{i}")(x)
            if i < len(self.sizes) - 1:
                x = nn.relu(x)
        return x


class DMAQMixer(nn.Module):
    """DMAQer + DMAQ_SI_Weight. agent_qs / max_q_i (..., N), states (..., S),
    actions one-hot (..., N, n_actions) -> (..., 1)."""

    n_agents: int
    n_actions: int
    hypernet_embed: int = 64
    adv_hypernet_layers: int = 1
    adv_hypernet_embed: int = 64
    num_kernel: int = 4
    is_minus_one: bool = True
    weighted_head: bool = True
    norm_env_states: bool = True

    def setup(self):
        N, e, ae = self.n_agents, self.hypernet_embed, self.adv_hypernet_embed
        self.hyper_w_final = _MLP((e, N))
        self.V = _MLP((e, N))
        hid = {1: (), 2: (ae,), 3: (ae, ae)}[self.adv_hypernet_layers]
        self.key_extractors = [_MLP(hid + (1,)) for _ in range(self.num_kernel)]
        self.agents_extractors = [_MLP(hid + (N,)) for _ in range(self.num_kernel)]
        self.action_extractors = [_MLP(hid + (N,)) for _ in range(self.num_kernel)]
        if self.norm_env_states:
            self.layer_norm = nn.LayerNorm()

    def si_weight(self, states, actions):
        data = jnp.concatenate([states, actions.reshape(actions.shape[:-2] + (-1,))], axis=-1)
        head = 0.0
        for k_ext, a_ext, s_ext in zip(self.key_extractors, self.agents_extractors,
                                       self.action_extractors):
            x_key = jnp.abs(k_ext(states)) + 1e-10            # (..., 1), repeated over agents
            x_agents = nn.sigmoid(a_ext(states))
            x_action = nn.sigmoid(s_ext(data))
            head = head + x_key * x_agents * x_action
        return head

    def __call__(self, agent_qs, states, actions=None, max_q_i=None, is_v=False):
        if self.norm_env_states:     # Mava's mixer convention (QMixingNetwork norm_env_states)
            states = self.layer_norm(states)
        w_final = jnp.abs(self.hyper_w_final(states)) + 1e-10
        v = self.V(states)
        if self.weighted_head:
            agent_qs = w_final * agent_qs + v
        if is_v:
            return jnp.sum(agent_qs, axis=-1, keepdims=True)
        if self.weighted_head:
            max_q_i = w_final * max_q_i + v
        adv_q = jax.lax.stop_gradient(agent_qs - max_q_i)
        w = self.si_weight(states, actions)
        if self.is_minus_one:
            return jnp.sum(adv_q * (w - 1.0), axis=-1, keepdims=True)
        return jnp.sum(adv_q * w, axis=-1, keepdims=True)

    def init_all(self, agent_qs, states, actions, max_q_i):
        return self(agent_qs, states, actions, max_q_i, False) + self(agent_qs, states, is_v=True)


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




def qplex_loss(mixer, mixer_params, mixer_target_params, q_online, q_target, data_full, gamma):
    """dmaq_qatten_learner.sub_train (mixer "dmaq", double_q) on Mava-layout sequences.
    q_online / q_target: (B, T+1, N, n_actions) over the whole sampled sequence (q_online
    carries the gradient). Returns (loss, (chosen Q_tot, targets))."""
    data = tree.map(lambda x: x[:, :-1, ...], data_full)
    data_next = tree.map(lambda x: x[:, 1:, ...], data_full)
    n_actions = q_online.shape[-1]
    avail = data_full.action_mask
    q_cur = q_online[:, :-1]
    chosen = jnp.squeeze(jnp.take_along_axis(q_cur, data.action[..., None], axis=-1), axis=-1)
    x_mac_out = jnp.where(avail, jax.lax.stop_gradient(q_online), NEG)
    max_action_qvals = jnp.max(x_mac_out[:, :-1], axis=-1)
    actions_onehot = jax.nn.one_hot(data.action, n_actions)
    # targets (double Q): online greedy next action, target network's value of it and max
    target_mac_out = jnp.where(avail[:, 1:], q_target[:, 1:], NEG)
    cur_max_actions = jnp.argmax(x_mac_out[:, 1:], axis=-1)
    target_chosen_qvals = jnp.squeeze(jnp.take_along_axis(target_mac_out, cur_max_actions[..., None],
                                                          axis=-1), axis=-1)
    target_max_qvals = jnp.max(target_mac_out, axis=-1)
    cur_max_onehot = jax.nn.one_hot(cur_max_actions, n_actions)
    ans_chosen = mixer.apply(mixer_params, chosen, data.global_state, is_v=True)
    ans_adv = mixer.apply(mixer_params, chosen, data.global_state, actions_onehot, max_action_qvals,
                          is_v=False)
    chosen_tot = ans_chosen + ans_adv
    t_chosen = mixer.apply(mixer_target_params, target_chosen_qvals, data_next.global_state, is_v=True)
    t_adv = mixer.apply(mixer_target_params, target_chosen_qvals, data_next.global_state,
                        cur_max_onehot, target_max_qvals, is_v=False)
    targets = data.reward + gamma * (1.0 - data_next.term_or_trunc) * (t_chosen + t_adv)
    td_error = chosen_tot - jax.lax.stop_gradient(targets)
    return jnp.mean(td_error ** 2), (chosen_tot, targets)


class Algorithm:
    ADD_AGENT_ID = True
    ROLLOUT = {"num_envs": 32, "rollout_length": 2, "update_batch_size": 1}

    def __init__(self, info):
        self.info = info
        self.cfg = c = {**COMMON, **HPARAMS[info.setting]}
        self.num_agents = info.num_agents
        self.num_envs = info.num_envs
        self.action_dim = info.action_dim
        self.q_net = DeployedActor(ACTOR_SPEC, info.action_dim, info.num_agents)
        self.hidden_dim = ACTOR_SPEC["pre"][-1]
        self.mixer = DMAQMixer(info.num_agents, info.action_dim, c["hypernet_embed"],
                               c["adv_hypernet_layers"], c["adv_hypernet_embed"], c["num_kernel"],
                               c["is_minus_one"], c["weighted_head"], c["norm_env_states"])
        if c["optim"] == "rmsprop":    # torch RMSprop(alpha 0.99, eps 1e-5) after clip_grad_norm_(10)
            self.opt = optax.chain(optax.clip_by_global_norm(10.0),
                                   optax.rmsprop(c["lr"], decay=0.99, eps=1e-5, eps_in_sqrt=False))
        else:                          # the QMIX arm's optimiser (Mava rec_qmix: Adam)
            self.opt = optax.chain(optax.adam(learning_rate=c["lr"]))

    def q_values(self, params, hidden, agents_view, done):
        ones = jnp.ones(agents_view.shape[:-1] + (self.action_dim,), bool)
        return self.q_net.logits_rec(params, hidden, agents_view, ones, done)

    def _zero_hidden(self, batch):
        return jnp.zeros((batch, self.num_agents, self.hidden_dim), jnp.float32)

    def init(self, key):
        c = self.cfg
        q_key, mix_key = jax.random.split(key)
        ex = self.info.observation_example
        online = self.q_net.init(q_key, ex.agents_view, ex.action_mask)
        N = self.num_agents
        mixer_online = self.mixer.init(mix_key, jnp.zeros((1, N)), jnp.zeros((1, ex.global_state.shape[-1])),
                                       jnp.zeros((1, N, self.action_dim)), jnp.zeros((1, N)),
                                       method=DMAQMixer.init_all)
        params = QMIXParams(online, tree.map(jnp.copy, online), mixer_online,
                            tree.map(jnp.copy, mixer_online))
        opt_state = self.opt.init((params.online, params.mixer_online))
        example = Exp(ex.agents_view, ex.action_mask, ex.global_state[0],
                      jnp.zeros((N,), jnp.int32), jnp.zeros((1,), jnp.float32), jnp.zeros((1,), bool))
        buffer = buffer_init(example, self.num_envs, c["buffer_size"])
        return (TrainState(buffer, params, opt_state, jnp.zeros((), jnp.int32)),
                ActCarry(self._zero_hidden(self.num_envs), jnp.zeros((), jnp.int32)))

    def act(self, train_state, carry, observation, prev_done, key):
        c = self.cfg
        t = carry.time_steps
        eps = jnp.maximum(c["eps_min"], 1 - (t / c["eps_decay"]) * (1 - c["eps_min"]))
        h, q = self.q_values(train_state.params.online, carry.hidden_state,
                             observation.agents_view[None], prev_done[None])
        action = MaskedEpsGreedyDistribution(q, eps, observation.action_mask[None]).sample(seed=key)[0]
        return action, ActCarry(h, t + self.num_envs), {}

    def export_actor(self, train_state):
        return dict(ACTOR_SPEC), train_state.params.online

    def _seq_q(self, params, data_full):
        av = jnp.swapaxes(data_full.agents_view, 0, 1)
        done = jnp.broadcast_to(jnp.swapaxes(data_full.term_or_trunc, 0, 1), av.shape[:3])
        _, q = self.q_values(params, self._zero_hidden(av.shape[1]), av, done)
        return jnp.swapaxes(q, 0, 1)

    def update_q(self, params, opt_state, data_full, t_train):
        c = self.cfg
        q_target = self._seq_q(params.target, data_full)

        def loss_fn(online):
            q_params, mixer_params = online
            q_online = self._seq_q(q_params, data_full)
            loss, (chosen, targets) = qplex_loss(self.mixer, mixer_params, params.mixer_target,
                                                 q_online, q_target, data_full, c["gamma"])
            return loss, {"q_loss": loss, "mean_q": jnp.mean(chosen), "mean_target": jnp.mean(targets)}

        grads, info = jax.grad(loss_fn, has_aux=True)((params.online, params.mixer_online))
        grads, info = jax.lax.pmean((grads, info), axis_name="device")
        grads, info = jax.lax.pmean((grads, info), axis_name="batch")
        updates, new_opt_state = self.opt.update(grads, opt_state)
        new_online, new_mixer = optax.apply_updates((params.online, params.mixer_online), updates)
        new_target = optax.periodic_update(new_online, params.target, t_train, c["update_period"])
        new_mixer_target = optax.periodic_update(new_mixer, params.mixer_target, t_train,
                                                 c["update_period"])
        return QMIXParams(new_online, new_target, new_mixer, new_mixer_target), new_opt_state, info

    def train_epochs(self, buffer, params, opt_state, train_steps, key):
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
        obs = traj.obs
        exp = Exp(obs.agents_view, obs.action_mask, obs.global_state[:, :, 0, ...],
                  traj.action.astype(jnp.int32), jnp.mean(traj.reward, axis=-1, keepdims=True),
                  traj.done[..., :1])
        return tree.map(lambda x: jnp.swapaxes(x, 0, 1), exp)

    def update(self, train_state, traj, last_observation, last_done, last_carry, key):
        c = self.cfg
        buffer = buffer_add(train_state.buffer, self.transitions(traj))
        # pymarl can_sample: a full sequence is stored. The predicate is identical in every
        # learner copy; pmax over "batch" keeps it unbatched so lax.cond runs one branch.
        ready = buffer.is_full | (buffer.current_index >= c["sample_sequence_length"])
        ready = jax.lax.pmax(ready.astype(jnp.int32), "batch") > 0

        def do_train(_):
            return self.train_epochs(buffer, train_state.params, train_state.opt_state,
                                     train_state.train_steps, key)

        def skip(_):
            p, o, t, info = jax.eval_shape(do_train, None)
            return (train_state.params, train_state.opt_state, train_state.train_steps,
                    tree.map(lambda s: jnp.zeros(s.shape, s.dtype), info))

        params, opt_state, train_steps, info = jax.lax.cond(ready, do_train, skip, None)
        return TrainState(buffer, params, opt_state, train_steps), info
