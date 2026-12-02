"""CTDE training algorithm: recurrent HAPPO.

HAPPO -- Heterogeneous-Agent PPO (Kuba et al., "Trust Region Policy Optimisation in
Multi-Agent Reinforcement Learning", ICLR 2022; HARL, JMLR 2024). Agents keep their
own (non-shared) recurrent policies; in every minibatch they are updated one after
another in a random order, each with the PPO objective on the advantage multiplied
by the probability ratios (new/old) of the agents updated before it (the
multi-agent advantage decomposition); the critic is a centralised recurrent V(s).

Port of Mava's JAX implementation ``mava/systems/ppo/rec_happo.py`` on branch
``feat/happo`` (instadeepai/Mava @ c5c81a2, 2024-08-02) -- the Mava-family HAPPO whose
per-task tuned hyperparameters MAGPO (Li et al., ICLR 2026) publishes in
``experiment_data/params.csv`` (rows ``happo``), used here -- moved onto the
interface and onto Mava @ 160ecf94's API. As in that file: no agent id
(``add_agent_id: False``), per-agent actor parameters and Adam states, a fresh random
agent order per minibatch, the advantage of agent 0 (the centralised critic's
value is the same for every agent), the factor updated with the just-updated
agent's ratio on the minibatch.
"""
from typing import Any, Dict, NamedTuple, Tuple

import jax
import jax.numpy as jnp
import optax
from jax import tree

from mava.networks import RecurrentValueNet
from mava.networks.torsos import MLPTorso
from mava.systems.ctde.actor_family import DeployedActor
from mava.utils.multistep import calculate_gae

# Mava feat/happo rec_happo.yaml defaults not in the tuned table.
COMMON = dict(gamma=0.99, gae_lambda=0.95, vf_coef=0.5, hidden_state_dim=128)
# Per-task tuned values, MAGPO experiment_data/params.csv (system happo).
HPARAMS: Dict[str, Dict[str, Any]] = {
    "smacv2_5_units": dict(num_minibatches=2, max_grad_norm=5.0, ppo_epochs=8, clip_eps=0.1,
                           recurrent_chunk_size=32, ent_coef=1e-05, critic_lr=0.00025,
                           actor_lr=0.00025),
    "large-4ag-hard": dict(num_minibatches=8, max_grad_norm=5.0, ppo_epochs=8, clip_eps=0.05,
                            recurrent_chunk_size=32, ent_coef=0.01, critic_lr=0.0005,
                            actor_lr=0.0005),
    "con-7x7x5a": dict(num_minibatches=2, max_grad_norm=5.0, ppo_epochs=8, clip_eps=0.2,
                       recurrent_chunk_size=16, ent_coef=0.0, critic_lr=0.0005,
                       actor_lr=0.0005),
    "smacv2_10_units": dict(num_minibatches=4, max_grad_norm=0.5, ppo_epochs=4, clip_eps=0.05,
                            recurrent_chunk_size=128, ent_coef=0.0, critic_lr=0.00025,
                            actor_lr=0.00025),
    "tiny-4ag-hard": dict(num_minibatches=8, max_grad_norm=0.5, ppo_epochs=8, clip_eps=0.1,
                          recurrent_chunk_size=16, ent_coef=0.0, critic_lr=0.0005,
                          actor_lr=0.0005),
    "con-15x15x23a": dict(num_minibatches=8, max_grad_norm=10.0, ppo_epochs=4, clip_eps=0.05,
                          recurrent_chunk_size=128, ent_coef=0.01, critic_lr=0.0005,
                          actor_lr=0.0005),
    "smacv2_20_units": dict(num_minibatches=4, max_grad_norm=0.5, ppo_epochs=4, clip_eps=0.05,
                            recurrent_chunk_size=128, ent_coef=0.0, critic_lr=0.00025,
                            actor_lr=0.00025),
    "medium-4ag-hard": dict(num_minibatches=8, max_grad_norm=5.0, ppo_epochs=8, clip_eps=0.05,
                            recurrent_chunk_size=32, ent_coef=0.01, critic_lr=0.0005,
                            actor_lr=0.0005),
    "small-4ag-hard": dict(num_minibatches=8, max_grad_norm=0.5, ppo_epochs=8, clip_eps=0.1,
                          recurrent_chunk_size=16, ent_coef=0.0, critic_lr=0.0005,
                          actor_lr=0.0005),
    "con-10x10x10a": dict(num_minibatches=8, max_grad_norm=10.0, ppo_epochs=4, clip_eps=0.05,
                          recurrent_chunk_size=128, ent_coef=0.01, critic_lr=0.0005,
                          actor_lr=0.0005),
}

CENTRALISED_CRITIC = True

ACTOR_SPEC = dict(kind="rec", torso="mava", pre=[128], post=[128], activation="relu",
                  layer_norm=False, input_norm=False, shared=False, add_agent_id=False)


def add_batch_dim(x):
    return tree.map(lambda a: a[jnp.newaxis, ...], x)


class Params(NamedTuple):
    actor_params: Any
    critic_params: Any


class OptStates(NamedTuple):
    actor_opt_state: Any
    critic_opt_state: Any


class TrainState(NamedTuple):
    params: Params
    opt_states: OptStates


class HiddenStates(NamedTuple):
    policy_hidden_state: Any
    critic_hidden_state: Any


class _GAEBatch(NamedTuple):
    done: Any
    value: Any
    reward: Any


class Algorithm:
    ADD_AGENT_ID = False

    def __init__(self, info):
        self.info = info
        self.cfg = {**COMMON, **HPARAMS[info.setting]}
        c = self.cfg
        self.num_agents = info.num_agents
        self.num_envs = info.num_envs
        self.rollout_length = info.rollout_length
        if c["recurrent_chunk_size"] is None:
            c["recurrent_chunk_size"] = self.rollout_length
        assert self.rollout_length % c["recurrent_chunk_size"] == 0
        assert self.num_envs % c["num_minibatches"] == 0

        self.actor = DeployedActor(ACTOR_SPEC, info.action_dim, info.num_agents)
        self.critic = RecurrentValueNet(
            pre_torso=MLPTorso(layer_sizes=[128], activation="relu", use_layer_norm=False),
            post_torso=MLPTorso(layer_sizes=[128], activation="relu", use_layer_norm=False),
            hidden_state_dim=c["hidden_state_dim"],
            centralised_critic=CENTRALISED_CRITIC,
        )
        self.actor_optim = optax.chain(optax.clip_by_global_norm(c["max_grad_norm"]),
                                       optax.adam(c["actor_lr"], eps=1e-5))
        self.critic_optim = optax.chain(optax.clip_by_global_norm(c["max_grad_norm"]),
                                        optax.adam(c["critic_lr"], eps=1e-5))

    # ------------------------------------------------------------------------------
    def _carry(self):
        z = jnp.zeros((self.num_envs, self.num_agents, self.cfg["hidden_state_dim"]), jnp.float32)
        return HiddenStates(z, jnp.zeros_like(z))

    def init(self, key):
        actor_key, critic_key = jax.random.split(key)
        ex = self.info.observation_example
        actor_params = self.actor.init(actor_key, ex.agents_view, ex.action_mask)
        init_obs = tree.map(lambda x: jnp.repeat(x[jnp.newaxis, ...], self.num_envs, axis=0), ex)
        init_obs = add_batch_dim(init_obs)
        init_done = jnp.zeros((1, self.num_envs, self.num_agents), dtype=bool)
        carry = self._carry()
        critic_params = self.critic.init(critic_key, carry.critic_hidden_state, (init_obs, init_done))
        params = Params(actor_params, critic_params)
        opt = OptStates(jax.vmap(self.actor_optim.init)(actor_params),
                        self.critic_optim.init(critic_params))
        return TrainState(params, opt), carry

    def act(self, train_state, carry, observation, prev_done, key):
        params = train_state.params
        ac_in = (add_batch_dim(observation), prev_done[jnp.newaxis, :])
        policy_h, pi = self.actor.apply(params.actor_params, carry.policy_hidden_state, ac_in)
        critic_h, value = self.critic.apply(params.critic_params, carry.critic_hidden_state, ac_in)
        action = pi.sample(seed=key)
        log_prob = pi.log_prob(action)
        action, log_prob, value = action.squeeze(0), log_prob.squeeze(0), value.squeeze(0)
        return action, HiddenStates(policy_h, critic_h), {"value": value, "log_prob": log_prob}

    def export_actor(self, train_state):
        return dict(ACTOR_SPEC), train_state.params.actor_params

    # ------------------------------------------------------------------------------
    def update(self, train_state, traj, last_observation, last_done, last_carry, key):
        c = self.cfg
        params, opt_states = train_state
        ac_in = (add_batch_dim(last_observation), last_done[jnp.newaxis, :])
        _, final_val = self.critic.apply(params.critic_params, last_carry.critic_hidden_state, ac_in)
        final_val = final_val.squeeze(0)
        value, log_prob_old = traj.extras["value"], traj.extras["log_prob"]
        advantages, targets = calculate_gae(_GAEBatch(traj.done, value, traj.reward), final_val,
                                            last_done, c["gamma"], c["gae_lambda"])
        batch_traj = (traj.done, traj.action, value, log_prob_old, traj.obs, traj.act_carry)

        def _actor_loss_fn(agent_params, agent_bt, gae, key):
            done, action, _, old_lp, obs, hs = agent_bt
            _, actor_policy = self.actor.agent_apply(agent_params, hs.policy_hidden_state[0],
                                                     (obs, done))
            log_prob = actor_policy.log_prob(action)
            ratio = jnp.exp(log_prob - old_lp)
            gae = (gae - gae.mean()) / (gae.std() + 1e-8)
            loss1 = ratio * gae
            loss2 = jnp.clip(ratio, 1.0 - c["clip_eps"], 1.0 + c["clip_eps"]) * gae
            actor_loss = -jnp.minimum(loss1, loss2).mean()
            entropy = actor_policy.entropy(seed=key).mean()
            total = actor_loss - c["ent_coef"] * entropy
            return total, (actor_loss, entropy)

        def _critic_loss_fn(critic_params, bt, targets):
            done, _, old_value, _, obs, hs = bt
            _, v = self.critic.apply(critic_params, hs.critic_hidden_state[0], (obs, done))
            v_clipped = old_value + (v - old_value).clip(-c["clip_eps"], c["clip_eps"])
            vl = jnp.square(v - targets)
            vl_clipped = jnp.square(v_clipped - targets)
            value_loss = 0.5 * jnp.maximum(vl, vl_clipped).mean()
            return c["vf_coef"] * value_loss, value_loss

        def _agent_slice(bt, agent):
            done, action, value, old_lp, obs, hs = bt
            take = lambda x: x[:, :, agent]
            return (take(done), take(action), take(value), take(old_lp), tree.map(take, obs),
                    HiddenStates(hs.policy_hidden_state[:, :, agent],
                                 hs.critic_hidden_state[:, :, agent]))

        def _update_minibatch(state, batch_info):
            params, opt_states, key = state
            bt, adv, tgt = batch_info
            # rec_happo: "we assume advantages are the same over all agents"
            adv_factor = adv[:, :, 0]
            agents_params = params.actor_params
            agents_opt = opt_states.actor_opt_state
            key, shuffle_key = jax.random.split(key)
            shuffled_agents = jax.random.permutation(shuffle_key, self.num_agents)
            actor_infos = []
            for i in range(self.num_agents):
                agent = shuffled_agents[i]
                key, entropy_key = jax.random.split(key)
                agent_params = tree.map(lambda x: x[agent], agents_params)
                agent_opt = tree.map(lambda x: x[agent], agents_opt)
                agent_bt = _agent_slice(bt, agent)
                a_info, a_grads = jax.value_and_grad(_actor_loss_fn, has_aux=True)(
                    agent_params, agent_bt, adv_factor, entropy_key)
                a_grads, a_info = jax.lax.pmean((a_grads, a_info), axis_name="batch")
                a_grads, a_info = jax.lax.pmean((a_grads, a_info), axis_name="device")
                a_upd, new_agent_opt = self.actor_optim.update(a_grads, agent_opt)
                new_agent_params = optax.apply_updates(agent_params, a_upd)
                agents_params = tree.map(lambda x, y: x.at[agent].set(y), agents_params,
                                         new_agent_params)
                agents_opt = tree.map(lambda x, y: x.at[agent].set(y), agents_opt, new_agent_opt)
                # multi-agent advantage decomposition: weight the next agents' advantage
                done, action, _, old_lp, obs, hs = agent_bt
                _, new_pi = self.actor.agent_apply(new_agent_params, hs.policy_hidden_state[0],
                                                   (obs, done))
                adv_factor = adv_factor * jnp.exp(new_pi.log_prob(action) - old_lp)
                actor_infos.append(a_info)
            c_info, c_grads = jax.value_and_grad(_critic_loss_fn, has_aux=True)(
                params.critic_params, bt, tgt)
            c_grads, c_info = jax.lax.pmean((c_grads, c_info), axis_name="batch")
            c_grads, c_info = jax.lax.pmean((c_grads, c_info), axis_name="device")
            c_upd, c_opt = self.critic_optim.update(c_grads, opt_states.critic_opt_state)
            new_params = Params(agents_params, optax.apply_updates(params.critic_params, c_upd))
            actor_loss = jnp.mean(jnp.stack([x[1][0] for x in actor_infos]))
            entropy = jnp.mean(jnp.stack([x[1][1] for x in actor_infos]))
            info = {"total_loss": c_info[0] + actor_loss, "value_loss": c_info[1],
                    "actor_loss": actor_loss, "entropy": entropy}
            return (new_params, OptStates(agents_opt, c_opt), key), info

        def _update_epoch(update_state, _):
            params, opt_states, key = update_state
            key, shuffle_key, entropy_key = jax.random.split(key, 3)
            chunk = c["recurrent_chunk_size"]
            n_chunks = self.rollout_length // chunk
            batch = (batch_traj, advantages, targets)
            batch = tree.map(lambda x: x.reshape(chunk, self.num_envs * n_chunks, *x.shape[2:]), batch)
            perm = jax.random.permutation(shuffle_key, self.num_envs * n_chunks)
            batch = tree.map(lambda x: jnp.take(x, perm, axis=1), batch)
            batch = tree.map(lambda x: jnp.reshape(x, (x.shape[0], c["num_minibatches"], -1,
                                                       *x.shape[2:])), batch)
            minibatches = tree.map(lambda x: jnp.swapaxes(x, 1, 0), batch)
            (params, opt_states, entropy_key), info = jax.lax.scan(
                _update_minibatch, (params, opt_states, entropy_key), minibatches)
            return (params, opt_states, key), info

        (params, opt_states, _), info = jax.lax.scan(
            _update_epoch, (params, opt_states, key), None, c["ppo_epochs"])
        return TrainState(params, opt_states), info
