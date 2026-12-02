"""CTDE training algorithm: MAGPO (or its CTDS ablation).

MAGPO -- Multi-Agent Guided Policy Optimization (Li, Xie, Lu, ICLR 2026,
arXiv:2507.18059). Port of the authors' implementation
liyheng/MAGPO @ d2ac38b9 ``mava/systems/gpo/anakin/rec_magpo.py`` (Mava @ 160ecf94
plus the authors' later fix that pushes the learner's RNN state forward during
the rollout, commit d2ac38b "fix bugs"). A centralised autoregressive guider (Sable's retention network,
mava.networks.SableNetwork) collects the data; it is trained with PPO plus a
double clip and a masked KL that keep it within ratio (1/delta, delta) of the
decentralised learner; the learner (a recurrent actor, Mava's RecurrentActor) is
trained by KL towards the guider plus an alpha-weighted PPO auxiliary loss.
Per-task hyperparameters: MAGPO's ``experiment_data/params.csv`` (rows ``magpo``).

VARIANT = "ctds": the paper's on-policy CTDS baseline (Sec. 5: "MAGPO without double
clipping, masking, and the RL auxiliary loss"): the guider is trained by plain PPO
(no inner clip to the learner, no KL), the learner by KL distillation only (alpha 0).
No CTDS code is released; this is that sentence applied to the MAGPO code, with
MAGPO's per-task hyperparameters.
"""
from typing import Any, Dict, NamedTuple

import jax
import jax.lax as lax
import jax.numpy as jnp
import optax
import tensorflow_probability.substrates.jax.distributions as tfd
from jax import tree

from mava.networks import SableNetwork
from mava.networks.utils.sable import get_init_hidden_state
from mava.systems.ctde.actor_family import DeployedActor
from mava.utils.jax_utils import concat_time_and_agents
from mava.utils.multistep import calculate_gae
from mava.utils.network_utils import get_action_head

VARIANT = "magpo"

# rec_magpo.yaml defaults (liyheng/MAGPO @ d2ac38b, mava/configs/system/gpo/rec_magpo.yaml)
COMMON = dict(gamma=0.99, gae_lambda=0.95, vf_coef=0.5, timestep_positional_encoding=True,
              hidden_state_dim=128)
# MAGPO experiment_data/params.csv, rows "magpo"
HPARAMS: Dict[str, Dict[str, Any]] = {
    "smacv2_5_units": dict(num_minibatches=1, max_grad_norm=5.0, embed_dim=64, ppo_epochs=10,
                           clip_eps=0.05, decay_scaling_factor=0.5, n_head=1, ent_coef=0.001,
                           n_block=1, actor_lr=0.001, alpha=8.0, clip_gpo=1.5),
    "large-4ag-hard": dict(num_minibatches=4, max_grad_norm=10.0, embed_dim=128, ppo_epochs=5,
                            clip_eps=0.1, decay_scaling_factor=0.5, n_head=1, ent_coef=0.01,
                            n_block=1, actor_lr=0.0005, alpha=2.0, clip_gpo=2.0),
    "con-7x7x5a": dict(num_minibatches=8, max_grad_norm=0.5, embed_dim=128, ppo_epochs=5,
                       clip_eps=0.1, decay_scaling_factor=0.8, n_head=1, ent_coef=0.001,
                       n_block=3, actor_lr=0.0005, alpha=4.0, clip_gpo=2.0),
    "smacv2_10_units": dict(num_minibatches=2, max_grad_norm=0.5, embed_dim=64, ppo_epochs=10,
                            clip_eps=0.1, decay_scaling_factor=0.3, n_head=1, ent_coef=0.001,
                            n_block=2, actor_lr=0.00025, alpha=4.0, clip_gpo=3.0),
    "tiny-4ag-hard": dict(num_minibatches=2, max_grad_norm=0.5, embed_dim=128, ppo_epochs=5,
                          clip_eps=0.1, decay_scaling_factor=0.3, n_head=1, ent_coef=0.01,
                          n_block=3, actor_lr=0.0005, alpha=2.0, clip_gpo=1.3),
    "con-15x15x23a": dict(num_minibatches=8, max_grad_norm=10.0, embed_dim=128, ppo_epochs=5,
                          clip_eps=0.05, decay_scaling_factor=0.3, n_head=2, ent_coef=0.01,
                          n_block=1, actor_lr=0.001, alpha=4.0, clip_gpo=1.5),
    "smacv2_20_units": dict(num_minibatches=2, max_grad_norm=0.5, embed_dim=64, ppo_epochs=10,
                            clip_eps=0.1, decay_scaling_factor=0.3, n_head=1, ent_coef=0.001,
                            n_block=2, actor_lr=0.00025, alpha=4.0, clip_gpo=3.0),
    "medium-4ag-hard": dict(num_minibatches=4, max_grad_norm=10.0, embed_dim=128, ppo_epochs=5,
                            clip_eps=0.1, decay_scaling_factor=0.5, n_head=1, ent_coef=0.01,
                            n_block=1, actor_lr=0.0005, alpha=2.0, clip_gpo=2.0),
    "small-4ag-hard": dict(num_minibatches=2, max_grad_norm=0.5, embed_dim=128, ppo_epochs=5,
                          clip_eps=0.1, decay_scaling_factor=0.3, n_head=1, ent_coef=0.01,
                          n_block=3, actor_lr=0.0005, alpha=2.0, clip_gpo=1.3),
    "con-10x10x10a": dict(num_minibatches=8, max_grad_norm=10.0, embed_dim=128, ppo_epochs=5,
                          clip_eps=0.05, decay_scaling_factor=0.3, n_head=2, ent_coef=0.01,
                          n_block=1, actor_lr=0.001, alpha=4.0, clip_gpo=1.5),
}

ACTOR_SPEC = dict(kind="rec", torso="mava", pre=[128], post=[128], activation="relu",
                  layer_norm=False, input_norm=False, shared=True, add_agent_id=True)


class SableNetworkConfig(NamedTuple):
    n_block: int
    n_head: int
    embed_dim: int


class MemoryConfig(NamedTuple):
    type: str
    decay_scaling_factor: float
    timestep_positional_encoding: bool
    timestep_chunk_size: Any
    chunk_size: int


class Params(NamedTuple):
    guider_params: Any
    actor_params: Any


class OptStates(NamedTuple):
    guider_opt_state: Any
    actor_opt_state: Any


class TrainState(NamedTuple):
    params: Params
    opt_states: OptStates


class HiddenStates(NamedTuple):
    sable_hidden_state: Any
    policy_hidden_state: Any


class _GAEBatch(NamedTuple):
    done: Any
    value: Any
    reward: Any


def forward_reshape(batch_tree, num_agents):
    """(N, T*A, ...) -> (T, N, A, ...)"""

    def reshape(x):
        n, ta, *rest = x.shape
        t = ta // num_agents
        x = x.reshape(n, t, num_agents, *rest)
        return jnp.transpose(x, (1, 0, 2, *range(3, x.ndim)))

    return tree.map(reshape, batch_tree)


def backward_reshape_logits(x):
    """(T, N, A, ...) -> (N, T*A, ...)"""
    t, n, a, *rest = x.shape
    x = jnp.transpose(x, (1, 0, 2, *range(3, x.ndim)))
    return x.reshape(n, t * a, *rest)


class Algorithm:
    ADD_AGENT_ID = True

    def __init__(self, info):
        self.info = info
        c = self.cfg = {**COMMON, **HPARAMS[info.setting]}
        if VARIANT == "ctds":
            c["alpha"] = 0.0
        self.n_agents = info.num_agents
        self.num_envs = info.num_envs
        self.rollout_length = info.rollout_length
        self.net_config = SableNetworkConfig(c["n_block"], c["n_head"], c["embed_dim"])
        memory_config = MemoryConfig("rec_sable", c["decay_scaling_factor"],
                                     c["timestep_positional_encoding"], None,
                                     self.rollout_length * self.n_agents)
        _, action_space_type = get_action_head(info.action_spec)
        self.sable = SableNetwork(n_agents=self.n_agents, n_agents_per_chunk=self.n_agents,
                                  action_dim=info.action_dim, net_config=self.net_config,
                                  memory_config=memory_config,
                                  action_space_type=action_space_type)
        self.actor = DeployedActor(ACTOR_SPEC, info.action_dim, info.num_agents)
        # MAGPO uses one learning rate (system.actor_lr) for both guider and learner
        self.guider_optim = optax.chain(optax.clip_by_global_norm(c["max_grad_norm"]),
                                        optax.adam(c["actor_lr"], eps=1e-5))
        self.actor_optim = optax.chain(optax.clip_by_global_norm(c["max_grad_norm"]),
                                       optax.adam(c["actor_lr"], eps=1e-5))

    def _sable_act(self, guider_params, obs, hstates, key):
        return self.sable.apply(guider_params, obs, hstates, key, method="get_actions")

    # ------------------------------------------------------------------------------
    def init(self, key):
        actor_key, net_key = jax.random.split(key)
        ex = self.info.observation_example
        init_obs = tree.map(lambda x: x[jnp.newaxis, ...], ex)
        init_hs = get_init_hidden_state(self.net_config, self.num_envs)
        init_hs = tree.map(lambda x: x[0, jnp.newaxis], init_hs)
        guider_params = self.sable.init(net_key, init_obs, init_hs, net_key, method="get_actions")
        actor_params = self.actor.init(actor_key, ex.agents_view, ex.action_mask)
        params = Params(guider_params, actor_params)
        opt = OptStates(self.guider_optim.init(guider_params), self.actor_optim.init(actor_params))
        carry = HiddenStates(get_init_hidden_state(self.net_config, self.num_envs),
                             jnp.zeros((self.num_envs, self.n_agents, self.cfg["hidden_state_dim"]),
                                       jnp.float32))
        return TrainState(params, opt), carry

    def act(self, train_state, carry, observation, prev_done, key):
        params = train_state.params
        action, log_prob, value, sable_hs = self._sable_act(
            params.guider_params, observation, carry.sable_hidden_state, key)
        # Push forward the learner's RNN (authors' fix, liyheng/MAGPO d2ac38b)
        batched_obs = tree.map(lambda x: x[jnp.newaxis, :], observation)
        policy_hs, _ = self.actor.apply(params.actor_params, carry.policy_hidden_state,
                                        (batched_obs, prev_done[jnp.newaxis, :]))
        return action, HiddenStates(sable_hs, policy_hs), {"value": value, "log_prob": log_prob}

    def post_step(self, carry, done):
        # Reset Sable's hidden state where the episode ended (rec_magpo _env_step)
        d = done[:, 0]
        d = jnp.expand_dims(d, (1, 2, 3, 4))
        sable_hs = tree.map(lambda hs: jnp.where(d, jnp.zeros_like(hs), hs), carry.sable_hidden_state)
        return HiddenStates(sable_hs, carry.policy_hidden_state)

    def export_actor(self, train_state):
        return dict(ACTOR_SPEC), train_state.params.actor_params

    # ------------------------------------------------------------------------------
    def update(self, train_state, traj, last_observation, last_done, last_carry, key):
        c = self.cfg
        n_agents = self.n_agents
        params, opt_states = train_state
        # Sable's hidden state at the start of the rollout (rec_magpo: prev_sable_hstates)
        prev_sable_hstates = tree.map(lambda x: x[0], traj.act_carry.sable_hidden_state)
        key, final_val_key = jax.random.split(key)
        _, _, last_val, _ = self._sable_act(params.guider_params, last_observation,
                                            last_carry.sable_hidden_state, final_val_key)
        value, old_log_prob = traj.extras["value"], traj.extras["log_prob"]
        advantages, targets = calculate_gae(_GAEBatch(traj.done, value, traj.reward), last_val,
                                            last_done, c["gamma"], c["gae_lambda"])
        traj_batch = dict(done=traj.done, action=traj.action, value=value, log_prob=old_log_prob,
                          obs=traj.obs, policy_hs=traj.act_carry.policy_hidden_state)
        log_lo, log_hi = jnp.log(1.0 / c["clip_gpo"]), jnp.log(c["clip_gpo"])
        magpo = VARIANT == "magpo"

        def _actor_policy(actor_params, tb):
            obs, done, hidden = forward_reshape((tb["obs"], tb["done"], tb["policy_hs"]), n_agents)
            _, pi = self.actor.apply(actor_params, hidden[0], (obs, done))
            return pi

        def _guider_loss_fn(guider_params, actor_params, tb, gae, value_targets, prev_hs, rng):
            value, guider_log_prob, guider_entropy, guider_policy = self.sable.apply(
                guider_params, tb["obs"], tb["action"], prev_hs, tb["done"], rng)
            actor_pi = _actor_policy(actor_params, tb)
            actor_logits = backward_reshape_logits(actor_pi.distribution.logits)
            actor_dist = tfd.Categorical(logits=actor_logits)
            kl_loss = tfd.kl_divergence(guider_policy, lax.stop_gradient(actor_dist))
            actor_log_prob = actor_dist.log_prob(tb["action"])
            ratio = jnp.exp(guider_log_prob - tb["log_prob"])
            if magpo:
                clipped_ratio = jnp.exp(jnp.clip(guider_log_prob - actor_log_prob, log_lo, log_hi)
                                        + actor_log_prob - tb["log_prob"])
                mask = jnp.select([guider_log_prob - actor_log_prob < log_lo,
                                   guider_log_prob - actor_log_prob > log_hi], [1, 1], 0)
                kl_loss = (kl_loss * mask).mean()
            else:  # CTDS: plain PPO guider, no constraint towards the learner
                clipped_ratio = ratio
                kl_loss = 0.0 * kl_loss.mean()
            gae = (gae - gae.mean()) / (gae.std() + 1e-8)
            loss1 = ratio * gae
            loss2 = jnp.clip(clipped_ratio, 1.0 - c["clip_eps"], 1.0 + c["clip_eps"]) * gae
            guider_loss = -jnp.minimum(loss1, loss2).mean()
            guider_entropy = guider_entropy.mean()
            v_clipped = tb["value"] + (value - tb["value"]).clip(-c["clip_eps"], c["clip_eps"])
            vl = jnp.square(value - value_targets)
            vl_clipped = jnp.square(v_clipped - value_targets)
            value_loss = 0.5 * jnp.maximum(vl, vl_clipped).mean()
            total = guider_loss + kl_loss - c["ent_coef"] * guider_entropy + c["vf_coef"] * value_loss
            return total, (guider_loss, guider_entropy, value_loss, kl_loss)

        def _actor_loss_fn(actor_params, guider_params, tb, gae, prev_hs, rng):
            _, _, _, guider_policy = self.sable.apply(
                guider_params, tb["obs"], tb["action"], prev_hs, tb["done"], rng)
            actor_pi = _actor_policy(actor_params, tb)
            actor_dist = tfd.Categorical(logits=backward_reshape_logits(actor_pi.distribution.logits))
            actor_log_prob = actor_dist.log_prob(tb["action"])
            kl_loss = tfd.kl_divergence(lax.stop_gradient(guider_policy), actor_dist).mean()
            ratio = jnp.exp(actor_log_prob - tb["log_prob"])
            gae = (gae - gae.mean()) / (gae.std() + 1e-8)
            loss1 = ratio * gae
            loss2 = jnp.clip(ratio, 1.0 - c["clip_eps"], 1.0 + c["clip_eps"]) * gae
            actor_loss = -jnp.minimum(loss1, loss2).mean()
            total = actor_loss * c["alpha"] + kl_loss
            return total, (actor_loss, kl_loss)

        def _update_minibatch(state, batch_info):
            params, opt_states, key = state
            tb, adv, tgt, prev_hs = batch_info
            key, entropy_key = jax.random.split(key)
            g_info, g_grads = jax.value_and_grad(_guider_loss_fn, has_aux=True)(
                params.guider_params, params.actor_params, tb, adv, tgt, prev_hs, entropy_key)
            a_info, a_grads = jax.value_and_grad(_actor_loss_fn, has_aux=True)(
                params.actor_params, params.guider_params, tb, adv, prev_hs, entropy_key)
            g_grads, g_info = jax.lax.pmean((g_grads, g_info), axis_name="batch")
            g_grads, g_info = jax.lax.pmean((g_grads, g_info), axis_name="device")
            a_grads, a_info = jax.lax.pmean((a_grads, a_info), axis_name="batch")
            a_grads, a_info = jax.lax.pmean((a_grads, a_info), axis_name="device")
            g_upd, g_opt = self.guider_optim.update(g_grads, opt_states.guider_opt_state)
            a_upd, a_opt = self.actor_optim.update(a_grads, opt_states.actor_opt_state)
            new_params = Params(optax.apply_updates(params.guider_params, g_upd),
                                optax.apply_updates(params.actor_params, a_upd))
            t1, (guider_loss, entropy, value_loss, kl_loss) = g_info
            t2, (actor_loss, _) = a_info
            info = {"total_loss": t1 + t2, "value_loss": value_loss, "actor_loss": actor_loss,
                    "guider_loss": guider_loss, "kl_loss": kl_loss, "entropy": entropy}
            return (new_params, OptStates(g_opt, a_opt), key), info

        def _update_epoch(update_state, _):
            params, opt_states, key = update_state
            key, batch_shuffle_key, agent_shuffle_key, entropy_key = jax.random.split(key, 4)
            batch_perm = jax.random.permutation(batch_shuffle_key, self.num_envs)
            batch = (traj_batch, advantages, targets)
            batch = tree.map(lambda x: jnp.take(x, batch_perm, axis=1), batch)
            prev_hs = tree.map(lambda x: jnp.take(x, batch_perm, axis=0), prev_sable_hstates)
            agent_perm = jax.random.permutation(agent_shuffle_key, n_agents)
            batch = tree.map(lambda x: jnp.take(x, agent_perm, axis=2), batch)
            batch = tree.map(concat_time_and_agents, batch)
            minibatches = tree.map(
                lambda x: jnp.reshape(x, (c["num_minibatches"], -1, *x.shape[1:])), batch)
            prev_hs_mb = tree.map(
                lambda x: jnp.reshape(x, (c["num_minibatches"], -1, *x.shape[1:])), prev_hs)
            (params, opt_states, entropy_key), info = jax.lax.scan(
                _update_minibatch, (params, opt_states, entropy_key), (*minibatches, prev_hs_mb))
            return (params, opt_states, key), info

        (params, opt_states, _), info = jax.lax.scan(
            _update_epoch, (params, opt_states, key), None, c["ppo_epochs"])
        return TrainState(params, opt_states), info
