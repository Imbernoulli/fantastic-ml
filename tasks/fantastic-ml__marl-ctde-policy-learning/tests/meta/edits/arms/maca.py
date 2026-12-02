"""CTDE training algorithm: MACA (multi-level advantage credit assignment).

MACA (Zhao & Xie, "Multi-level Advantage Credit Assignment for Cooperative
Multi-Agent Reinforcement Learning", AISTATS 2025). Port of the authors' code
TongTongX/MACA @ 9907220 (HARL-based PyTorch): algorithm ``mappo_t``
(harl/algorithms/actors/mappo_t.py, harl/algorithms/critics/trans_v_critic.py,
harl/models/base/transformer.py, harl/runners/on_policy_ta_runner.py,
harl/common/buffers/on_policy_critic_buffer_ep_full.py, harl/common/valuenorm.py)
with its default configuration ``harl/configs/algos_cfgs/mappo_t.yaml``.

* A transformer critic over the agents' observations (one encoder block, 1 head,
  n_embd 64, zs 256, T-Fixup init, AdamW wd 0.01 betas (0.9, 0.95), cosine LR with a
  10-iteration warm-up to 0.1x) predicts V(s), Q(s, a) and E_pi Q(s, .), each with
  its own ValueNorm, trained with clipped Huber losses (coefficients 1, 0.5, 1).
* The attention rollout of the encoder defines, per agent, the agents whose actions
  are "correlated" with its own (attention >= 1/n); the critic re-evaluates Q with
  those agents' actions marginalised by the policy (the group baseline) and with
  only the agent's own action marginalised (the COMA baseline).
* The advantage of agent i is  E_pi-return-to-go - [w_self * Q_coma + w_group * Q_group
  + w_joint * E_pi Q], with attention-derived weights (vq_bsln_coef = vq_coma_bsln_coef
  = 0.3), normalised over the batch.
* Decentralised actors: one shared HARL MLP policy ([128, 128], ReLU, LayerNorm,
  input feature norm), PPO with clip 0.1, 10 epochs, one minibatch, entropy 0.01.

One deviation in the method: the counterfactual baselines vq / vq_coma are converted to
return units before they are mixed with the denormalised eq values (VQ_DENORMALIZE; the
reference mixes normalised and return units).

Deviations forced by the harness or the environments:
data comes from the harness's 128 environments x 128 steps per iteration instead of
HARL's 20 threads x 200; HARL's per-agent `active_masks` (dead agents) are not
available from Mava's environments, so every agent-step is active; truncation is
known only where the environment reports it (Jumanji's discount; JaxMARL SMAX ends
every episode as a termination, as all of Mava's systems treat it). The same
hyperparameters (MACA's SMACv2 defaults) are used in every setting: MACA publishes
no per-task tuning.
"""
import math
from functools import partial
from typing import Any, Dict, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from jax import tree

from mava.systems.ctde.actor_family import DeployedActor

# harl/configs/algos_cfgs/mappo_t.yaml (model / transformer / algo)
CFG = dict(
    lr=0.0005, critic_lr=0.0005, opti_eps=1e-5, ppo_epoch=10, critic_epoch=10, clip_param=0.1,
    actor_num_mini_batch=1, critic_num_mini_batch=1, entropy_coef=0.01, value_loss_coef=1.0,
    max_grad_norm=10.0, gamma=0.99, gae_lambda=0.95, huber_delta=10.0,
    n_encode_layer=1, n_head=1, n_embd=64, zs_dim=256, bias=True, wght_decay=0.01,
    betas=(0.9, 0.95), warmup_epochs=10, q_value_loss_coef=0.5, eq_value_loss_coef=1.0,
    att_sigma=1.0, vq_bsln_coef=0.3, vq_coma_bsln_coef=0.3, valuenorm_beta=0.99999,
)
HPARAMS: Dict[str, Dict[str, Any]] = {}   # MACA publishes no per-task tuning
# Unit fix (the one deviation in the method itself): on_policy_ta_runner.train (l.473-488)
# combines the counterfactual Q values vq / vq_coma exactly as the critic outputs them --
# in ValueNorm-NORMALISED units -- with the denormalised eq values and returns. True puts
# them in return units with the "eq" normaliser; False reproduces the reference exactly.
#
VQ_DENORMALIZE = True

ACTOR_SPEC = dict(kind="ff", torso="harl", pre=[128, 128], post=[], activation="relu",
                  layer_norm=False, input_norm=True, shared=True, add_agent_id=False,
                  greedy=True)

_xavier = nn.initializers.xavier_uniform()
_gelu = partial(nn.gelu, approximate=False)  # torch nn.GELU()


def _dense(features, scale=1.0, use_bias=True):
    # T-Fixup: Xavier-uniform weights (gain 1), zero bias; selected weights rescaled
    init = _xavier if scale == 1.0 else (lambda k, s, d=jnp.float32: _xavier(k, s, d) * scale)
    return nn.Dense(features, use_bias=use_bias, kernel_init=init,
                    bias_init=nn.initializers.zeros)


def _ln():
    return nn.LayerNorm(epsilon=1e-5)


class _SelfAttention(nn.Module):
    n_embd: int
    n_head: int
    v_scale: float
    proj_scale: float

    @nn.compact
    def __call__(self, x):
        B, T, C = x.shape
        H = self.n_head
        q = _dense(C)(x).reshape(B, T, H, C // H).transpose(0, 2, 1, 3)
        k = _dense(C)(x).reshape(B, T, H, C // H).transpose(0, 2, 1, 3)
        v = _dense(C, self.v_scale)(x).reshape(B, T, H, C // H).transpose(0, 2, 1, 3)
        att = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(C // H))
        att = jax.nn.softmax(att, axis=-1)
        y = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        return _dense(C, self.proj_scale)(y), jax.lax.stop_gradient(att)


class _EncodeBlock(nn.Module):
    n_embd: int
    n_head: int
    n_layer: int

    @nn.compact
    def __call__(self, x):
        s = 0.67 * self.n_layer ** -0.25
        y, att = _SelfAttention(self.n_embd, self.n_head, s * 2 ** 0.5, s)(_ln()(x))
        x = x + y
        h = _ln()(x)
        h = _dense(self.n_embd, s)(h)
        h = _gelu(h)
        h = _dense(self.n_embd, s)(h)
        return x + h, att


class _Critic(nn.Module):
    """harl/models/base/transformer.py Encoder with n_decode_layer = 0."""

    n_agents: int
    action_dim: int

    @nn.compact
    def __call__(self, obs, action_onehot, pi):
        c = CFG
        B, T, _ = obs.shape
        x = _ln()(obs)                                          # feature_norm
        x = _ln()(_gelu(_dense(c["n_embd"])(x)))                # obs_encoder
        atts = []
        for _ in range(c["n_encode_layer"]):
            x, att = _EncodeBlock(c["n_embd"], c["n_head"], c["n_encode_layer"])(x)
            atts.append(att)
        s_rep = _ln()(x)                                        # ln1
        zs = _ln()(_gelu(_dense(c["zs_dim"])(s_rep.reshape(B, -1))))   # s_encoder
        v = _ln()(_gelu(_dense(c["n_embd"])(zs)))               # v_head
        v = _dense(1)(v)
        # attention rollout over layers, heads averaged (aggregation "mean", no residual)
        joint = jnp.stack([a.mean(axis=1) for a in atts], axis=1)        # (B, L, T, T)
        roll = [joint[:, 0]]
        for i in range(1, joint.shape[1]):
            roll.append(joint[:, i] @ roll[-1])
        ja = roll[-1]                                           # (B, T, T)
        sigma = min(c["att_sigma"] / T, 1.0)
        eye = jnp.eye(T)
        pi_r = jnp.broadcast_to(pi[:, None], (B, T, T, self.action_dim))
        a_r = jnp.broadcast_to(action_onehot[:, None], (B, T, T, self.action_dim))
        mixed = jnp.where(ja[..., None] >= sigma, pi_r, a_r)
        mixed = jnp.where(eye[None, :, :, None] >= sigma, pi_r, mixed)
        coma = jnp.where(eye[None, :, :, None] >= sigma, pi_r, a_r)
        # baseline weights (B, T, 3)
        self_w = jnp.diagonal(ja, axis1=-2, axis2=-1)[..., None]
        group = jnp.where(ja >= sigma, ja, jnp.zeros_like(ja))
        group = jnp.where(eye[None] >= sigma, ja, group)
        group_w = group.sum(-1, keepdims=True) - self_w
        joint_w = ja.sum(-1, keepdims=True)
        self_w = c["vq_bsln_coef"] * self_w
        group_w = c["vq_coma_bsln_coef"] * group_w
        joint_w = jnp.clip(joint_w - self_w - group_w, 0.0, 1.0)
        weights = jnp.concatenate([self_w, group_w, joint_w], axis=-1)
        # Q heads: sa_encoder(cat[zs, a]) -> q_head
        sa_enc = _dense(c["zs_dim"])
        q_head = _dense(1)
        q = q_head(sa_enc(jnp.concatenate([zs, action_onehot.reshape(B, -1)], -1)))
        eq = q_head(sa_enc(jnp.concatenate([zs, pi.reshape(B, -1)], -1)))
        zs_t = jnp.broadcast_to(zs[:, None], (B, T, zs.shape[-1]))
        vq = q_head(sa_enc(jnp.concatenate([zs_t, mixed.reshape(B, T, -1)], -1)))
        vq_coma = q_head(sa_enc(jnp.concatenate([zs_t, coma.reshape(B, T, -1)], -1)))
        return v, q, eq, vq, vq_coma, weights


class ValueNorm(NamedTuple):
    mean: Any
    mean_sq: Any
    debias: Any


def vn_init():
    return ValueNorm(jnp.zeros(1), jnp.zeros(1), jnp.zeros(()))


def vn_update(vn, x):
    beta = CFG["valuenorm_beta"]
    x = x.reshape(-1, 1)
    return ValueNorm(vn.mean * beta + x.mean(0) * (1 - beta),
                     vn.mean_sq * beta + (x ** 2).mean(0) * (1 - beta),
                     vn.debias * beta + (1 - beta))


def _vn_stats(vn):
    d = jnp.maximum(vn.debias, 1e-5)
    m, msq = vn.mean / d, vn.mean_sq / d
    return m, jnp.maximum(msq - m ** 2, 1e-2)


def vn_normalize(vn, x):
    m, v = _vn_stats(vn)
    return (x - m) / jnp.sqrt(v)


def vn_denormalize(vn, x):
    m, v = _vn_stats(vn)
    return x * jnp.sqrt(v) + m


def huber(e, d):
    a = (jnp.abs(e) <= d).astype(e.dtype)
    return a * e ** 2 / 2 + (1 - a) * d * (jnp.abs(e) - d / 2)


def gae_returns(pred, last, vn, reward, mask_next, bad_next):
    """on_policy_critic_buffer_ep_full.compute_returns, use_proper_time_limits + GAE + ValueNorm.
    pred (T, B) normalised predictions, last (B,) normalised value after the rollout;
    mask_next / bad_next (T, B): masks[step+1] / bad_masks[step+1]."""
    c = CFG
    pred_next = jnp.concatenate([pred[1:], last[None]], axis=0)

    def step(gae, x):
        delta = (x.reward + c["gamma"] * vn_denormalize(vn, x.pred_next) * x.mask_next
                 - vn_denormalize(vn, x.pred))
        gae = delta + c["gamma"] * c["gae_lambda"] * x.mask_next * gae
        gae = x.bad_next * gae
        return gae, gae + vn_denormalize(vn, x.pred)

    _, ret = jax.lax.scan(step, jnp.zeros_like(last),
                          _GAEIn(reward, mask_next, bad_next, pred, pred_next), reverse=True)
    return ret


def value_loss(pred, old, norm_ret):
    """VCritic.cal_value_loss (clipped, Huber) on already-normalised returns."""
    c = CFG
    clipped = old + jnp.clip(pred - old, -c["clip_param"], c["clip_param"])
    lc = huber(norm_ret - clipped, c["huber_delta"])
    lo = huber(norm_ret - pred, c["huber_delta"])
    return jnp.maximum(lo, lc).mean()


class TrainState(NamedTuple):
    actor_params: Any
    critic_params: Any
    actor_opt: Any
    critic_opt: Any
    vnorm: Any          # dict v/q/eq -> ValueNorm
    iteration: Any


class _GAEIn(NamedTuple):
    reward: Any
    mask_next: Any
    bad_next: Any
    pred: Any
    pred_next: Any


class Algorithm:
    ADD_AGENT_ID = False

    def __init__(self, info):
        self.info = info
        self.n_agents = info.num_agents
        self.action_dim = info.action_dim
        self.num_envs = info.num_envs
        self.num_iterations = info.num_updates
        self.actor = DeployedActor(ACTOR_SPEC, info.action_dim, info.num_agents)
        self.critic = _Critic(info.num_agents, info.action_dim)
        c = CFG
        self.actor_optim = optax.chain(optax.clip_by_global_norm(c["max_grad_norm"]),
                                       optax.adam(c["lr"], eps=c["opti_eps"]))

        def decay_mask(p):
            return tree.map(lambda x: x.ndim >= 2, p)

        self.critic_optim = optax.chain(
            optax.clip_by_global_norm(c["max_grad_norm"]),
            optax.inject_hyperparams(optax.adamw)(learning_rate=c["critic_lr"], b1=c["betas"][0],
                                                  b2=c["betas"][1], eps=1e-8,
                                                  weight_decay=c["wght_decay"], mask=decay_mask))

    # ------------------------------------------------------------------------------
    def _critic_lr(self, iteration):
        """harl update_cosine_schedule(episode, episodes, warmup, lr, 0.1 lr), it = episode+1."""
        c = CFG
        lr, min_lr, warm, total = c["critic_lr"], 0.1 * c["critic_lr"], c["warmup_epochs"], self.num_iterations
        it = iteration + 1.0
        ratio = jnp.clip((it - warm) / (total - warm), 0.0, 1.0)
        cos = min_lr + 0.5 * (1.0 + jnp.cos(jnp.pi * ratio)) * (lr - min_lr)
        return jnp.where(it < warm, lr * it / warm, jnp.where(it > total, min_lr, cos))

    def _onehot(self, a):
        return jax.nn.one_hot(a, self.action_dim)

    def init(self, key):
        ka, kc = jax.random.split(key)
        ex = self.info.observation_example
        actor_params = self.actor.init(ka, ex.agents_view, ex.action_mask)
        obs = jnp.zeros((1, *ex.agents_view.shape), jnp.float32)
        a = jnp.zeros((1, self.n_agents, self.action_dim))
        critic_params = self.critic.init(kc, obs, a, a)
        vnorm = {k: vn_init() for k in ("v", "q", "eq")}
        ts = TrainState(actor_params, critic_params, self.actor_optim.init(actor_params),
                        self.critic_optim.init(critic_params), vnorm, jnp.zeros((), jnp.int32))
        return ts, jnp.zeros((self.num_envs, self.n_agents, 1), jnp.float32)

    def act(self, ts, carry, observation, prev_done, key):
        pi = self.actor.apply(ts.actor_params, observation)
        action = pi.sample(seed=key)
        log_prob = pi.log_prob(action)
        probs = jax.nn.softmax(pi.distribution.logits, axis=-1)
        v, q, eq, vq, vq_coma, w = self.critic.apply(
            ts.critic_params, observation.agents_view, self._onehot(action), probs)
        extras = dict(log_prob=log_prob, probs=probs, v=v[:, 0], q=q[:, 0], eq=eq[:, 0],
                      vq=vq[..., 0], vq_coma=vq_coma[..., 0], w=w)
        return action, carry, extras

    def export_actor(self, ts):
        return dict(ACTOR_SPEC), ts.actor_params

    # ------------------------------------------------------------------------------
    def update(self, ts, traj, last_obs, last_done, last_carry, key):
        c = CFG
        ex = traj.extras
        # next value: the critic at the last observation with the LAST stored actions/probs
        nv, nq, neq, _, _, _ = self.critic.apply(
            ts.critic_params, last_obs.agents_view, self._onehot(traj.action[-1]), ex["probs"][-1])
        reward = traj.reward[..., 0]                                     # (T, B)
        done_env = traj.next_done[..., 0]
        mask_next = 1.0 - done_env.astype(jnp.float32)
        trunc = done_env & (traj.next_discount.max(axis=-1) > 0)
        bad_next = 1.0 - trunc.astype(jnp.float32)

        vn = ts.vnorm
        ret_v = gae_returns(ex["v"], nv[:, 0], vn["v"], reward, mask_next, bad_next)
        ret_q = gae_returns(ex["q"], nq[:, 0], vn["q"], reward, mask_next, bad_next)
        ret_eq = gae_returns(ex["eq"], neq[:, 0], vn["eq"], reward, mask_next, bad_next)

        # multi-level baselines and advantages (on_policy_ta_runner.train)
        eq_den = vn_denormalize(vn["eq"], ex["eq"])[..., None]           # (T, B, 1)
        w = ex["w"]                                                      # (T, B, A, 3)
        vq, vq_coma = ex["vq"], ex["vq_coma"]
        if VQ_DENORMALIZE:
            vq, vq_coma = vn_denormalize(vn["eq"], vq), vn_denormalize(vn["eq"], vq_coma)
        baselines = w[..., 0] * vq_coma + w[..., 1] * vq + w[..., 2] * eq_den
        adv = ret_eq[..., None] - baselines                              # (T, B, A)
        # normalised over the WHOLE batch (all learner copies), np.nanmean / np.nanstd
        m = jax.lax.pmean(jax.lax.pmean(adv.mean(), "batch"), "device")
        sd = jnp.sqrt(jax.lax.pmean(jax.lax.pmean(((adv - m) ** 2).mean(), "batch"), "device"))
        adv = (adv - m) / (sd + 1e-5)

        # ---- actors: ppo_epoch x 1 minibatch over every (step, env, agent) ------------
        def actor_loss(p, bt):
            obs, action, old_lp, a = bt
            pi = self.actor.apply(p, obs)
            lp = pi.log_prob(action)
            ratio = jnp.exp(lp - old_lp)
            s1 = ratio * a
            s2 = jnp.clip(ratio, 1.0 - c["clip_param"], 1.0 + c["clip_param"]) * a
            pl = -jnp.minimum(s1, s2).mean()
            ent = pi.entropy().mean()
            return pl - ent * c["entropy_coef"], (pl, ent)

        abt = (traj.obs, traj.action, ex["log_prob"], adv)

        def actor_epoch(carry, _):
            p, opt = carry
            (_, (pl, ent)), g = jax.value_and_grad(actor_loss, has_aux=True)(p, abt)
            g, pl, ent = jax.lax.pmean((g, pl, ent), "batch")
            g, pl, ent = jax.lax.pmean((g, pl, ent), "device")
            upd, opt = self.actor_optim.update(g, opt, p)
            return (optax.apply_updates(p, upd), opt), (pl, ent)

        (actor_params, actor_opt), (pl, ent) = jax.lax.scan(
            actor_epoch, (ts.actor_params, ts.actor_opt), None, c["ppo_epoch"])

        # ---- critic: critic_epoch x 1 minibatch, each loss updates its ValueNorm first ----
        flat = lambda x: x.reshape(-1, *x.shape[2:])
        cbt = dict(obs=flat(traj.obs.agents_view), a=flat(self._onehot(traj.action)),
                   pi=flat(ex["probs"]), v_old=flat(ex["v"]), q_old=flat(ex["q"]),
                   eq_old=flat(ex["eq"]), ret_v=flat(ret_v), ret_q=flat(ret_q), ret_eq=flat(ret_eq))

        def critic_loss(p, vns):
            v, q, eq, _, _, _ = self.critic.apply(p, cbt["obs"], cbt["a"], cbt["pi"])
            lv = value_loss(v[:, 0], cbt["v_old"], vn_normalize(vns["v"], cbt["ret_v"]))
            lq = value_loss(q[:, 0], cbt["q_old"], vn_normalize(vns["q"], cbt["ret_q"]))
            le = value_loss(eq[:, 0], cbt["eq_old"], vn_normalize(vns["eq"], cbt["ret_eq"]))
            total = (lv * c["value_loss_coef"] + lq * c["q_value_loss_coef"]
                     + le * c["eq_value_loss_coef"])
            return total, (lv, lq, le)

        lr = self._critic_lr(ts.iteration.astype(jnp.float32))
        critic_opt = ts.critic_opt
        critic_opt = (critic_opt[0], critic_opt[1]._replace(
            hyperparams={**critic_opt[1].hyperparams, "learning_rate": lr}))

        def critic_epoch(carry, _):
            p, opt, vns = carry
            # cal_value_loss updates each normaliser with the return batch before using it
            all_rets = {"v": cbt["ret_v"], "q": cbt["ret_q"], "eq": cbt["ret_eq"]}
            all_rets = jax.lax.all_gather(all_rets, "batch", axis=0, tiled=True)
            vns = {k: vn_update(vns[k], all_rets[k]) for k in vns}
            (_, (lv, lq, le)), g = jax.value_and_grad(critic_loss, has_aux=True)(p, vns)
            g, lv, lq, le = jax.lax.pmean((g, lv, lq, le), "batch")
            g, lv, lq, le = jax.lax.pmean((g, lv, lq, le), "device")
            upd, opt = self.critic_optim.update(g, opt, p)
            return (optax.apply_updates(p, upd), opt, vns), (lv, lq, le)

        (critic_params, critic_opt, vnorm), (lv, lq, le) = jax.lax.scan(
            critic_epoch, (ts.critic_params, critic_opt, ts.vnorm), None, c["critic_epoch"])

        new_ts = TrainState(actor_params, critic_params, actor_opt, critic_opt, vnorm,
                            ts.iteration + 1)
        info = {"actor_loss": pl, "entropy": ent, "value_loss": lv, "q_value_loss": lq,
                "eq_value_loss": le}
        return new_ts, info
