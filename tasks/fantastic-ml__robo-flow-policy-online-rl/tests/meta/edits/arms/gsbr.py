"""GSBR -- Geometric Support Behavior Regularization (Xu, Berg, Ke, Levine, "GSBR: Geometric Support
Behavior Regularization for Online RL", arXiv 2611.05295), ported from the authors' code
charlesxu0124/gsbr@98eac5d734cb22ee67cecf98fd603dac89c70431 (JAX -> JAX).

Source code ported:
  state/agents/gsbr.py           GSBRAgent._reference_bc_loss (the regulariser below), reference_count 8,
                                 reference_passthrough.
  state/agents/behavior_regularized.py
                                 BehaviorRegularizedAgent: _sample_base_actions_n, _compute_next_actions,
                                 critic_loss (pessimistic ensemble target mean - rho * std, TD clip),
                                 actor_loss (-mean_k Q_k + alpha * l_GSBR, whole-reference-input dropout),
                                 update (critic and actor from the same parameters, Polyak target),
                                 sample_actions (references from the base policy, no dropout), create.
  state/agents/sac.py            _normalize_batch / _discount (chunk discount gamma ** H), target_update.
  state/utils/networks.py        MLP, Actor (tanh-squashed Gaussian, state-dependent std, log-std clip
                                 [-5, 2]), Value (10-member ensemble), default_init.
  state/utils/datasets.py        Dataset.sample_sequence (H-step windows whose first H - 1 steps hold no
                                 episode end; discounted chunk reward, min mask, bootstrap from the last
                                 next observation).
  state/main.py, state/utils/training_data.py
                                 online loop: prefill with base-policy episodes, one actor query per action
                                 chunk, the chunk executed open-loop, `utd` gradient updates per env step.
  state/configs/{square-mh,tool_hang-ph,transport-mh}-low_dim/gsbr.json
                                 the authors' per-task configurations (CONFIGS below, unchanged).

Method. A frozen base policy pi_b is accessed only through samples. For each state the actor
pi_theta(. | s, B) sees N = 8 reference action chunks B = {b_i} ~ pi_b(. | s) (the whole reference input
zeroed with probability 0.5 in the actor update). The actor minimises
    -mean_k Q_k(s, a) + alpha * [ min_i d(a, b_i) - r_B ]_+ ^2,   a ~ pi_theta(. | s, B),
with d the RMS distance over the chunk and r_B the q-quantile of the references' nearest-neighbour
distances: actions inside the union of balls of radius r_B around the references cost nothing, actions
outside pay the squared distance to it. The critic is a 10-member ensemble regressed on
clip(R + gamma^H * mask * (mean - rho * std)(Q'(s', a')), 0, 1) with a' ~ pi_theta(. | s', B'),
B' ~ pi_b(. | s'), and a Polyak target (tau 0.005). Adam (lr 3e-4) for actor and critic, batch 256,
2 updates per env step, no entropy term (the actor loss of the source has none).

Hyper-parameters (CONFIGS): the authors' gsbr.json per task -- alpha (bc_loss_weight) and q
(tube_quantile) are listed per setting in CONFIGS below; discount 0.998;
critic_target_rho 0.5; TD clip [0, 1]; 10 critics and a 4 x 512 actor, both with LayerNorm; reference
dropout 0.5; 50 prefill episodes; UTD 2; buffer 5M (capped at the budget).

Deviations (harness- or setting-driven; nothing else is changed):
  * No demonstrations. The source samples every minibatch half from the offline demonstration set and
    half from online replay (RLPD-style balanced sampling); this task has no dataset, so every minibatch
    comes from online replay (as in the authors' LIBERO configuration, which trains on online data only).
  * The base policy is the task's shared pretrained flow (the source trains its own 16-step flow on the
    demonstrations). References are drawn with the flow's own K = 10 Euler steps, without intermediate
    clipping and with the final action clipped to the bounds (the source's sampler form).
  * Chunk length H is the setting's (4 / 8 / 8; the source uses 5): the references, the actor's output and
    the deployed chunk must all be the shared flow's chunk.
  * Reward: the source's Robomimic reward is the binary success signal with termination on success; the
    learner here uses r = 1 on the success step and 0 otherwise (the env's success flag), which is the same
    signal. Episode ends, horizons and the time-limit bootstrap (mask = 1 - terminated) are unchanged.
  * Deployment: the evaluator draws one sample per chunk, so the actor is deployed with its reference input
    set to zero (the paper's deployment option, Appendix A.3, "run the actor with reference actions set to
    zero"; the actor is trained for it by the 50 % whole-reference dropout) and at its mode tanh(mean).
    In the menu this is a residual head of bound 1 on a zero-velocity flow started from x0 = 0
    (x0_scale 0): a = clip(0 + tanh(MLP([obs, 0]))). The head's layout puts a LayerNorm after every hidden
    layer, so the actor is trained with LayerNorm on its 4th hidden layer as well (the source's MLP omits
    it there). Rollouts during training use the reference-conditioned actor, as in the source.
  * Updates: the `utd` updates of the env steps of one action chunk run as one block after the chunk
    (the source interleaves them with the chunk's env steps; the actor is queried once per chunk in both).
  * The prefill episodes and every training step are charged to the setting's env-step budget.
"""
import time
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import unfreeze

_ROBO = dict(lr=3e-4, discount=0.998, batch_size=256, critic_ensemble_size=10, critic_target_rho=0.5,
             critic_target_min=0.0, critic_target_max=1.0, soft_target_update_rate=0.005,
             actor_hidden_dims=(512, 512, 512, 512), value_hidden_dims=(512, 512, 512, 512),
             actor_fc_scale=1.0, policy_temperature=1.0, base_action_dropout=0.5, reference_count=8,
             utd=2, prefill_episodes=50, buffer_size=5_000_000, n_envs=1)
CONFIGS = {    # charlesxu0124/gsbr state/configs/<task>/gsbr.json
    "square": dict(_ROBO, bc_loss_weight=3.0, tube_quantile=0.9),      # square-mh-low_dim
    "tool_hang": dict(_ROBO, bc_loss_weight=1.0, tube_quantile=0.5),   # tool_hang-ph-low_dim
    "transport": dict(_ROBO, bc_loss_weight=3.0, tube_quantile=0.1),   # transport-mh-low_dim
    "hopper": dict(_ROBO, bc_loss_weight=3.0, tube_quantile=0.9),      # hopper-medium-v2
    "walker2d": dict(_ROBO, bc_loss_weight=3.0, tube_quantile=0.9),    # walker2d-medium-v2
}
CLIP_INTERMEDIATE = False        # the source's flow sampler: Euler, final clip only
DEPLOY_EVERY = 25_000            # env steps between deployments
TIME_MARGIN_S = 900.0            # stop the online loop this long before the wall-clock cap
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


# ----------------------------------------------------------------------------- networks (gsbr state/utils/networks.py)
def default_init(scale=1.0):
    return nn.initializers.variance_scaling(scale, "fan_avg", "uniform")


class _HeadLayoutMLP(nn.Module):
    """Dense -> LayerNorm -> gelu per hidden layer (the menu head's actor_net layout)."""
    hidden: tuple

    @nn.compact
    def __call__(self, x):
        for size in self.hidden:
            x = nn.Dense(size, kernel_init=default_init())(x)
            x = nn.LayerNorm()(x)
            x = nn.gelu(x)
        return x


class Actor(nn.Module):
    """Tanh-squashed Gaussian chunk actor on [obs, flattened references] (networks.Actor)."""
    hidden: tuple
    action_dim: int
    fc_scale: float = 1.0

    @nn.compact
    def __call__(self, obs, refs_flat):
        h = _HeadLayoutMLP(self.hidden, name="actor_net")(jnp.concatenate([obs, refs_flat], axis=-1))
        mean = nn.Dense(self.action_dim, kernel_init=default_init(self.fc_scale), name="mean_net")(h)
        log_std = nn.Dense(self.action_dim, kernel_init=default_init(self.fc_scale), name="log_std_net")(h)
        return mean, jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)


class MLP(nn.Module):
    """networks.MLP: Dense, then LayerNorm and gelu on every layer but the last."""
    hidden_dims: tuple
    layer_norm: bool = True

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=default_init())(x)
            if i + 1 < len(self.hidden_dims):
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
                x = nn.gelu(x)
        return x


class Value(nn.Module):
    hidden_dims: tuple
    num_ensembles: int = 10

    @nn.compact
    def __call__(self, obs, actions):
        ens = nn.vmap(MLP, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=None,
                      out_axes=0, axis_size=self.num_ensembles)
        x = jnp.concatenate([obs, actions], axis=-1)
        return ens((*self.hidden_dims, 1), True)(x)[..., 0]


# ----------------------------------------------------------------------------- replay (gsbr Dataset.sample_sequence)
class SeqReplay:
    """Per-env ring buffers of single-step transitions. ``sample`` draws H-step windows whose first H - 1
    steps hold no episode end (the source's rejection rule), with the discounted chunk reward, the
    window's min mask and the last step's next observation."""

    def __init__(self, n_envs, cap, obs_dim, act_dim, seed):
        self.n, self.cap = n_envs, cap
        self.o = np.zeros((n_envs, cap, obs_dim), np.float32)
        self.no = np.zeros((n_envs, cap, obs_dim), np.float32)
        self.a = np.zeros((n_envs, cap, act_dim), np.float32)
        self.r = np.zeros((n_envs, cap), np.float32)
        self.m = np.zeros((n_envs, cap), np.float32)      # masks = 1 - terminated
        self.d = np.zeros((n_envs, cap), np.float32)      # terminals = terminated or truncated
        self.ptr = np.zeros(n_envs, np.int64)
        self.size = np.zeros(n_envs, np.int64)
        self.rng = np.random.default_rng(seed)

    def add(self, idx, o, a, r, term, done, no):
        p = self.ptr[idx]
        self.o[idx, p], self.a[idx, p], self.r[idx, p] = o, a, r
        self.m[idx, p], self.d[idx, p], self.no[idx, p] = 1.0 - term, done, no
        self.ptr[idx] = (p + 1) % self.cap
        self.size[idx] = np.minimum(self.size[idx] + 1, self.cap)

    def _candidates(self, n_try, H):
        n_valid = np.maximum(self.size - H + 1, 0)
        e = self.rng.choice(self.n, size=n_try, p=n_valid / n_valid.sum())
        off = np.minimum((self.rng.random(n_try) * n_valid[e]).astype(np.int64), n_valid[e] - 1)
        base = np.where(self.size[e] < self.cap, 0, self.ptr[e])
        return e, (base + off) % self.cap

    def sample(self, B, H, discount):
        es, ts, got = [], [], 0
        while got < B:
            e, t = self._candidates(2 * (B - got) + 32, H)
            if H > 1:
                inner = (t[:, None] + np.arange(H - 1)[None]) % self.cap
                ok = (self.d[e[:, None], inner] == 0).all(axis=1)
                e, t = e[ok], t[ok]
            es.append(e)
            ts.append(t)
            got += len(e)
        e, t = np.concatenate(es)[:B], np.concatenate(ts)[:B]
        idx = (t[:, None] + np.arange(H)[None]) % self.cap
        ee = e[:, None]
        r, m = self.r[ee, idx], self.m[ee, idx]
        return dict(obs=self.o[e, t], actions=self.a[ee, idx].reshape(B, -1),
                    rewards=(r * discount ** np.arange(H)[None]).sum(1).astype(np.float32),
                    masks=m.min(1), next_obs=self.no[e, idx[:, -1]])

    def sample_block(self, U, B, H, discount):
        b = self.sample(U * B, H, discount)
        return {k: jnp.asarray(v.reshape((U, B) + v.shape[1:])) for k, v in b.items()}


def collect_chunk(env, obs, chunk, buf, stats):
    """Execute one action chunk open-loop in every env (an env whose episode ends idles until the chunk
    ends; its next chunk starts from the reset state). Reward stored = the success indicator."""
    n, H, _ = chunk.shape
    done = np.zeros(n, bool)
    steps, remaining = 0, None
    for h in range(H):
        act = ~done
        obs2, r, te, tr, info = env.step(np.where(done[:, None], 0.0, chunk[:, h]), active=act)
        idx = np.nonzero(act)[0]
        nxt = np.where(info["done"][:, None], info["final_obs"], obs2)
        succ = info["success"].astype(np.float32)
        buf.add(idx, obs[idx], chunk[idx, h], succ[idx], te[idx].astype(np.float32),
                info["done"][idx].astype(np.float32), nxt[idx])
        stats["ret"][idx] += r[idx]
        fin = idx[info["done"][idx]]
        stats["episodes"] += len(fin)
        stats["successes"] += int(info["success"][fin].sum())
        stats["returns"].extend(stats["ret"][fin].tolist())
        stats["ret"][fin] = 0.0
        steps += len(idx)
        done |= info["done"]
        remaining = info["remaining"]
        obs = obs2
        if done.all():
            break
    return obs, steps, remaining


# ----------------------------------------------------------------------------- GSBR
def gsbr_penalty(actions, refs, q):
    """GSBRAgent._reference_bc_loss: actions (B, D), refs (N, B, D) -> (loss, radius, active fraction)."""
    N = refs.shape[0]
    pairwise = jnp.square(refs[:, None] - refs[None, :]).mean(axis=-1)                 # (N, N, B)
    diag = jnp.eye(N, dtype=bool)[..., None]
    neighbor = jnp.where(diag, jnp.inf, pairwise).min(axis=1)                          # (N, B)
    radius = jnp.quantile(jnp.sqrt(neighbor + 1e-08), q, axis=0)                       # (B,)
    cand = jnp.square(actions[None] - refs).mean(axis=-1)                              # (N, B)
    nearest = jnp.take_along_axis(cand, cand.argmin(axis=0, keepdims=True), axis=0)[0]
    dist = jnp.sqrt(nearest + 1e-08)
    loss = jnp.square(jnp.maximum(dist - radius, 0.0)).mean()
    return loss, radius.mean(), (dist > radius).mean()


def actor_to_head(ap, obs_dim, D, hidden):
    """The actor at its mode with zero references as a menu residual head of bound 1 on a zero flow
    started from x0 = 0: a = clip(0 + tanh(mean_net(actor_net([obs, 0])))). The head's input is
    [obs, a_flow] with a_flow = 0, so the first layer keeps the actor's observation rows and zeros
    elsewhere; the reference rows multiply zeros and are dropped."""
    net = dict(ap["actor_net"])
    d0 = dict(net["Dense_0"])
    d0["kernel"] = jnp.concatenate([d0["kernel"][:obs_dim], jnp.zeros((D, d0["kernel"].shape[1]))], 0)
    net["Dense_0"] = d0
    return dict(hidden=list(hidden), act="gelu", layer_norm=True, bound=1.0,
                params={"actor_net": net, "mean_net": ap["mean_net"]})


def run(api):
    s = api.spec
    cfg = CONFIGS[api.setting_name]
    H, A, K, D, obs_dim = s["chunk"], s["act_dim"], s["K"], api.D, s["obs_dim"]
    N, B, n = cfg["reference_count"], cfg["batch_size"], cfg["n_envs"]
    gamma = cfg["discount"]
    gH = gamma ** H
    tau = cfg["soft_target_update_rate"]
    rng = jax.random.PRNGKey(api.seed)

    actor = Actor(tuple(cfg["actor_hidden_dims"]), D, cfg["actor_fc_scale"])
    critic = Value(tuple(cfg["value_hidden_dims"]), cfg["critic_ensemble_size"])
    rng, ka, kc = jax.random.split(rng, 3)
    o1, a1 = jnp.zeros((1, obs_dim)), jnp.zeros((1, D))
    actor_p = unfreeze(actor.init(ka, o1, jnp.zeros((1, N * D)))["params"])
    critic_p = unfreeze(critic.init(kc, o1, a1)["params"])
    target_p = critic_p
    tx_a, tx_c = optax.adam(cfg["lr"]), optax.adam(cfg["lr"])
    opt_a, opt_c = tx_a.init(actor_p), tx_c.init(critic_p)
    base = api.base_flow()

    def base_refs(obs, key):
        """N reference chunks per state from the frozen base flow: (N, B, D)."""
        keys = jax.random.split(key, N)
        return jax.vmap(lambda k: api.sample(base, obs, k, K=K, clip_intermediate=CLIP_INTERMEDIATE))(keys)

    def flat(refs):
        return jnp.transpose(refs, (1, 0, 2)).reshape(refs.shape[1], -1)              # (B, N * D)

    def actor_sample(ap, obs, refs_flat, key, temperature):
        mean, log_std = actor.apply({"params": ap}, obs, refs_flat)
        u = mean + jnp.exp(log_std) * temperature * jax.random.normal(key, mean.shape)
        return jnp.tanh(u), log_std

    def critic_loss(cp, ap, tp, b, key):
        k1, k2 = jax.random.split(key)
        nrefs = base_refs(b["next_obs"], k1)
        na, _ = actor_sample(ap, b["next_obs"], flat(nrefs), k2, cfg["policy_temperature"])
        nqs = critic.apply({"params": tp}, b["next_obs"], na)
        nq = nqs.mean(0) - cfg["critic_target_rho"] * nqs.std(0)
        target = jnp.clip(b["rewards"] + gH * b["masks"] * nq, cfg["critic_target_min"], cfg["critic_target_max"])
        target = jax.lax.stop_gradient(target)
        qs = critic.apply({"params": cp}, b["obs"], b["actions"])
        loss = jnp.mean(jnp.square(qs - target[None]))
        return loss, (qs.mean(), target.mean())

    def actor_loss(ap, cp, b, key):
        k1, k2, k3 = jax.random.split(key, 3)
        refs = base_refs(b["obs"], k1)
        keep = jax.random.bernoulli(k3, 1.0 - cfg["base_action_dropout"], (b["obs"].shape[0], 1))
        a, log_std = actor_sample(ap, b["obs"], flat(refs) * keep.astype(refs.dtype), k2,
                                  cfg["policy_temperature"])
        q = critic.apply({"params": cp}, b["obs"], a).mean(0)
        pen, radius, active = gsbr_penalty(a, refs, cfg["tube_quantile"])
        loss = -q.mean() + cfg["bc_loss_weight"] * pen
        return loss, (q.mean(), pen, radius, active, jnp.exp(log_std).mean())

    def one_update(carry, b):
        ap, cp, tp, oa, oc, key = carry
        key, kc_, ka_ = jax.random.split(key, 3)
        gc, (qm, tm) = jax.grad(critic_loss, has_aux=True)(cp, ap, tp, b, kc_)
        ga, (aq, pen, rad, act, std) = jax.grad(actor_loss, has_aux=True)(ap, cp, b, ka_)
        uc, oc = tx_c.update(gc, oc, cp)
        ua, oa = tx_a.update(ga, oa, ap)
        cp = optax.apply_updates(cp, uc)
        ap = optax.apply_updates(ap, ua)
        tp = jax.tree_util.tree_map(lambda p_, t_: p_ * tau + t_ * (1 - tau), cp, tp)
        return (ap, cp, tp, oa, oc, key), jnp.stack([qm, tm, aq, pen, rad, act, std])

    @jax.jit
    def train_block(ap, cp, tp, oa, oc, key, blk):
        (ap, cp, tp, oa, oc, key), info = jax.lax.scan(one_update, (ap, cp, tp, oa, oc, key), blk)
        return ap, cp, tp, oa, oc, key, info.mean(0)

    @jax.jit
    def act_base(obs, key):                    # sample_base_actions_only (prefill)
        return api.sample(base, obs, key, K=K, clip_intermediate=CLIP_INTERMEDIATE)

    @jax.jit
    def act_train(ap, obs, key):               # sample_actions(temperature=1): references, no dropout
        k1, k2 = jax.random.split(key)
        a, _ = actor_sample(ap, obs, flat(base_refs(obs, k1)), k2, 1.0)
        return a

    zero_flow = jax.tree_util.tree_map(jnp.zeros_like, base)

    def deploy_actor(ap):
        api.deploy(zero_flow, K=1, x0_scale=0.0, clip_intermediate=False,
                   residual_head=actor_to_head(ap, obs_dim, D, cfg["actor_hidden_dims"]))

    env = api.make_vec_env(n)
    obs = env.reset()
    cap = max(min(cfg["buffer_size"], api.budget) // n, H + 1)
    buf = SeqReplay(n, cap, obs_dim, A, api.seed)
    stats = {"ret": np.zeros(n), "episodes": 0, "successes": 0, "returns": []}
    api.deploy(base, clip_intermediate=CLIP_INTERMEDIATE)       # until the first actor deployment
    used, remaining = 0, api.remaining
    # 1) prefill: base-policy episodes (prefill_replay_buffer)
    while stats["episodes"] < cfg["prefill_episodes"] and remaining >= n * H:
        rng, k = jax.random.split(rng)
        chunk = np.asarray(act_base(jnp.asarray(obs), k)).reshape(n, H, A)
        obs, st, remaining = collect_chunk(env, obs, chunk, buf, stats)
        used += st
    print(f"[gsbr] prefill {used} steps, episodes {stats['episodes']} successes {stats['successes']}", flush=True)
    # 2) online RL (online_start_training = 0)
    last_dep, debt, it, t0 = used, 0, 0, time.time()
    info = jnp.zeros(7)
    stats.update(episodes=0, successes=0, returns=[])
    U0 = n * H * cfg["utd"]
    while remaining >= n * H and api.time_left() > TIME_MARGIN_S:
        rng, k = jax.random.split(rng)
        chunk = np.asarray(act_train(actor_p, jnp.asarray(obs), k)).reshape(n, H, A)
        obs, st, remaining = collect_chunk(env, obs, chunk, buf, stats)
        used += st
        debt += st * cfg["utd"]
        while debt >= U0:
            blk = buf.sample_block(U0, B, H, gamma)
            actor_p, critic_p, target_p, opt_a, opt_c, rng, info = train_block(
                actor_p, critic_p, target_p, opt_a, opt_c, rng, blk)
            debt -= U0
        if used - last_dep >= DEPLOY_EVERY:
            deploy_actor(actor_p)
            last_dep = used
        it += 1
        if it % 500 == 0:
            rets = stats["returns"][-50:]
            sr = stats["successes"] / max(stats["episodes"], 1)
            print(f"[gsbr] used {used} eps {stats['episodes']} succ_rate {sr:.3f} "
                  f"ret {np.mean(rets) if rets else float('nan'):.1f} q {info[0]:.3f} target {info[1]:.3f} "
                  f"actor_q {info[2]:.3f} pen {info[3]:.4f} radius {info[4]:.3f} active {info[5]:.2f} "
                  f"std {info[6]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    deploy_actor(actor_p)
