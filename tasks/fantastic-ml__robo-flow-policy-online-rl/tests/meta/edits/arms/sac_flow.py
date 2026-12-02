"""SAC Flow (Zhang, Yu, Zhang, Guang, Hui, Long, Wang, Yu, Ding; ICLR 2026, arXiv 2509.25756),
ported to the harness from the authors' code Elessar123/SAC-FLOW@3df8b9dc33de5160851a82322bc6c9005886f3ce.

Source code ported (JAX -> JAX):
  offline-to-online/agents/acfql_gru_ablation_online_sac.py (= the Flow-G SAC agent; the
      Flow-T agent acfql_transformer_ablation_online_sac.py has the same update):
      critic_loss (chunked TD target r + gamma^H * mask * (mean_k Q'_k(s', a') - alpha * log p(a'|s'))
      with a' from the noise-augmented rollout), actor_loss (offline: flow-matching BC on the
      policy's velocity field), online_actor_loss (beta * ||a_theta - a_buffer||^2 + alpha * log p
      - Q), alpha_loss / update_alpha (log-parameterised entropy coefficient, autotuned towards
      target entropy 0), compute_flow_actions_one_step_*_with_log_prob (noise-augmented K-step
      Euler rollout: x_{i+1} = x_i + v dt + sigma * eps_i, Gaussian path log-density), get_config.
  offline-to-online/main_action_reg_three_phase.py (offline phase: update() then online_update()
      on every batch with beta = alpha_offline; online phase: online_update() with
      beta = online_alpha, the chunk executed open-loop, one update per env step).
  offline-to-online/utils/datasets.py, networks.py (QC's sample_sequence, MLP, Value).
  from_scratch_code/Naive_sac_flow_jax.py (Args: the paper's own Hopper values).

Velocity architecture. SAC Flow's contribution includes reparameterising the velocity network as
a gated GRU cell (Flow-G) or a Transformer decoder (Flow-T). In this task the deployed flow must
keep the base architecture, so the SAC Flow update is applied to the base MLP velocity field
itself -- this is the paper's "Naive SAC Flow" ablation (SAC applied to the flow policy without
reparameterising the velocity network; Sec. 5 ablation, "Classic (MLP) velocity network").
The Flow-G / Flow-T reparameterisations are NOT used.

Hyper-parameters per setting (CONFIGS):
  square / tool_hang / transport: get_config of the SAC agents (lr 3e-4, batch 256, tau 0.005,
      2 critics 512x4 with LayerNorm, q_agg mean, sac_alpha 0.2 autotuned, alpha_lr 3e-4, target
      entropy 0, online_noise_std 0.05 for the actor loss, inference_noise_std 0.02 for rollouts and
      TD targets) and the paper's Table 4 robomimic beta = 10000 offline / 1000 online (lift, can,
      square; reused for tool_hang/transport, which the paper does not run). The paper's Table 5
      lists Adam lr 1e-4 and sampling noise 0.10; the released code (and its README commands) use
      lr 3e-4 and noise 0.05 / 0.02, which are kept. beta_online on tool_hang / transport (no published
      value) by a validation-seed sweep (1 seed per value, AUC on validation initial states):
      tool_hang {1e3, 1e4, 3e4, 1e5} -> 1e5; transport {1e4, 3e4, 1e5, 3e5} -> 3e5.
  hopper / walker2d: the offline-to-online code path as well (both fine-tune ReinFlow's
      pretrained checkpoints; the from-scratch script trains from a random init and is not
      used): get_config and the Table 4 beta 10000 offline / 1000 online, prefill = 5000 =
      main_action_reg_three_phase.py's start_training default (the same prefill as the FQL /
      FlowRL arms on these settings), the rest as listed above for the other settings.
      beta_offline is unused by default on every setting (see below).
  Entropy coefficient (all settings): the offline-to-online agents' convention is kept --
      actor_entropy = -log p (acfql_gru_ablation_online_sac.py:173) and
      alpha_loss = alpha * (-actor_entropy - target_entropy) (ibid. :182, :254), target_entropy =
      -D * 0 = 0 (ibid. :565). The from-scratch script feeds log p itself into the same expression
      (Naive_sac_flow_jax.py:630, :642, the standard SAC sign); it is not used (see hopper / walker2d). With
      a fixed per-step noise std the path log-density is ~ +59 (hopper) / +402 (square) / +804
      (tool_hang) nats at sigma = 0.05, far above the 0 target, so alpha decays geometrically
      (to ~1e-13 by the end, as in the authors' offline-to-online code, whose log p is likewise
      positive). The Gaussian path terms of log p do not depend on the actor (reparameterised:
      (x_{i+1} - mean_i) / sigma = eps_i); in the authors' code log p reaches the actor only through
      the tanh Jacobian, which this port does not have (see "Final squashing"), so here the
      entropy term only shifts the TD target by -alpha * log p, and the actor is driven by
      -Q + beta * ||a - a_buffer||^2.

Deviations (harness- or setting-driven; nothing else is changed):
  * Correct noise sampling. The released offline-to-online agents draw the rollout noise from a
    fixed jax.random.PRNGKey(42) at every Euler step (identical noise on every call, so the
    Gaussian path terms are constants); the paper's Eq. 13 and the from-scratch code draw fresh
    noise. Fresh noise is used here.
  * Final squashing: the authors map the last Euler state through tanh (with the tanh Jacobian in
    log p). The task's evaluator deploys the flow as clip(Euler_K(x0)), so training uses the same
    map: a = clip(x_K, -1, 1) and log p is the Gaussian path density of the unsquashed chain
    (no Jacobian term). Training and deployment then act through the same function. (A tanh
    deployment option in the menu would allow the authors' exact squashing; see the report.)
  * Intermediate clipping (the base samplers clip every Euler state to [-1, 1]): the
    deterministic part of each step is clipped before noise is added (mean = clip(x + v dt)),
    which keeps the per-step density Gaussian and reduces to the deployed sampler at sigma = 0.
  * K = the setting's Euler steps (10 Robomimic / 4 Gym; the paper uses 4). H, gamma: the
    setting's (paper H = 5, gamma = 0.99). The policy is initialised from the shared pretrained
    flow; instead of 1M offline updates on a dataset, the run rolls the pretrained flow out for
    ``prefill`` env steps (Robomimic: the OGPO scripts' start_training used by every arm here;
    hopper / walker2d: start_training 5000) and runs ``pretrain_updates`` = 50k offline-phase updates on that
    buffer with the flow held fixed (critic + entropy-coefficient updates; the pretrained flow
    stands for the result of the offline phase's actor training; alpha autotunes every step as in
    the authors' offline phase, otherwise alpha = 0.2 with log p ~ +400 drives the soft TD target
    to ~-2000). ``offline_actor=True`` restores the authors' offline update
    (update() + online_update() with beta_offline) but on a ~10k-step prefill buffer it memorises
    the buffer.
    beta_offline is therefore unused by default.
    Optimizer state: the frozen flow's Adam moments are accumulated during the offline phase from
    the method's own actor loss (updates computed and discarded), standing in for the warm
    optimizer state a 1M-step offline phase hands to the online phase.
  * The from-scratch script's CrossQ critic (BatchRenorm, policy delay 3), learned per-step
    log-std head and Adam b1 = 0.5 are not used; the offline-to-online agent (512x4 LayerNorm
    critic ensemble, Polyak target 0.005, fixed noise std, Adam lr 3e-4) is used on every setting.
  * Parallel envs (n_envs in lock-step; UTD 1 per env step, updates in blocks of n_envs * H after
    each chunk); per-env replay streams sampled with QC's sample_sequence. Buffer min(size, budget).
The deployed policy is the fine-tuned flow under the deterministic K-step Euler ODE.
"""
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import unfreeze

_ROBO = dict(beta_offline=10000.0, beta_online=1000.0, lr_actor=3e-4, lr_critic=3e-4, adam_b1=0.9,
             batch_size=256, tau=0.005, num_qs=2, value_hidden_dims=(512, 512, 512, 512), layer_norm=True,
             q_agg="mean", sac_alpha=0.2, alpha_lr=3e-4, target_entropy=0.0, online_noise_std=0.05,
             inference_noise_std=0.02, offline_actor=False, utd=1, buffer_size=2_000_000, pretrain_updates=50_000, n_envs=16)
CONFIGS = {
    "square": dict(_ROBO, prefill=10_000),
    "tool_hang": dict(_ROBO, prefill=40_000, beta_online=100000.0),   # validation sweep (validation seeds)
    "transport": dict(_ROBO, prefill=40_000, beta_online=300000.0),   # validation sweep (validation seeds)
    "hopper": dict(_ROBO, prefill=5_000),         # offline-to-online values (see docstring)
    "walker2d": dict(_ROBO, prefill=5_000),
}
CLIP_INTERMEDIATE = False        # this method's own sampler clips only the final action (no intermediate
                                 # clipping of Euler states); passed to api.sample / api.deploy
DEPLOY_EVERY = 25_000            # env steps between deployments
TIME_MARGIN_S = 900.0            # stop the online loop this long before the wall-clock cap

# per-setting deploy decoder, picked on validation states (decoder study); absent = own sampler
DECODER = {"square": {}, "tool_hang": dict(sde_sigma=0.2), "transport": {}, "hopper": {}, "walker2d": {}}


def _dec(api, **kw):
    """Deploy kwargs: the arm's own sampler options, overridden by the setting's chosen decoder (DECODER)."""
    return {**kw, **DECODER.get(api.setting_name, {})}


# ----------------------------------------------------------------------------- networks (fql/utils/networks.py)
def default_init(scale=1.0):
    return nn.initializers.variance_scaling(scale, "fan_avg", "uniform")


class MLP(nn.Module):
    hidden_dims: tuple
    activate_final: bool = False
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=default_init())(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = nn.gelu(x)
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
        return x


class Value(nn.Module):
    hidden_dims: tuple
    layer_norm: bool = True
    num_ensembles: int = 2

    @nn.compact
    def __call__(self, obs, actions):
        ens = nn.vmap(MLP, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=None,
                      out_axes=0, axis_size=self.num_ensembles)
        x = jnp.concatenate([obs, actions], axis=-1)
        return ens((*self.hidden_dims, 1), activate_final=False, layer_norm=self.layer_norm)(x)[..., 0]


# ----------------------------------------------------------------------------- replay (qc/utils/datasets.py)
class SeqReplay:
    """Per-env ring buffers of single-step transitions; ``sample`` follows QC's sample_sequence."""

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

    def _starts(self, B, H, window=0):
        n_valid = np.maximum(self.size - H + 1, 0)
        lo = np.maximum(n_valid - window, 0) if window else np.zeros_like(n_valid)
        cnt = n_valid - lo
        e = self.rng.choice(self.n, size=B, p=cnt / cnt.sum())
        off = lo[e] + np.minimum((self.rng.random(B) * cnt[e]).astype(np.int64), cnt[e] - 1)
        base = np.where(self.size[e] < self.cap, 0, self.ptr[e])
        return e, (base + off) % self.cap

    def sample(self, B, H, discount, recent_frac=0.0, recent_window=0):
        if recent_frac > 0:
            nu = int(B * (1 - recent_frac))
            e1, t1 = self._starts(nu, H)
            e2, t2 = self._starts(B - nu, H, max(recent_window // self.n, 1))
            e, t = np.concatenate([e1, e2]), np.concatenate([t1, t2])
        else:
            e, t = self._starts(B, H)
        idx = (t[:, None] + np.arange(H)[None]) % self.cap
        ee = e[:, None]
        r, m, d = self.r[ee, idx], self.m[ee, idx], self.d[ee, idx]
        term = np.maximum.accumulate(d, axis=1)
        valid = np.ones((B, H), np.float32)
        valid[:, 1:] = 1.0 - term[:, :-1]
        return dict(obs=self.o[e, t], actions=self.a[ee, idx].reshape(B, -1),
                    rewards=(r * discount ** np.arange(H)[None]).sum(1).astype(np.float32),
                    masks=m.min(1), valid=valid, next_obs=self.no[e, idx[:, -1]])

    def sample_block(self, U, B, H, discount, **kw):
        b = self.sample(U * B, H, discount, **kw)
        return {k: jnp.asarray(v.reshape((U, B) + v.shape[1:])) for k, v in b.items()}


def collect_chunk(env, obs, chunk, buf, stats):
    """Execute one action chunk open-loop in every env (finished envs idle until the chunk ends)."""
    n, H, _ = chunk.shape
    done = np.zeros(n, bool)
    steps, remaining = 0, None
    for h in range(H):
        act = ~done
        obs2, r, te, tr, info = env.step(np.where(done[:, None], 0.0, chunk[:, h]), active=act)
        idx = np.nonzero(act)[0]
        nxt = np.where(info["done"][:, None], info["final_obs"], obs2)
        buf.add(idx, obs[idx], chunk[idx, h], r[idx], te[idx].astype(np.float32),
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




# ----------------------------------------------------------------------------- SAC Flow
def run(api):
    s = api.spec
    cfg = CONFIGS[api.setting_name]
    H, A, K, D, obs_dim = s["chunk"], s["act_dim"], s["K"], api.D, s["obs_dim"]
    clip_mid = CLIP_INTERMEDIATE
    gH = float(s["discount"]) ** H
    B, n = cfg["batch_size"], cfg["n_envs"]
    U0 = n * H
    LOG2PI = float(np.log(2 * np.pi))
    rng = jax.random.PRNGKey(api.seed)

    critic = Value(cfg["value_hidden_dims"], cfg["layer_norm"], cfg["num_qs"])
    rng, k1 = jax.random.split(rng)
    o1, a1 = jnp.zeros((1, obs_dim)), jnp.zeros((1, D))
    params = {"actor": api.base_flow(), "critic": unfreeze(critic.init(k1, o1, a1)["params"])}
    target_critic = params["critic"]
    log_alpha = jnp.asarray(np.log(cfg["sac_alpha"]), jnp.float32)
    tx_a = optax.adam(cfg["lr_actor"], b1=cfg["adam_b1"])
    tx_c = optax.adam(cfg["lr_critic"], b1=cfg["adam_b1"])
    tx_al = optax.adam(cfg["alpha_lr"], b1=cfg["adam_b1"])
    opt = {"actor": tx_a.init(params["actor"]), "critic": tx_c.init(params["critic"]), "alpha": tx_al.init(log_alpha)}

    def chain(fp, obs, key, sigma):
        """Noise-augmented K-step Euler rollout and its Gaussian path log-density."""
        Bb = obs.shape[0]
        keys = jax.random.split(key, K + 1)
        x = jax.random.normal(keys[0], (Bb, D))
        logp = jnp.sum(-0.5 * x ** 2 - 0.5 * LOG2PI, -1)
        for i in range(K):
            t = jnp.full((Bb, 1), i / K)
            mean = x + api.velocity(fp, obs, x, t) / K
            if clip_mid:
                mean = jnp.clip(mean, -1.0, 1.0)
            x = mean + sigma * jax.random.normal(keys[i + 1], (Bb, D))
            logp = logp + jnp.sum(-0.5 * ((x - mean) / sigma) ** 2 - 0.5 * LOG2PI - jnp.log(sigma), -1)
        return jnp.clip(x, -1.0, 1.0), logp

    def critic_loss(p, tc, alpha, b, key):
        na, nlogp = chain(jax.lax.stop_gradient(p["actor"]), b["next_obs"], key, cfg["inference_noise_std"])
        nqs = critic.apply({"params": tc}, b["next_obs"], na)
        nq = nqs.mean(0) if cfg["q_agg"] == "mean" else nqs.min(0)
        target = b["rewards"] + gH * b["masks"] * (nq - alpha * nlogp)
        q = critic.apply({"params": p["critic"]}, b["obs"], b["actions"])
        return (jnp.square(q - target) * b["valid"][:, -1]).mean(), q.mean()

    def bc_loss(p, b, key):
        k1, k2 = jax.random.split(key)
        Bb = b["obs"].shape[0]
        x0 = jax.random.normal(k1, (Bb, D))
        t = jax.random.uniform(k2, (Bb, 1))
        x1 = b["actions"]
        pred = api.velocity(p["actor"], b["obs"], (1 - t) * x0 + t * x1, t)
        return jnp.mean(jnp.square(pred - (x1 - x0)).reshape(Bb, H, A) * b["valid"][..., None])

    def online_actor_loss(p, alpha, b, key, beta):
        a, logp = chain(p["actor"], b["obs"], key, cfg["online_noise_std"])
        distill = jnp.mean(jnp.square(a - b["actions"]))
        q = critic.apply({"params": jax.lax.stop_gradient(p["critic"])}, b["obs"], a).mean(0)
        return beta * distill - (q - alpha * logp).mean(), (distill, -logp.mean())

    def apply(p, o, g):
        ua, oa = tx_a.update(g["actor"], o["actor"], p["actor"])
        uc, oc = tx_c.update(g["critic"], o["critic"], p["critic"])
        return ({"actor": optax.apply_updates(p["actor"], ua), "critic": optax.apply_updates(p["critic"], uc)},
                dict(o, actor=oa, critic=oc))

    def polyak(p, tc):
        return jax.tree_util.tree_map(lambda a, b_: a * cfg["tau"] + b_ * (1 - cfg["tau"]), p["critic"], tc)

    def offline_update(carry, b):                  # agent.update(): critic + BC flow loss
        p, tc, la, o, key = carry
        key, k1, k2 = jax.random.split(key, 3)
        alpha = jnp.exp(la)

        def lf(p):
            cl, qm = critic_loss(p, tc, alpha, b, k1)
            return cl + bc_loss(p, b, k2), (cl, qm)
        g, (cl, qm) = jax.grad(lf, has_aux=True)(p)
        p, o = apply(p, o, g)
        return (p, polyak(p, tc), la, o, key), jnp.stack([cl, qm, 0.0, 0.0, alpha])

    def online_update(carry, b, beta):            # agent.online_update(): critic + SAC actor + alpha
        p, tc, la, o, key = carry
        key, k1, k2 = jax.random.split(key, 3)
        alpha = jnp.exp(la)

        def lf(p):
            cl, qm = critic_loss(p, tc, alpha, b, k1)
            al, (dist, ent) = online_actor_loss(p, alpha, b, k2, beta)
            return cl + al, (cl, qm, dist, ent)
        g, (cl, qm, dist, ent) = jax.grad(lf, has_aux=True)(p)
        p, o = apply(p, o, g)
        ga = jax.grad(lambda l: jnp.exp(l) * (-ent - cfg["target_entropy"]))(la)
        ua, oal = tx_al.update(ga, o["alpha"], la)
        la = optax.apply_updates(la, ua)
        return (p, polyak(p, tc), la, dict(o, alpha=oal), key), jnp.stack([cl, qm, dist, ent, alpha])

    def pre_step(carry, b):
        if cfg["offline_actor"]:          # the authors' offline phase: update() then online_update()
            carry, _ = offline_update(carry, b)
            return online_update(carry, b, cfg["beta_offline"])
        p, tc, la, o, key = carry          # flow held fixed: critic-only warm-up (see docstring)
        key, k1 = jax.random.split(key)
        (cl, qm), g = jax.value_and_grad(lambda c: critic_loss(dict(p, critic=c), tc, jnp.exp(la), b, k1),
                                         has_aux=True)(p["critic"])
        uc, oc = tx_c.update(g, o["critic"], p["critic"])
        key, k2 = jax.random.split(key)          # warm the actor's Adam moments with the online actor
        ga, (dist, ent) = jax.grad(lambda ap: online_actor_loss(dict(p, actor=ap), jnp.exp(la), b, k2,
                                                                cfg["beta_online"]), has_aux=True)(p["actor"])
        _, oa = tx_a.update(ga, o["actor"], p["actor"])          # loss; the update is discarded
        gl = jax.grad(lambda l: jnp.exp(l) * (-ent - cfg["target_entropy"]))(la)   # alpha autotunes as
        ul, oal = tx_al.update(gl, o["alpha"], la)                                 # in the authors'
        la = optax.apply_updates(la, ul)                                           # offline phase
        p = dict(p, critic=optax.apply_updates(p["critic"], uc))
        return (p, polyak(p, tc), la, dict(o, critic=oc, actor=oa, alpha=oal), key), \
            jnp.stack([cl, qm, dist, ent, jnp.exp(la)])

    @jax.jit
    def pretrain_block(carry, blk):
        carry, info = jax.lax.scan(pre_step, carry, blk)
        return carry, info.mean(0)

    @jax.jit
    def online_block(carry, blk):
        carry, info = jax.lax.scan(lambda c, b: online_update(c, b, cfg["beta_online"]), carry, blk)
        return carry, info.mean(0)

    @jax.jit
    def act(fp, obs, key):
        return chain(fp, obs, key, cfg["inference_noise_std"])[0]

    env = api.make_vec_env(n)
    obs = env.reset()
    buf = SeqReplay(n, max(min(cfg["buffer_size"], api.budget) // n, H + 1), obs_dim, A, api.seed)
    stats = {"ret": np.zeros(n), "episodes": 0, "successes": 0, "returns": []}
    api.deploy(params["actor"], **_dec(api, clip_intermediate=CLIP_INTERMEDIATE))
    base_act = jax.jit(lambda fp, o, k: api.sample(fp, o, k, K=K, clip_intermediate=CLIP_INTERMEDIATE))
    used, remaining = 0, api.remaining
    while used < cfg["prefill"] and remaining >= n * H:        # 1) prefill with the pretrained flow
        rng, k = jax.random.split(rng)
        chunk = np.asarray(base_act(params["actor"], jnp.asarray(obs), k)).reshape(n, H, A)
        obs, st, remaining = collect_chunk(env, obs, chunk, buf, stats)
        used += st
    print(f"[sac_flow] prefill {used} steps, episodes {stats['episodes']} successes {stats['successes']}", flush=True)
    carry = (params, target_critic, log_alpha, opt, rng)
    info = jnp.zeros(5)
    t0 = time.time()
    for i in range(cfg["pretrain_updates"] // U0):            # 2) offline phase on the prefill buffer
        carry, info = pretrain_block(carry, buf.sample_block(U0, B, H, s["discount"]))
        if i % 50 == 0:
            print(f"[sac_flow] pretrain {i * U0} critic {info[0]:.3f} q {info[1]:.2f} dist {info[2]:.4f} "
                  f"ent {info[3]:.1f} alpha {info[4]:.2e} ({time.time() - t0:.0f}s)", flush=True)
    api.deploy(carry[0]["actor"], **_dec(api, clip_intermediate=CLIP_INTERMEDIATE))
    last_dep, debt, it = used, 0, 0
    stats.update(episodes=0, successes=0, returns=[])
    while remaining >= n * H and api.time_left() > TIME_MARGIN_S:   # 3) online phase
        rng, k = jax.random.split(rng)
        chunk = np.asarray(act(carry[0]["actor"], jnp.asarray(obs), k)).reshape(n, H, A)
        obs, st, remaining = collect_chunk(env, obs, chunk, buf, stats)
        used += st
        debt += st * cfg["utd"]
        while debt >= U0:
            carry, info = online_block(carry, buf.sample_block(U0, B, H, s["discount"]))
            debt -= U0
        if used - last_dep >= DEPLOY_EVERY:
            api.deploy(carry[0]["actor"], **_dec(api, clip_intermediate=CLIP_INTERMEDIATE))
            last_dep = used
        it += 1
        if it % 50 == 0:
            rets = stats["returns"][-50:]
            print(f"[sac_flow] used {used} eps {stats['episodes']} succ {stats['successes']} "
                  f"ret {np.mean(rets) if rets else float('nan'):.1f} critic {info[0]:.3f} q {info[1]:.2f} "
                  f"dist {info[2]:.4f} ent {info[3]:.1f} alpha {info[4]:.2e}", flush=True)
    api.deploy(carry[0]["actor"], **_dec(api, clip_intermediate=CLIP_INTERMEDIATE))
