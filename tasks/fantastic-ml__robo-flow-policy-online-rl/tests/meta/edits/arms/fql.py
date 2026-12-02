"""FQL -- Flow Q-Learning (Park, Li, Levine, ICML 2025, arXiv 2502.02538) with action chunks as in
Q-chunking's QC-FQL (Li, Zhou, Levine, NeurIPS 2025, arXiv 2507.07969), ported to the harness.

Source code ported (JAX -> JAX, line-by-line):
  seohongpark/fql@e8cd16eb  agents/fql.py (FQLAgent.critic_loss / actor_loss / total_loss /
      target_update / sample_actions / compute_flow_actions, get_config), utils/networks.py (MLP,
      Value with a 2-member ensemble, default_init), main.py (online loop: one update per env step).
  ColinQiyangLi/qc@48283b4f  agents/acfql.py (ACFQLAgent: the chunked critic Q(s, a_{t:t+H}) with
      target r_{t:t+H} + gamma^H * mask * Q', valid-masked TD and BC losses, distill-ddpg actor),
      utils/datasets.py (Dataset.sample_sequence: cumulative discounted chunk reward, min-mask,
      terminal/valid bookkeeping), main.py (online loop: whole chunk executed open-loop, one
      update per env step after start_training).

Method: a BC flow v_phi (FQL trains it by flow matching on replay actions; here it is the fixed
pretrained flow, see Deviations); a one-step policy
mu_omega(s, z) trained with  alpha * ||mu_omega(s, z) - ODE_K(v_phi)(s, z)||^2  -  Q(s, clip(mu_omega))
(Q = mean of the ensemble, no gradient into the critic, no gradient from distillation into the
flow); the critic regresses r + gamma^H * mask * mean_k Q'_k(s', clip(mu_omega(s', z'))) with a
Polyak target (tau 0.005). One Adam (lr 3e-4) over critic + flow + one-step policy, batch 256.
Actions are explored and deployed with the one-step policy.

Hyper-parameters per setting (CONFIGS):
  square / tool_hang / transport: QC paper (arXiv 2507.07969v4) Table 3 (batch 256, lr 3e-4,
      tau 5e-3, 2 critics, 512x4 critic with LayerNorm, UTD 1, flow steps 10) and Table 4 robomimic
      alpha = 10000 (FQL, FQL-n and QC-FQL on lift/can/square), q_agg = mean (acfql.get_config).
      The SAC Flow paper (arXiv 2509.25756) Table 4 lists the same FQL/QC-FQL robomimic alpha.
      Reward-scale mapping: QC's robomimic critic sees -1 per step (0 on the success step) with
      gamma = 0.99, so |Q| ~ 1/(1 - 0.99) = 100 and alpha = 10000 weighs the distillation term
      against a Q term of that size. Here the discount is the setting's (square 0.99, tool_hang
      0.999: |Q| ~ 100 vs ~ 1000), so the un-normalised alpha would put a 10x stronger Q pull on
      tool_hang than the source ever used. FQL's own
      scale-free form is used instead: normalize_q_loss = True (q_loss / stop_grad(mean |Q|)) with
      alpha = 10000 / 100 = 100, which equals the source's weighting at the source's Q scale
      and carries it to gamma = 0.999.
  hopper / walker2d: the FQL README's recipe, normalize_q_loss=True with alpha from its grid
      [0.03..10]; alpha = 10 (the agents/fql.py default, top of that grid). All other values:
      fql get_config.

Deviations (harness- or setting-driven; nothing else is changed):
  * The BC flow is held fixed at the pretrained flow in BOTH phases (``TRAIN_BC_FLOW = False``).
    In FQL/QC the BC flow keeps training online on a replay buffer that is initialised with the
    whole offline dataset (fql main.py ReplayBuffer.create_from_initial_dataset; qc main.py the
    same), so its flow-matching target stays anchored on the demonstrations. Here no dataset
    exists: after the 10k-step prefill the buffer is the one-step policy's own data, and training
    the flow on it turns the behaviour anchor into a self-imitation loop (flow <- fit(one-step
    data), one-step <- distill(flow) + Q). The pretrained flow is the behaviour model of the data
    FQL's BC term targets, so holding it fixed is the dataset-anchored limit of FQL's BC component.
    The flow-matching loss is still computed and logged (``bc``: the base flow's loss on the replay
    actions, a support diagnostic). The fixed flow is used everywhere (one reading of FQL's
    dataset-anchored BC term for every setting).
  * Offline-to-online without a dataset. FQL/QC run 1M offline updates on a demonstration set
    before going online; here no data exists and the shared pretrained flow stands for the result
    of the offline BC component. The run rolls the pretrained flow out for ``prefill`` env steps
    (= the OGPO scripts' buffer.start_training used by every arm of this task on Robomimic;
    QC/FQL start_training = 5000 on hopper / walker2d), then runs ``pretrain_updates`` = 50k FQL updates on
    that buffer as the (shortened) offline phase with the BC flow held fixed (critic + one-step
    policy only: distillation from the pretrained flow and the Q term), then the online phase
    (critic + one-step policy; the flow stays fixed, see the previous item). The flow is not
    trained in the offline phase either: ~1300 epochs over the ~17 prefill episodes would fit it to
    that buffer alone. The offline phase is 50k updates instead of the source's 1M: it sees only the
    ~18 prefill episodes' states, and the shorter phase saves wall clock.
  * The BC flow v_phi IS the base architecture, initialised from the pretrained flow (QC/FQL
    initialise it randomly and BC-train it offline). The chunk length H, the Euler step count K
    (10 Robomimic / 4 Gym, with the Gym base samplers' intermediate clipping) and the
    discount are the setting's (QC: H = 5, gamma = 0.99).
  * One-step policy architecture. FQL's mu_omega is ActorVectorField without a time input, i.e. an
    MLP of [s, z] with the actor's widths. Here mu_omega(s, z) = z + f_omega(s, z, t=0) where
    f_omega has exactly the base velocity architecture: with the
    time input held at the constant 0 the time branch is a learned bias, so the function class is
    an MLP of [s, z] with the base widths plus an identity skip from z. This makes the one-step
    policy deployable through the existing menu as a K=1 flow: the evaluator's 1-step Euler is
    clip(z + v(s, z, 0)) = clip(mu_omega(s, z)), exactly FQL's acting rule (deterministic in z,
    z ~ N(0, I) drawn by the evaluator). ``DEPLOY = "bc_flow"`` instead deploys v_phi under K steps.
  * One-step initialisation: FQL initialises mu_omega randomly and trains it for 1M offline steps on
    a dataset. Here (``ONESTEP_INIT = "base"``) f_omega starts from the pretrained flow's weights
    (so mu_omega starts as the flow's 1-step Euler map) and is distilled from there; with no
    dataset, FQL's random init would be distilled from the ~20 prefill episodes' states only
    ("random" restores FQL's init).
  * Parallel envs: ``n_envs`` envs stepped in lock-step (QC/FQL step one env); the update count
    is kept at one update per env step (UTD 1), executed in blocks of n_envs * H updates after
    each chunk; a finished env idles until the chunk ends. Replay sequences are sampled per env
    stream with QC's sample_sequence semantics. Buffer size min(2M, budget).
"""
import time
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import unfreeze

import policy_menu

_ROBO = dict(alpha=100.0, normalize_q_loss=True, q_agg="mean", lr=3e-4, batch_size=256, tau=0.005,
             num_qs=2, value_hidden_dims=(512, 512, 512, 512), layer_norm=True, utd=1, buffer_size=2_000_000,
             pretrain_updates=50_000, n_envs=16)
CONFIGS = {
    "square": dict(_ROBO, prefill=10_000),
    "tool_hang": dict(_ROBO, prefill=40_000),
    "transport": dict(_ROBO, prefill=40_000),
    "hopper": dict(_ROBO, alpha=10.0, normalize_q_loss=True, prefill=5_000),
    "walker2d": dict(_ROBO, alpha=10.0, normalize_q_loss=True, prefill=5_000),
}
DEPLOY = "onestep_k1"            # or "bc_flow"
TRAIN_BC_FLOW = False            # True: FQL's online BC update of the flow on the (dataset-free) replay buffer
ONESTEP_INIT = "base"            # "base": f_omega starts from the pretrained flow's weights; "random": FQL's init
CLIP_INTERMEDIATE = False        # this method's own sampler clips only the final action (no intermediate
                                 # clipping of Euler states); passed to api.sample / api.deploy
DEPLOY_EVERY = 25_000            # env steps between deployments
TIME_MARGIN_S = 900.0            # stop the online loop this long before the wall-clock cap

DECODER = {}                     # per-setting deploy decoder, picked on validation states (decoder study); {} = own sampler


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


# ----------------------------------------------------------------------------- FQL
def run(api):
    s = api.spec
    cfg = CONFIGS[api.setting_name]
    H, A, K, D, obs_dim = s["chunk"], s["act_dim"], s["K"], api.D, s["obs_dim"]
    clip_mid = CLIP_INTERMEDIATE
    gH = float(s["discount"]) ** H
    B, n = cfg["batch_size"], cfg["n_envs"]
    U0 = n * H                                           # updates per block (= env steps per chunk)
    rng = jax.random.PRNGKey(api.seed)

    vel_mod, _ = policy_menu.base_velocity_module(s)
    critic = Value(cfg["value_hidden_dims"], cfg["layer_norm"], cfg["num_qs"])
    rng, k1, k2 = jax.random.split(rng, 3)
    o1, a1, t1 = jnp.zeros((1, obs_dim)), jnp.zeros((1, D)), jnp.zeros((1, 1))
    onestep0 = unfreeze(vel_mod.init(k1, o1, a1, t1)["params"]) if ONESTEP_INIT == "random" else api.base_flow()
    base = api.base_flow()
    sh = lambda tr: jax.tree_util.tree_map(jnp.shape, tr)
    assert sh(onestep0) == sh(base), "one-step tree != base tree"
    params = {"critic": unfreeze(critic.init(k2, o1, a1)["params"]), "bc": base, "onestep": onestep0}
    target_critic = params["critic"]
    tx = optax.adam(cfg["lr"])
    opt = tx.init(params)

    def ode(fp, obs, x0):
        return api.sample(fp, obs, None, K=K, x0=x0, clip_intermediate=CLIP_INTERMEDIATE)

    def onestep_raw(op, obs, z):
        return z + api.velocity(op, obs, z, jnp.zeros((obs.shape[0], 1)))

    def loss_fn(p, tc, b, key):
        sg = jax.lax.stop_gradient(p)
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        Bb = b["obs"].shape[0]
        # critic (acfql.critic_loss)
        nz = jax.random.normal(k1, (Bb, D))
        na = jnp.clip(onestep_raw(sg["onestep"], b["next_obs"], nz), -1.0, 1.0)
        nqs = critic.apply({"params": tc}, b["next_obs"], na)
        nq = nqs.mean(0) if cfg["q_agg"] == "mean" else nqs.min(0)
        target = b["rewards"] + gH * b["masks"] * nq
        q = critic.apply({"params": p["critic"]}, b["obs"], b["actions"])
        critic_loss = (jnp.square(q - target) * b["valid"][:, -1]).mean()
        # BC flow loss on the valid chunk steps (acfql.actor_loss)
        x0 = jax.random.normal(k2, (Bb, D))
        t = jax.random.uniform(k3, (Bb, 1))
        x1 = b["actions"]
        pred = api.velocity(p["bc"], b["obs"], (1 - t) * x0 + t * x1, t)
        bc_loss = jnp.mean(jnp.square(pred - (x1 - x0)).reshape(Bb, H, A) * b["valid"][..., None])
        # distillation + Q loss (distill-ddpg)
        z = jax.random.normal(k4, (Bb, D))
        target_a = ode(sg["bc"], b["obs"], z)
        a_os = onestep_raw(p["onestep"], b["obs"], z)
        distill = jnp.mean(jnp.square(a_os - target_a))
        qs = critic.apply({"params": sg["critic"]}, b["obs"], jnp.clip(a_os, -1.0, 1.0))
        qm = qs.mean(0)
        q_loss = -qm.mean()
        if cfg["normalize_q_loss"]:
            q_loss = jax.lax.stop_gradient(1.0 / jnp.abs(qm).mean()) * q_loss
        actor_loss = bc_loss + cfg["alpha"] * distill + q_loss
        return critic_loss + actor_loss, jnp.stack([critic_loss, bc_loss, distill, q_loss, q.mean()])

    def one_update(carry, b, train_bc):
        p, tc, o, key = carry
        key, k = jax.random.split(key)
        g, info = jax.grad(loss_fn, has_aux=True)(p, tc, b, k)
        upd, o = tx.update(g, o, p)
        if not train_bc:              # the flow stays fixed (see TRAIN_BC_FLOW)
            upd = dict(upd, bc=jax.tree_util.tree_map(jnp.zeros_like, upd["bc"]))
        p = optax.apply_updates(p, upd)
        tc = jax.tree_util.tree_map(lambda a, b_: a * cfg["tau"] + b_ * (1 - cfg["tau"]), p["critic"], tc)
        return (p, tc, o, key), info

    @partial(jax.jit, static_argnums=5)
    def train_block(p, tc, o, key, blk, train_bc=True):
        (p, tc, o, key), info = jax.lax.scan(lambda c, b: one_update(c, b, train_bc), (p, tc, o, key), blk)
        return p, tc, o, key, info.mean(0)

    @jax.jit
    def act_base(fp, obs, key):
        return api.sample(fp, obs, key, K=K, clip_intermediate=CLIP_INTERMEDIATE)

    @jax.jit
    def act_onestep(op, obs, key):
        return jnp.clip(onestep_raw(op, obs, jax.random.normal(key, (obs.shape[0], D))), -1.0, 1.0)

    def deploy(p):
        if DEPLOY == "onestep_k1":
            api.deploy(p["onestep"], **_dec(api, K=1, clip_intermediate=CLIP_INTERMEDIATE))
        else:
            api.deploy(p["bc"], **_dec(api, clip_intermediate=CLIP_INTERMEDIATE))

    env = api.make_vec_env(n)
    obs = env.reset()
    buf = SeqReplay(n, max(min(cfg["buffer_size"], api.budget) // n, H + 1), obs_dim, A, api.seed)
    stats = {"ret": np.zeros(n), "episodes": 0, "successes": 0, "returns": []}
    api.deploy(base, **_dec(api, clip_intermediate=CLIP_INTERMEDIATE))
    used, remaining = 0, api.remaining
    # 1) prefill with the pretrained flow
    while used < cfg["prefill"] and remaining >= n * H:
        rng, k = jax.random.split(rng)
        chunk = np.asarray(act_base(params["bc"], jnp.asarray(obs), k)).reshape(n, H, A)
        obs, st, remaining = collect_chunk(env, obs, chunk, buf, stats)
        used += st
    print(f"[fql] prefill {used} steps, episodes {stats['episodes']} successes {stats['successes']}", flush=True)
    # 2) offline phase on the prefill buffer
    t0 = time.time()
    for i in range(cfg["pretrain_updates"] // U0):
        blk = buf.sample_block(U0, B, H, s["discount"])
        params, target_critic, opt, rng, info = train_block(params, target_critic, opt, rng, blk, False)
        if i % 50 == 0:
            print(f"[fql] pretrain {i * U0} critic {info[0]:.3f} bc {info[1]:.4f} distill {info[2]:.4f} "
                  f"q_loss {info[3]:.2f} q {info[4]:.2f} ({time.time() - t0:.0f}s)", flush=True)
    deploy(params)
    # 3) online phase
    last_dep, debt, it = used, 0, 0
    info = jnp.zeros(5)
    stats.update(episodes=0, successes=0, returns=[])
    while remaining >= n * H and api.time_left() > TIME_MARGIN_S:
        rng, k = jax.random.split(rng)
        chunk = np.asarray(act_onestep(params["onestep"], jnp.asarray(obs), k)).reshape(n, H, A)
        obs, st, remaining = collect_chunk(env, obs, chunk, buf, stats)
        used += st
        debt += st * cfg["utd"]
        while debt >= U0:
            blk = buf.sample_block(U0, B, H, s["discount"])
            params, target_critic, opt, rng, info = train_block(params, target_critic, opt, rng, blk,
                                                                TRAIN_BC_FLOW)
            debt -= U0
        if used - last_dep >= DEPLOY_EVERY:
            deploy(params)
            last_dep = used
        it += 1
        if it % 50 == 0:
            rets = stats["returns"][-50:]
            print(f"[fql] used {used} eps {stats['episodes']} succ {stats['successes']} "
                  f"ret {np.mean(rets) if rets else float('nan'):.1f} critic {info[0]:.3f} bc {info[1]:.4f} "
                  f"distill {info[2]:.4f} q {info[4]:.2f}", flush=True)
    deploy(params)
