"""FlowRL -- "Flow-Based Policy for Online Reinforcement Learning" (Lv, Li, Luo, Sun, Kong, Xu, Ma;
NeurIPS 2025, arXiv 2506.12811), ported from PyTorch to JAX from the authors' code
bytedance/FlowRL@e26279b331a7fb08668dc39d925ce2e9c82b2321.

Source code ported:
  model/algo.py  flowAC: update_critic (twin Q with target r + gamma * mask * min Q'(s', pi(s'));
      the behaviour-optimal critic Q_b with target r + gamma * mask * V(s'); the expectile value
      V(s) regressing min Q_b'(s, a) with expectile tau = 0.9), update_policy (the
      Wasserstein-2-regularised objective  -min Q(s, pi(s)) + w * L_CFM  with
      w = clamp(lambda * exp(relu(Q_b(s,a) - Q(s,pi)) - mean), 1e-3, 1) and the conditional
      flow-matching loss towards replay actions), update_parameters (policy + target updates
      every target_update_interval = 2 critic updates; soft target rate tau = 0.95),
      select_action (exploration noise level epsilon = 0 -> no added noise).
  model/model.py  QNetwork / ValueNetwork (Linear -> [LN, Linear, LN, GELU, Linear, LN, GELU,
      Linear, LN] -> Linear, width 512, xavier-uniform init, zero bias).
  utilis/Replaybuffer.py  ReplayMemory.sample (80% uniform + 20% from the latest 2048 transitions).
  utilis/default_config.py + main.py  (lr 3e-4 both nets, batch 256, gamma 0.99, buffer 1M,
      updates_per_step 1, start_steps 5000, quantile 0.9, lamda 0.1).
Hyper-parameters: the paper's Table 1 is a single setting for every task (lr 3e-4, batch 256,
buffer 1e6, expectile 0.9, lambda 0.1, critic 512-wide); it is used on all four settings with the
setting's discount. (README: quantile 0.8 is recommended for HumanoidBench; not applicable.)

Deviations (harness- or setting-driven; nothing else is changed):
  * Policy network and sampler. FlowRL's policy is its own 2-layer ELU+LayerNorm MLP integrated
    with ONE midpoint step from x0 = clamp(N(0, I), -1, 1) and squashed by tanh. Here the policy
    is the shared pretrained flow (base architecture) and actions are produced by the setting's
    deployed sampler (K Euler steps from x0 ~ N(0, I), the setting sampler's intermediate
    clipping, final clip to [-1, 1]); the Q-gradient is back-propagated through those K steps
    (FlowRL back-propagates through its single midpoint step). Training and deployment therefore
    act through the same function.
  * Action chunks: the policy emits H-step chunks executed open-loop (the setting's chunk), so
    the critics are chunk critics: targets r_{t:t+H} + gamma^H * mask * (.), replay sequences
    sampled per env stream with Q-chunking's sample_sequence; the flow-matching loss is masked by
    its per-step ``valid`` flags. TD losses (Q, Q_b, V) are weighted by ``tdw``: 1 for sequences
    inside one episode (QC's valid[-1]) AND for sequences whose episode TERMINATES inside them,
    with the reward summed up to the termination and mask 0; 0 only for sequences cut by a
    time-limit truncation (no bootstrap state for the rest of the chunk). FlowRL trains every
    terminal transition with mask 0; QC's valid[-1] (the first grid's weight) drops the last H-1
    starts of every terminated episode, so Q at the states just before a hopper / walker2d fall is never
    fitted, only bootstrapped into, which a Q-ascending actor can exploit. The 80/20 uniform/recent mix is
    kept (recent window 2048 transitions, split evenly over the env streams).
  * Flow-matching source. FlowRL draws x0 = clamp(N(0, I), -1, 1) both in its sampler
    (policy_flow.py sample / sample_env) and in the CFM loss (algo.py update_parameters), so the
    loss trains the velocity field on the source its sampler starts from. Here the sampler is the
    deployed one, x0 ~ N(0, I) unclamped (flow_nets.euler_sample, the base flow's training
    source), so the CFM loss draws its x0 from N(0, I) as well (a clamped x0 would train the
    field on a source the sampler never uses).
  * The released update_policy multiplies the per-sample weights by the batch-MEAN flow-matching
    loss (F.mse_loss(..., reduction='mean')), so the effective regulariser is mean(w) * L_CFM;
    this is reproduced exactly. bf16 autocast is not used (fp32).
  * Start: FlowRL takes start_steps = 5000 uniformly random actions; here the pretrained flow is
    rolled out for ``prefill`` env steps instead (Robomimic: the OGPO scripts' start_training
    shared by every arm here; hopper / walker2d: 5000), then ``pretrain_updates`` = 50k critic-side FlowRL
    updates (Q, Q_b, V and their targets) on that buffer with the flow held fixed -- the same
    offline-phase schedule as this task's FQL / SAC Flow arms -- then online, where every network
    trains as in FlowRL. (The policy is not trained on the ~10k-step prefill buffer alone, which it
    would memorise.)
    Optimizer state: the frozen flow's Adam moments are accumulated during the offline phase from
    the method's own actor loss (updates computed and discarded), standing in for the warm
    optimizer state a 1M-step offline phase hands to the online phase.
  * Parallel envs (n_envs in lock-step; one update per env step, in blocks of n_envs * H after
    each chunk). Buffer min(1M, budget).
The deployed policy is the fine-tuned flow under the deterministic K-step Euler ODE, with K = 1:
FlowRL's own flow-step count (utilis/default_config.py:21), trained and deployed at that K (FLOW_K).
"""
import time
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import unfreeze

_ALL = dict(lr=3e-4, batch_size=256, tau=0.95, target_update_interval=2, quantile=0.9, lamda=0.1,
            cfm_min=1e-3, cfm_max=1.0, hidden=512, recent_frac=0.2, recent_window=2048, utd=1,
            buffer_size=1_000_000, pretrain_updates=50_000, n_envs=16)
CONFIGS = {
    "square": dict(_ALL, prefill=10_000),
    "tool_hang": dict(_ALL, prefill=40_000),
    "transport": dict(_ALL, prefill=40_000),
    "hopper": dict(_ALL, prefill=5_000),
    "walker2d": dict(_ALL, prefill=5_000),
}
CLIP_INTERMEDIATE = False        # this method's own sampler clips only the final action (no intermediate
                                 # clipping of Euler states); passed to api.sample / api.deploy
FLOW_K = 1                       # FlowRL's flow steps (utilis/default_config.py:21 "steps": 1); None = setting's K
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
        # TD weight: windows that stay inside one episode (QC's valid[-1]) plus windows whose episode
        # TERMINATES inside them (target = reward up to the termination, mask 0: the chunk analogue of
        # FlowRL's per-transition terminal target); windows cut by a time-limit truncation stay out.
        tdw = np.maximum(valid[:, -1], 1.0 - (m * valid + (1.0 - valid)).min(1)).astype(np.float32)
        return dict(obs=self.o[e, t], actions=self.a[ee, idx].reshape(B, -1),
                    rewards=(r * valid * discount ** np.arange(H)[None]).sum(1).astype(np.float32),
                    masks=m.min(1), valid=valid, tdw=tdw, next_obs=self.no[e, idx[:, -1]])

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




# ----------------------------------------------------------------------------- FlowRL networks (model/model.py)
class ValueBlockNet(nn.Module):
    """Linear(in, h) -> LN, Linear, LN, GELU, Linear, LN, GELU, Linear, LN -> Linear(h, 1)."""
    hidden: int

    @nn.compact
    def __call__(self, x):
        d = lambda m: nn.Dense(m, kernel_init=default_init())
        x = d(self.hidden)(x)
        x = d(self.hidden)(nn.LayerNorm()(x))
        x = d(self.hidden)(nn.gelu(nn.LayerNorm()(x)))
        x = d(self.hidden)(nn.gelu(nn.LayerNorm()(x)))
        return d(1)(nn.LayerNorm()(x))[..., 0]


class TwinQ(nn.Module):
    hidden: int

    @nn.compact
    def __call__(self, obs, actions):
        ens = nn.vmap(ValueBlockNet, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=None,
                      out_axes=0, axis_size=2)
        return ens(self.hidden)(jnp.concatenate([obs, actions], -1))


# ----------------------------------------------------------------------------- FlowRL
def run(api):
    s = api.spec
    cfg = CONFIGS[api.setting_name]
    H, A, D, obs_dim = s["chunk"], s["act_dim"], api.D, s["obs_dim"]
    K = s["K"] if FLOW_K is None else FLOW_K
    gH = float(s["discount"]) ** H
    B, n = cfg["batch_size"], cfg["n_envs"]
    U0 = n * H
    rng = jax.random.PRNGKey(api.seed)

    qnet, vnet = TwinQ(cfg["hidden"]), ValueBlockNet(cfg["hidden"])
    rng, k1, k2, k3 = jax.random.split(rng, 4)
    o1, a1 = jnp.zeros((1, obs_dim)), jnp.zeros((1, D))
    q0 = unfreeze(qnet.init(k1, o1, a1)["params"])
    p = {"actor": api.base_flow(), "q": q0, "q_targ": q0,
         "qb": q0, "qb_targ": q0,                         # hard_update(critic_buffer, critic)
         "v": unfreeze(vnet.init(k3, o1)["params"])}
    tx = optax.adam(cfg["lr"])
    opt = {k: tx.init(p[k]) for k in ("actor", "q", "qb", "v")}

    def pi(fp, obs, key):
        return api.sample(fp, obs, key, K=K, clip_intermediate=CLIP_INTERMEDIATE)

    def step_opt(p, opt, name, g):
        u, opt_n = tx.update(g, opt[name], p[name])
        return dict(p, **{name: optax.apply_updates(p[name], u)}), dict(opt, **{name: opt_n})

    def update(carry, b, train_actor):
        p, opt, cnt, key = carry
        key, k1, k2, k3, k4 = jax.random.split(key, 5)
        vl = b["tdw"]
        # critic: r + gamma^H * mask * min Q'(s', pi(s'))
        na = pi(p["actor"], b["next_obs"], k1)
        target = jax.lax.stop_gradient(b["rewards"] + gH * b["masks"] * qnet.apply({"params": p["q_targ"]}, b["next_obs"], na).min(0))
        lq = lambda qp: (jnp.square(qnet.apply({"params": qp}, b["obs"], b["actions"]) - target) * vl).mean(1).sum()
        cl, g = jax.value_and_grad(lq)(p["q"])
        p, opt = step_opt(p, opt, "q", g)
        # behaviour-optimal critic: r + gamma^H * mask * V(s')
        tb = jax.lax.stop_gradient(b["rewards"] + gH * b["masks"] * vnet.apply({"params": p["v"]}, b["next_obs"]))

        def lqb(qp):
            qb = qnet.apply({"params": qp}, b["obs"], b["actions"])
            return (jnp.square(qb - tb) * vl).mean(1).sum(), qb.min(0)
        (bl, q_buffer), g = jax.value_and_grad(lqb, has_aux=True)(p["qb"])
        q_buffer = jax.lax.stop_gradient(q_buffer)
        p, opt = step_opt(p, opt, "qb", g)
        # expectile value of the behaviour-optimal critic's target
        qt = qnet.apply({"params": p["qb_targ"]}, b["obs"], b["actions"]).min(0)

        def lv(vp):
            err = qt - vnet.apply({"params": vp}, b["obs"])
            w = jnp.where(err < 0, 1 - cfg["quantile"], cfg["quantile"])
            return (w * err ** 2 * vl).mean()
        vloss, g = jax.value_and_grad(lv)(p["v"])
        p, opt = step_opt(p, opt, "v", g)

        # W2-regularised policy update + soft target updates, every target_update_interval updates
        def policy_step(args):
            p, opt = args

            def lp(ap):
                a = pi(ap, b["obs"], k2)
                qpi = qnet.apply({"params": p["q"]}, b["obs"], a).min(0)
                w = jax.nn.relu(q_buffer - qpi)
                w = jax.lax.stop_gradient(jnp.clip(cfg["lamda"] * jnp.exp(w - w.mean()), cfg["cfm_min"], cfg["cfm_max"]))
                a0 = jax.random.normal(k3, a.shape)          # the sampler's own source (see docstring)
                t = jax.random.uniform(k4, (a.shape[0], 1))
                x1 = b["actions"]
                pred = api.velocity(ap, b["obs"], t * x1 + (1 - t) * a0, t)
                err = jnp.square(pred - (x1 - a0)).reshape(-1, H, A) * b["valid"][..., None]
                cfm = err.sum() / (jnp.maximum(b["valid"].sum(), 1.0) * A)     # mean over valid entries
                return (-qpi + w * cfm).mean(), (qpi.mean(), w.mean(), cfm)
            g, aux = jax.grad(lp, has_aux=True)(p["actor"])
            p, opt = step_opt(p, opt, "actor", g)
            soft = lambda tg, src: jax.tree_util.tree_map(lambda x, y: x * (1 - cfg["tau"]) + y * cfg["tau"], tg, src)
            p = dict(p, q_targ=soft(p["q_targ"], p["q"]), qb_targ=soft(p["qb_targ"], p["qb"]))
            return p, opt, jnp.stack(aux)

        def targets_only(args):           # offline warm-up: flow held fixed, its Adam moments warm up
            p, opt = args
            p_new, opt_new, aux = policy_step(args)
            return dict(p_new, actor=p["actor"]), opt_new, aux

        def skip(args):
            return args[0], args[1], jnp.zeros(3)
        p, opt, aux = jax.lax.cond(cnt % cfg["target_update_interval"] == 0,
                                   policy_step if train_actor else targets_only, skip, (p, opt))
        return (p, opt, cnt + 1, key), jnp.concatenate([jnp.stack([cl, bl, vloss]), aux])

    @partial(jax.jit, static_argnums=2)
    def train_block(carry, blk, train_actor=True):
        carry, info = jax.lax.scan(lambda c, b: update(c, b, train_actor), carry, blk)
        return carry, info.mean(0) * jnp.asarray([1, 1, 1, 2, 2, 2.0])   # policy stats: every 2nd step

    act = jax.jit(pi)
    env = api.make_vec_env(n)
    obs = env.reset()
    buf = SeqReplay(n, max(min(cfg["buffer_size"], api.budget) // n, H + 1), obs_dim, A, api.seed)
    stats = {"ret": np.zeros(n), "episodes": 0, "successes": 0, "returns": []}
    api.deploy(p["actor"], **_dec(api, K=K, clip_intermediate=CLIP_INTERMEDIATE))
    used, remaining = 0, api.remaining
    while used < cfg["prefill"] and remaining >= n * H:        # 1) prefill with the pretrained flow
        rng, k = jax.random.split(rng)
        chunk = np.asarray(act(p["actor"], jnp.asarray(obs), k)).reshape(n, H, A)
        obs, st, remaining = collect_chunk(env, obs, chunk, buf, stats)
        used += st
    print(f"[flowrl] prefill {used} steps, episodes {stats['episodes']} successes {stats['successes']}", flush=True)
    samp = dict(recent_frac=cfg["recent_frac"], recent_window=cfg["recent_window"])
    carry = (p, opt, jnp.asarray(0), rng)
    info = jnp.zeros(6)
    t0 = time.time()
    for i in range(cfg["pretrain_updates"] // U0):            # 2) updates on the prefill buffer
        carry, info = train_block(carry, buf.sample_block(U0, B, H, s["discount"], **samp), False)
        if i % 50 == 0:
            print(f"[flowrl] pretrain {i * U0} q {info[0]:.3f} qb {info[1]:.3f} v {info[2]:.3f} "
                  f"Qpi {info[3]:.2f} w {info[4]:.3f} cfm {info[5]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    api.deploy(carry[0]["actor"], **_dec(api, K=K, clip_intermediate=CLIP_INTERMEDIATE))
    last_dep, debt, it = used, 0, 0
    stats.update(episodes=0, successes=0, returns=[])
    while remaining >= n * H and api.time_left() > TIME_MARGIN_S:   # 3) online phase
        rng, k = jax.random.split(rng)
        chunk = np.asarray(act(carry[0]["actor"], jnp.asarray(obs), k)).reshape(n, H, A)
        obs, st, remaining = collect_chunk(env, obs, chunk, buf, stats)
        used += st
        debt += st * cfg["utd"]
        while debt >= U0:
            carry, info = train_block(carry, buf.sample_block(U0, B, H, s["discount"], **samp))
            debt -= U0
        if used - last_dep >= DEPLOY_EVERY:
            api.deploy(carry[0]["actor"], **_dec(api, K=K, clip_intermediate=CLIP_INTERMEDIATE))
            last_dep = used
        it += 1
        if it % 50 == 0:
            rets = stats["returns"][-50:]
            print(f"[flowrl] used {used} eps {stats['episodes']} succ {stats['successes']} "
                  f"ret {np.mean(rets) if rets else float('nan'):.1f} q {info[0]:.3f} qb {info[1]:.3f} "
                  f"v {info[2]:.3f} Qpi {info[3]:.2f} w {info[4]:.3f} cfm {info[5]:.4f}", flush=True)
    api.deploy(carry[0]["actor"], **_dec(api, K=K, clip_intermediate=CLIP_INTERMEDIATE))
