"""DiPOD (Jiang, Feng, Abbeel, Jiao, Kanazawa, Haghtalab, "DiPOD: Diffusion Policy Optimization
without Drifting Apart", arXiv 2606.13795): FPO++ with the on-policy ELBO regulariser of Algorithm 2 /
Eq. (7), theta <- theta + eta * mean_i [ g_theta(o_i, a_i) + beta * grad ELBO_theta(a_i | o_i) ].
Sources: Astro-Eric/DiPOD-release@0028cb07 language/d1/diffu-grpo/diffu_grpo_trainer.py compute_loss
(the FPO + DiPOD loss: loss = -min(rho A, clip(rho) A).mean() - dipod_beta * current_elbos.mean(), with
current_elbos the SAME ELBO estimate (same stored randomness) that forms the ratio rho) and
language/SPG/spg/spg_trainer.py (same regulariser on SPG). The gradient estimator g is FPO++ (the
paper's continuous-control instantiation: "FPO++, a variant of FPO that gives an adequate gradient
estimator"), ported to JAX from amazon-far/fpo-control@8f460e44 manipulation_experiments/
finetune_online_rl.py + src/flow_model.py exactly as in arms/fpo_pp.py (per-sample ratio, Huber CFM,
clamp_old_cfm_loss / clamp_logratio, chunk-level PPO); for a flow policy ELBO = -CFM loss in the units of
the FPO ratio, so the regulariser adds beta * (per-sample CFM loss summed over the valid chunk positions,
averaged over the rollout minibatch) to the actor loss, for positive and negative advantages alike.
beta = 0.05, the paper's fixed value for all language experiments ("we fix beta = 0.05"; Table 3 ablation
optimum). The paper's motion-tracking experiment instead runs one initial self-distillation stage before
FPO++ (fpo-control/fpo_rsl_rl/.../runners/self_distillation.py); that variant targets from-scratch
training (it distils a randomly initialised actor), so for post-training a pretrained flow this arm uses
the paper's practical algorithm (Algorithm 2).
FPO++ hyper-parameters per setting (fpo_experiments_summary.md section 1.1 + FlowPPOConfig defaults):
  square    : "Square" column (clip 0.01, grad-norm 25, Huber delta 1, no clamps, discount 0.995)
  tool_hang : "Square" column; discount = the setting's 0.999
  transport : "Threading" column (clip 0.01, grad-norm 1, Huber 0.1, clamp_logratio 5,
              clamp_old_cfm_loss 4, discount 0.999); actor lr by a validation-seed sweep (1 seed per
              value, AUC on validation initial states): {5e-7, 1e-6, 3e-6, 1e-5} -> 3e-6
  hopper, walker2d : "Square" column with the setting's discount 0.99
Trust region: PPO (the FPO++ paper disables ASPO for manipulation fine-tuning); ASPO selectable via
TRUST_REGION.
Deployed policy: the fine-tuned flow under the setting's K-step Euler sampler from x0 ~ N(0, I)
(zero-sampling available via ZERO_SAMPLING_DEPLOY but off by default).

Deviations from the reference (all deliberate):
  * beta is the language-model value; the paper reports no beta for continuous control (its control run
    uses the initial self-distillation variant instead, see above).
  * Everything listed for the FPO++ port (arms/fpo_pp.py): the setting's state-based pretrained flow and
    K / chunk instead of their image-based policies; raw-state 512-256-1 critic; this repo's flow-time
    convention; the authors' batch geometry (30 envs x 100 chunks per iteration, 8 minibatches,
    10 epochs) with the setting's budget as the total; per-iteration resets only when 100 chunks cover
    the horizon (square, transport); envs idle after an episode ends mid-chunk and GAE runs over the
    executed steps; their chunk-boundary next_done reset not reproduced; N // 8 full minibatches;
    wall-clock guard at 1.5 iterations.
  * Reward: the update is fed the source's reward, robosuite's sparse reward
    (1 on the success step, 0 otherwise; the episode terminates on success: fpo-control
    manipulation_experiments/src/dexmg_env.py:303-324, success = reward == 1.0). The harness pays
    -1 per step and +5 on success (the OGPO convention), i.e. (r + 1) / 6 is exactly the source
    reward. Fed the -1 / +5 reward directly, the value target carries the time left before the
    horizon cut (-(1 - gamma^(T - t)) / (1 - gamma): 0 to -550 on transport, 0 to -630 on tool_hang),
    which the observation does not contain; the source's 512-256 critic is tuned for the [0, 1]
    values of the source reward.
    SOURCE_REWARD = False restores the harness reward.
  * Whole iterations only: the loop runs while a full iteration (n_envs x
    100 chunks) fits in the remaining budget, as the source's loop runs whole iterations only
    (finetune_online_rl.py: while iteration * data_collection_steps * num_envs < total_timesteps).
    A final partial iteration (e.g. 2010 chunks, 536 steps per env on transport) would end no
    episode, so with the sparse source reward its minibatch-normalised advantages would be critic
    noise, applied for 10 epochs to the policy that is then scored as final. The <= 1 iteration left
    over (1-2.4 % of the budget) is therefore not used.
"""
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from policy_menu import HeadMLP

_COMMON = dict(n_envs=30, chunks_per_env=100, n_samples=8, update_epochs=10, num_minibatches=8,
               actor_lr=1e-5, critic_lr=1e-4, actor_betas=(0.9, 0.99), adam_eps=1e-5, weight_decay=1e-6,
               gae_lambda=0.99, vf_coef=1.0, train_only_value_iters=1, spo_clip=0.01)
_SQUARE = dict(_COMMON, clip=0.01, max_grad_norm=25.0, use_huber=True, huber_delta=1.0,
               group_size=1, clamp_logratio=None, clamp_old_cfm=None)
_THREADING = dict(_COMMON, clip=0.01, max_grad_norm=1.0, use_huber=True, huber_delta=0.1,
                  group_size=1, clamp_logratio=5.0, clamp_old_cfm=4.0)
CONFIGS = {
    "square": dict(_SQUARE, discount=0.995, elbo_beta=0.01),   # beta: validation sweep {0.01, 0.05, 0.2, 0.5}
    "tool_hang": dict(_SQUARE, discount=0.999, elbo_beta=0.05),
    "transport": dict(_THREADING, discount=0.999, actor_lr=3e-6, elbo_beta=0.05),   # validation sweeps (lr, beta)
    "hopper": dict(_SQUARE, discount=0.99),
    "walker2d": dict(_SQUARE, discount=0.99),
}
TRUST_REGION = "ppo"            # "ppo" (paper, manipulation fine-tuning) | "aspo"
ELBO_BETA = 0.05                # DiPOD on-policy ELBO regulariser weight (paper, language: 0.05); per-setting
                                # value in CONFIGS[setting]["elbo_beta"] (validation sweep)
CLIP_INTERMEDIATE = False        # this method's own sampler clips only the final action (no intermediate
                                 # clipping of Euler states); passed to api.sample / api.deploy
ZERO_SAMPLING_DEPLOY = False
SOURCE_REWARD = True             # sparse 1[success] reward of the source (see the docstring); False = harness -1 / +5
TAG = "dipod"

# per-setting deploy decoder, picked on validation states (decoder study); absent = own sampler
DECODER = {"square": dict(clip_intermediate=True), "tool_hang": dict(clip_intermediate=True), "transport": {}, "hopper": dict(clip_intermediate=True), "walker2d": dict(clip_intermediate=True)}


def _dec(api, **kw):
    """Deploy kwargs: the arm's own sampler options, overridden by the setting's chosen decoder (DECODER)."""
    return {**kw, **DECODER.get(api.setting_name, {})}


class Critic(nn.Module):
    """finetune_online_rl.Critic: Linear(512) ReLU Linear(256) ReLU Linear(1)."""

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(512)(x))
        x = nn.relu(nn.Dense(256)(x))
        return nn.Dense(1)(x)[..., 0]


def zero_noise_head(obs_dim, D):
    """A noise head whose output is identically 0: deploys zero-sampling (x0 = 0)."""
    m = HeadMLP((8,), D, "gelu", False)
    p = m.init(jax.random.PRNGKey(0), jnp.zeros((1, obs_dim)))["params"]
    p = jax.tree_util.tree_map(jnp.zeros_like, p)
    return {"hidden": [8], "act": "gelu", "layer_norm": False, "bound": 1.0, "params": p}


def clamp_ste(x, lo=None, hi=None):
    return x + jax.lax.stop_gradient(jnp.clip(x, lo, hi) - x)


def collect(env, obs, sample_fn, params, rng, n_chunks, n_envs, H, A, remaining, ep, sparse=False):
    """Run up to n_chunks policy calls in every env. Returns per-(chunk, env, position) arrays."""
    obs_dim = obs.shape[1]
    P = np.zeros((n_chunks, n_envs, H, obs_dim), np.float32)
    R = np.zeros((n_chunks, n_envs, H), np.float32)
    DONE = np.zeros((n_chunks, n_envs, H), bool)
    VALID = np.zeros((n_chunks, n_envs, H), bool)
    ACT, EXTRA = [], []
    c = 0
    for c in range(n_chunks):
        if remaining < n_envs * H:
            break
        rng, k = jax.random.split(rng)
        a_flat, extra = sample_fn(params, jnp.asarray(obs), k)
        ACT.append(np.asarray(a_flat))
        EXTRA.append(extra)
        a = np.asarray(a_flat).reshape(n_envs, H, A)
        active = np.ones(n_envs, bool)
        for h in range(H):
            P[c, :, h] = obs
            VALID[c, :, h] = active
            obs, r, te, tr, info = env.step(np.where(active[:, None], a[:, h], 0.0), active=active)
            if sparse:                       # the source's reward: 1 on the success step, else 0
                r = info["success"].astype(np.float32)
            d = info["done"] & active
            R[c, :, h] = np.where(active, r, 0.0)
            DONE[c, :, h] = d
            ep["ret"] += np.where(active, r, 0.0)
            for i in np.nonzero(d)[0]:
                ep["rets"].append(float(ep["ret"][i]))
                ep["succ"].append(float(info["success"][i]))
                ep["ret"][i] = 0.0
            remaining = info["remaining"]
            active = active & ~d
            if not active.any():
                break
    else:
        c = n_chunks
    n = c
    return obs, rng, remaining, P[:n], R[:n], DONE[:n], VALID[:n], ACT, EXTRA


def gae(V, Vlast, R, DONE, VALID, gamma, lam):
    """GAE per env over the executed steps (flattened (chunk, position) order); truncation = done."""
    n, E, H = R.shape
    r, d, m, v = (x.transpose(1, 0, 2).reshape(E, n * H) for x in (R, DONE, VALID, V))
    adv = np.zeros_like(r)
    last = np.zeros(E, np.float32)
    nextv = Vlast.astype(np.float32).copy()
    for t in reversed(range(n * H)):
        nt = 1.0 - d[:, t]
        delta = r[:, t] + gamma * nextv * nt - v[:, t]
        a_t = delta + gamma * lam * nt * last
        adv[:, t] = np.where(m[:, t], a_t, 0.0)
        last = np.where(m[:, t], a_t, last)
        nextv = np.where(m[:, t], v[:, t], nextv)
    adv = adv.reshape(E, n, H).transpose(1, 0, 2)
    return adv, adv + V


def run(api):
    s = api.spec
    cfg = CONFIGS[api.setting_name]
    sparse = SOURCE_REWARD and s["metric"] == "success"   # Robomimic settings (sparse success)
    H, A, D, obs_dim = s["chunk"], s["act_dim"], api.D, s["obs_dim"]
    n_envs, n_chunks, NS = cfg["n_envs"], cfg["chunks_per_env"], cfg["n_samples"]
    G = NS if cfg["group_size"] == -1 else cfg["group_size"]
    reset_every = n_chunks * H >= s["horizon"]
    rng = jax.random.PRNGKey(api.seed)
    np_rng = np.random.default_rng(api.seed)
    flow = api.base_flow()
    critic = Critic()
    rng, kc = jax.random.split(rng)
    cp = critic.init(kc, jnp.zeros((1, obs_dim)))["params"]
    a_tx = optax.chain(optax.clip_by_global_norm(cfg["max_grad_norm"]),
                       optax.adamw(cfg["actor_lr"], *cfg["actor_betas"], eps=cfg["adam_eps"],
                                   weight_decay=cfg["weight_decay"]))
    c_tx = optax.chain(optax.clip_by_global_norm(cfg["max_grad_norm"]),
                       optax.adamw(cfg["critic_lr"], eps=cfg["adam_eps"], weight_decay=cfg["weight_decay"]))
    a_opt, c_opt = a_tx.init(flow), c_tx.init(cp)
    head = zero_noise_head(obs_dim, D) if ZERO_SAMPLING_DEPLOY else None

    def deploy(p):
        api.deploy(p, noise_head=head, **_dec(api, clip_intermediate=CLIP_INTERMEDIATE))

    @jax.jit
    def sample(p, obs, key):
        return api.sample(p, obs, key, clip_intermediate=CLIP_INTERMEDIATE), None

    def sq_err(d):
        if cfg["use_huber"]:
            dl = cfg["huber_delta"]
            return jnp.where(jnp.abs(d) <= dl, d ** 2, 2 * dl * jnp.abs(d) - dl ** 2)
        return d ** 2

    def cfm_pos(p, obs, act, t, eps):
        """Per-sample, per-chunk-position CFM loss (mean over action dims): (B, NS, H)."""
        B = obs.shape[0]
        o = jnp.broadcast_to(obs[:, None], (B, NS, obs_dim)).reshape(B * NS, obs_dim)
        x1 = act[:, None]
        xt = (1.0 - t) * eps + t * x1
        v = api.velocity(p, o, xt.reshape(B * NS, D), t.reshape(B * NS, 1)).reshape(B, NS, D)
        return sq_err(v - (x1 - eps)).reshape(B, NS, H, A).mean(-1)

    cfm_pos_jit = jax.jit(cfm_pos)
    values = jax.jit(lambda cp, o: critic.apply({"params": cp}, o))

    def loss_fn(ap, cp, mb, train_actor):
        obs0, act, t, eps, old_pos, valid, adv0, ret, pobs = mb
        B = obs0.shape[0]
        v = critic.apply({"params": cp}, pobs.reshape(B * H, obs_dim)).reshape(B, H)
        vl = 0.5 * jnp.sum(valid * (v - ret) ** 2) / jnp.maximum(valid.sum(), 1.0)
        if not train_actor:
            return cfg["vf_coef"] * vl, (vl, 0.0, 1.0, 0.0, 0.0)
        cur_pos = cfm_pos(ap, obs0, act, t, eps)
        old = old_pos if cfg["clamp_old_cfm"] is None else jnp.minimum(old_pos, cfg["clamp_old_cfm"])
        old = jnp.sum(old * valid[:, None, :], -1).reshape(B, NS // G, G).mean(-1)
        cur = jnp.sum(cur_pos * valid[:, None, :], -1).reshape(B, NS // G, G).mean(-1)
        logratio = old - cur
        if cfg["clamp_logratio"] is not None:
            logratio = clamp_ste(logratio, -cfg["clamp_logratio"], cfg["clamp_logratio"])
        ratio = jnp.exp(logratio)
        a = (adv0 - adv0.mean()) / (adv0.std(ddof=1) + 1e-8)
        a = a[:, None]
        ppo = jnp.maximum(-a * ratio, -a * jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]))
        if TRUST_REGION == "aspo":
            spo = -(a * ratio - jnp.abs(a) / (2.0 * cfg["spo_clip"]) * (ratio - 1.0) ** 2)
            pg = jnp.where(jnp.broadcast_to(a > 0, ratio.shape), ppo, spo).mean()
        else:
            pg = ppo.mean()
        pol = pg + cfg.get("elbo_beta", ELBO_BETA) * cur.mean()        # DiPOD: -beta * ELBO, ELBO = -CFM loss
        clipfrac = jnp.mean(jnp.abs(ratio - 1.0) > cfg["clip"])
        return pol + cfg["vf_coef"] * vl, (vl, pg, ratio.mean(), clipfrac, cur.mean())

    def make_update(train_actor):
        @jax.jit
        def update(ap, cp, a_opt, c_opt, mb):
            (_, aux), (ga, gc) = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(ap, cp, mb, train_actor)
            cu, c_opt = c_tx.update(gc, c_opt, cp)
            cp = optax.apply_updates(cp, cu)
            if train_actor:
                au, a_opt = a_tx.update(ga, a_opt, ap)
                ap = optax.apply_updates(ap, au)
            return ap, cp, a_opt, c_opt, aux
        return update

    updates = {True: make_update(True), False: make_update(False)}

    env = api.make_vec_env(n_envs)
    obs = env.reset()
    ep = {"ret": np.zeros(n_envs), "rets": [], "succ": []}
    remaining = api.remaining
    deploy(flow)
    itr, t_itr = 0, 0.0
    while remaining >= n_envs * n_chunks * H:          # whole iterations only (see the docstring)
        if itr > 0 and api.time_left() < 1.5 * t_itr + 60:
            print(f"[{TAG}] stopping: {api.time_left():.0f}s left", flush=True)
            break
        t0 = time.time()
        itr += 1
        if reset_every and itr > 1:
            obs = env.reset()
            ep["ret"][:] = 0.0
        ep["rets"], ep["succ"] = [], []
        obs, rng, remaining, P, R, DONE, VALID, ACT, _ = collect(
            env, obs, sample, flow, rng, n_chunks, n_envs, H, A, remaining, ep, sparse=sparse)
        n = R.shape[0]
        if n == 0:
            break
        V = np.asarray(values(cp, jnp.asarray(P.reshape(-1, obs_dim)))).reshape(n, n_envs, H)
        Vlast = np.asarray(values(cp, jnp.asarray(obs)))
        ADV, RET = gae(V, Vlast, R, DONE.astype(np.float32), VALID, cfg["discount"], cfg["gae_lambda"])
        N = n * n_envs
        obs0 = P[:, :, 0].reshape(N, obs_dim)
        act = np.stack(ACT).reshape(N, D)
        valid = VALID.reshape(N, H).astype(np.float32)
        rng, kt, ke = jax.random.split(rng, 3)
        t_s = np.asarray(jax.random.uniform(kt, (N, NS, 1)))
        eps_s = np.asarray(jax.random.normal(ke, (N, NS, D)))
        old_pos = np.concatenate([np.asarray(cfm_pos_jit(flow, jnp.asarray(obs0[i:i + 1024]), jnp.asarray(act[i:i + 1024]),
                                                         jnp.asarray(t_s[i:i + 1024]), jnp.asarray(eps_s[i:i + 1024])))
                                  for i in range(0, N, 1024)])
        data = (obs0, act, t_s, eps_s, old_pos, valid, ADV[:, :, 0].reshape(N),
                RET.reshape(N, H), P.reshape(N, H, obs_dim))
        mbs = max(N // cfg["num_minibatches"], 2)
        train_actor = itr > cfg["train_only_value_iters"]
        aux = None
        for _ in range(cfg["update_epochs"]):
            perm = np_rng.permutation(N)
            for b in range(0, N - mbs + 1, mbs):
                i = perm[b:b + mbs]
                mb = tuple(jnp.asarray(x[i]) for x in data)
                flow, cp, a_opt, c_opt, aux = updates[train_actor](flow, cp, a_opt, c_opt, mb)
        deploy(flow)
        t_itr = time.time() - t0
        vl, pg, rm, cf, cm = (float(x) for x in aux)
        sr = np.mean(ep["succ"]) if ep["succ"] else float("nan")
        er = np.mean(ep["rets"]) if ep["rets"] else float("nan")
        print(f"[{TAG}] itr {itr} remaining {remaining} chunks {N} episodes {len(ep['rets'])} "
              f"succ {sr:.3f} ret {er:.1f} vloss {vl:.3g} pg {pg:.3g} ratio {rm:.4f} clipfrac {cf:.3f} "
              f"cfm {cm:.4f} {t_itr:.0f}s", flush=True)
    deploy(flow)
