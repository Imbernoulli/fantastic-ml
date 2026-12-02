"""Vanilla FPO (McAllister et al., "Flow Matching Policy Gradients", ICLR 2026), the vanilla-FPO
variant of the FPO++ authors' manipulation fine-tuning code amazon-far/fpo-control@8f460e44, which
"aims to follow the original FPO design as closely as possible" (manipulation_experiments/README.md),
ported to JAX. Objective cross-checked against the original JAX code akanazawa/fpo@418c2554
playground/src/flow_policy/fpo.py (FpoState._compute_cfm_loss, _compute_fpo_loss with
average_losses_before_exp=True: one ratio per action, rho = exp(mean_s L_old - mean_s L_new), PPO clip).
Files/functions ported from fpo-control: manipulation_experiments/finetune_online_rl.py (FlowPPOConfig
defaults, Critic, calculate_advantage, the rollout / chunk bookkeeping / cfm_value_invalid mask, the
loss_mode="fpo" update with cfm_loss_average_group_size=-1, do_chunk_level_ppo, PPO trust region,
AdamW + per-network grad-norm clipping, n_iterations_train_only_value) and src/flow_model.py
(forward_fpo / get_cfm_loss: MSE u-loss on x_t = (1-t) a + t eps, mean over action dims, one t per
(chunk, sample) shared by every chunk position).
Hyper-parameters: manipulation_experiments/fpo_experiments_summary.md section 1.3 (vanilla-FPO runs of
the FPO++ paper's Fig. 5: cfm_loss_average_group_size=-1, cfm_loss_use_huber=False, no clamps, PPO)
plus the FlowPPOConfig defaults the runs did not override (actor lr 1e-5, critic lr 1e-4, AdamW betas
(0.9, 0.99) / eps 1e-5 / wd 1e-6, 10 epochs, 8 minibatches, vf_coef 1, constant LR, 8 MC samples).
  square    : the "Square" column (clip 0.01, grad-norm 25, discount 0.995)
  tool_hang : the "Square" column (the authors' single-arm Robomimic task); discount = the setting's 0.999
  transport : the "Threading" column (bimanual DexMimicGen task: clip 0.01, grad-norm 25, discount 0.999);
              actor lr by a validation-seed sweep (1 seed per value, AUC on validation initial states):
              {5e-7, 1e-6, 3e-6, 1e-5} -> 5e-7
  hopper    : the "Square" column with the setting's discount 0.99
  walker2d  : the "Square" column with the setting's discount 0.99
Method: for every executed action chunk a, n = 8 pairs (t ~ U[0,1], eps ~ N(0, I)) are drawn once at
collection; the CFM losses (summed over the valid chunk positions) are AVERAGED over the 8 pairs before
exponentiation, giving one ratio per chunk, exp(mean L_old - mean L_new), clipped with PPO against the
chunk's first-step GAE advantage (normalised per minibatch).
Deployed policy: the fine-tuned flow under the setting's K-step Euler sampler from x0 ~ N(0, I).
(fpo-control evaluates zero-sampling and random sampling and the paper plots both; zero-sampling is
available via ZERO_SAMPLING_DEPLOY but off by default.)

Deviations from the reference (all deliberate):
  * Original FPO (playground) discretises t on the sampler grid and uses an 'u_but_supervise_as_eps'
    output head and a 4x32 policy; this port follows fpo-control's vanilla FPO (t ~ U[0,1], u-loss),
    which fine-tunes pretrained chunked flow policies like this setting.
  * Base policy / sampler: the setting's pretrained state-based flow (OGPO MLP, K = 10, chunk 4/8/8;
    ReinFlow 1-ReFlow MLP for hopper / walker2d, K = 4 with intermediate clipping, chunk 4) instead of their
    image-based U-Net/MLP with 16-step chunks; vision-encoder freezing and input normalisation do not
    apply. The critic (512-256-1 ReLU) reads the raw state observation instead of the encoder output,
    with flax default initialisation. CFM targets use this repo's convention x_t = (1-t) eps + t a,
    v* = a - eps (identical loss to theirs under t -> 1 - t).
  * Batch geometry kept (30 envs x 100 policy calls per iteration = 3000 chunks, 8 minibatches,
    10 epochs); only the total number of env steps is the setting's budget (their runs: 5-8M).
    Envs are reset at every iteration (reset_every_iteration=True) only when 100 chunks cover the
    episode horizon (square, transport); otherwise (tool_hang, hopper, walker2d) episodes continue across
    iterations, bootstrapped by the critic, so late-episode states are trained on.
  * An env whose episode ends mid-chunk idles (active mask, no budget spent) until the chunk ends,
    instead of executing a fresh chunk whose data the reference then discards from the actor loss;
    GAE is run per env over the executed steps only. Their chunk-boundary reset of next_done (which
    lets GAE bootstrap across an episode that ends exactly on a chunk boundary) is not reproduced.
  * Minibatches are the N // 8 full slices of each shuffled epoch (<= 7 leftover chunks dropped).
  * Wall-clock guard: the loop stops when less than 1.5 iterations' time is left.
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
_SQUARE = dict(_COMMON, clip=0.01, max_grad_norm=25.0, use_huber=False, huber_delta=1.0,
               group_size=-1, clamp_logratio=None, clamp_old_cfm=None)
_THREADING = dict(_COMMON, clip=0.01, max_grad_norm=25.0, use_huber=False, huber_delta=0.5,
                  group_size=-1, clamp_logratio=None, clamp_old_cfm=None)
CONFIGS = {
    "square": dict(_SQUARE, discount=0.995),
    "tool_hang": dict(_SQUARE, discount=0.999),
    "transport": dict(_THREADING, discount=0.999, actor_lr=5e-7),   # validation sweep (validation seeds)
    "hopper": dict(_SQUARE, discount=0.99),
    "walker2d": dict(_SQUARE, discount=0.99),
}
TRUST_REGION = "ppo"            # vanilla FPO: PPO clipping
ELBO_BETA = 0.0                 # no ELBO regulariser
CLIP_INTERMEDIATE = False        # this method's own sampler clips only the final action (no intermediate
                                 # clipping of Euler states); passed to api.sample / api.deploy
ZERO_SAMPLING_DEPLOY = False
SOURCE_REWARD = True             # sparse 1[success] reward of the source (see the docstring); False = harness -1 / +5
TAG = "fpo"

# per-setting deploy decoder, picked on validation states (decoder study); absent = own sampler
DECODER = {"square": {}, "tool_hang": dict(clip_intermediate=True), "transport": dict(clip_intermediate=True), "hopper": {}, "walker2d": {}}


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
        pol = pg + ELBO_BETA * cur.mean()        # DiPOD: -beta * ELBO, ELBO = -CFM loss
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
