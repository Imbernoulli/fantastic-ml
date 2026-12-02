"""DPPO with fixed noise injection on a flow policy (Ren et al., "Diffusion Policy Policy
Optimization", ICLR 2025, as instantiated for flow-matching policies by the FPO++ authors), ported to
JAX from amazon-far/fpo-control@8f460e44, the "DPPO - Fixed Noise" baseline of the FPO++ paper
(arXiv 2602.02481, Fig. 5):
  manipulation_experiments/finetune_online_rl.py  (FlowPPOConfig, Critic, calculate_advantage, the
      rollout / chunk bookkeeping / cfm_value_invalid mask, the loss_mode="dppo" update: per-denoising-
      step log-likelihood summed over the valid chunk positions and divided by dppo_norm_factor * horizon,
      one PPO ratio per denoising step against the chunk's first-step advantage, AdamW + per-network
      grad-norm clipping, n_iterations_train_only_value)
  manipulation_experiments/src/flow_model.py      (predict_action_chunk with sde_sampling: Euler step
      x <- x + v dt + sde_sigma * xi at every one of the K steps; forward_dppo / get_sde_sigma with
      learn_sde_sigma=False: a fixed sigma per step, Gaussian log-likelihood of the realised noise,
      zero entropy)
The denoising-MDP indexing follows the original FPO code's DPPO mode, akanazawa/fpo@418c2554
playground/src/flow_policy/fpo.py (sample_action with loss_mode="denoising_mdp" stores the START state
of every Euler step plus the final sample; _compute_denoising_log_likelihood scores transition k as
N(x_{k+1}; x_k + v(x_k, t_k) dt, sigma^2 I)). fpo-control's forward_dppo instead scores the stored
POST-step states against the next state with the time of the previous step (the initial noise x_0 is
never stored and the last transition compares x_K with itself); that off-by-one is not reproduced.
Hyper-parameters: manipulation_experiments/fpo_experiments_summary.md section 1.4 (loss_mode=dppo, fixed
sde_sigma) plus the FlowPPOConfig defaults the runs did not override (actor lr 1e-5, critic lr 1e-4,
AdamW betas (0.9, 0.99) / eps 1e-5 / wd 1e-6, 10 epochs, 8 minibatches, vf_coef 1, constant LR,
dppo_norm_factor 1, average_logprob_over_denoising_steps False, entropy term only for learned sigma).
  square    : the "Square" column (sde_sigma 0.3, clip 0.01, grad-norm 25, discount 0.995)
  tool_hang : the "Square" column (the authors' single-arm Robomimic task); discount = the setting's 0.999;
              sde_sigma by a validation-seed sweep (1 seed per value, AUC on validation initial states):
              {0.05, 0.1, 0.2, 0.3} -> 0.05
  transport : the "Threading" column (bimanual DexMimicGen task: sde_sigma 0.24, clip 0.02,
              grad-norm 5, discount 0.999); sde_sigma by the same sweep: {0.05, 0.1, 0.2, 0.48} -> 0.2
  hopper    : the "Square" column with the setting's discount 0.99
  walker2d  : the "Square" column with the setting's discount 0.99
Rollouts sample from the stochastic chain (sde_sampling=True), executing clip(x_K, -1, 1); the
deployed policy is the fine-tuned drift under the setting's deterministic K-step Euler sampler from
x0 ~ N(0, I), as in fpo-control's evaluation (sde_sampling=False). fpo-control evaluates both zero- and
random-sampling; zero-sampling is available via ZERO_SAMPLING_DEPLOY but off by default.

Deviations from the reference (all deliberate):
  * Units: fpo-control's flow lives in mean-std-normalised action space (FlowMatchingConfig
    normalization_mapping ACTION: MEAN_STD), so sde_sigma is in units of the dataset's per-dimension
    action std; this setting's flow lives in the raw [-1, 1] action space and no dataset is available.
    The noise is therefore sigma_d = sde_sigma * s_d, with s_d the per-dimension std of the BASE
    policy's own actions (its ODE samples, the BC estimate of the dataset std): first estimated on the
    initial observations (32 x0 draws each) for the first, critic-only iteration, then re-estimated on
    the states of that iteration's SUCCESSFUL episodes (the base policy's reproduction of the
    demonstration state distribution; all visited states if fewer than 64, and on hopper / walker2d, whose dense
    reward has no success event) and frozen.
    Why successful episodes only: on tool_hang failed episodes run to the 1000-step limit, so many
    of their states are off-demonstration failure states where the BC policy's actions spread
    widely, and an estimate over all states would overstate the dataset's action std several-fold;
    on the successful episodes' states the base policy's action spread stays close to the
    dataset's.
  * Denoising-MDP indexing fixed as described above.
  * Sampler: fpo-control's flow sampler clips only the final action, so this arm trains and deploys
    without intermediate clipping on every setting (CLIP_INTERMEDIATE = False, passed to api.sample /
    api.deploy); the chain's Gaussian mean is clipped only if that flag is set.
  * Base policy / sampler: the setting's pretrained state-based flow (OGPO MLP, K = 10, chunk 4/8/8;
    ReinFlow 1-ReFlow MLP for hopper / walker2d, K = 4, chunk 4) instead of their image-based U-Net/MLP with
    16-step chunks; vision-encoder freezing and input normalisation do not apply; the horizon
    normaliser is the setting's chunk length. The critic (512-256-1 ReLU) reads the raw state with
    flax default initialisation.
  * Batch geometry kept (30 envs x 100 policy calls per iteration = 3000 chunks, 8 minibatches,
    10 epochs); only the total number of env steps is the setting's budget (their runs: 5-8M).
    Envs are reset at every iteration only when 100 chunks cover the episode horizon (square,
    transport); otherwise (tool_hang, hopper, walker2d) episodes continue across iterations.
  * An env whose episode ends mid-chunk idles (active mask, no budget spent) until the chunk ends;
    GAE runs per env over the executed steps; their chunk-boundary next_done reset is not reproduced.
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

_COMMON = dict(n_envs=30, chunks_per_env=100, update_epochs=10, num_minibatches=8,
               actor_lr=1e-5, critic_lr=1e-4, actor_betas=(0.9, 0.99), adam_eps=1e-5, weight_decay=1e-6,
               gae_lambda=0.99, vf_coef=1.0, train_only_value_iters=1, dppo_norm_factor=1.0)
_SQUARE = dict(_COMMON, sde_sigma=0.3, clip=0.01, max_grad_norm=25.0)
_THREADING = dict(_COMMON, sde_sigma=0.24, clip=0.02, max_grad_norm=5.0)
CONFIGS = {
    "square": dict(_SQUARE, discount=0.995),
    "tool_hang": dict(_SQUARE, discount=0.999, sde_sigma=0.05),   # validation sweep (validation seeds)
    "transport": dict(_THREADING, discount=0.999, sde_sigma=0.2),   # validation sweep (validation seeds)
    "hopper": dict(_SQUARE, discount=0.99),
    "walker2d": dict(_SQUARE, discount=0.99),
}
CLIP_INTERMEDIATE = False        # this method's own sampler clips only the final action (no intermediate
                                 # clipping of Euler states); passed to api.sample / api.deploy
ZERO_SAMPLING_DEPLOY = False
SOURCE_REWARD = True             # sparse 1[success] reward of the source (see the docstring); False = harness -1 / +5
TAG = "dppo_fixed_noise"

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


def success_episode_mask(R, DONE, VALID):
    """(n, E, H) mask of the steps of episodes that END IN SUCCESS within this collection (the
    success step is the only step paid > 0.5: +5 with the harness reward, 1 with the source's;
    the episode then terminates)."""
    n, E, H = R.shape
    r, d, m = (x.transpose(1, 0, 2).reshape(E, n * H) for x in (R, DONE, VALID))
    out = np.zeros_like(m, dtype=bool)
    for e in range(E):
        start = 0
        for t in range(n * H):
            if m[e, t] and d[e, t]:
                if r[e, t] > 0.5:            # the success step pays +5 (harness) or 1 (source reward)
                    out[e, start:t + 1] = m[e, start:t + 1]
                start = t + 1
    return out.reshape(E, n, H).transpose(1, 0, 2)


def run(api):
    s = api.spec
    cfg = CONFIGS[api.setting_name]
    sparse = SOURCE_REWARD and s["metric"] == "success"   # Robomimic settings (sparse success)
    H, A, D, obs_dim, K = s["chunk"], s["act_dim"], api.D, s["obs_dim"], s["K"]
    n_envs, n_chunks = cfg["n_envs"], cfg["chunks_per_env"]
    clip_mid = CLIP_INTERMEDIATE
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
    tgrid = jnp.arange(K, dtype=jnp.float32) / K

    def deploy(p):
        api.deploy(p, noise_head=head, **_dec(api, clip_intermediate=CLIP_INTERMEDIATE))

    def drift(p, obs, x, t):
        mean = x + api.velocity(p, obs, x, t) / K
        return jnp.clip(mean, -1.0, 1.0) if clip_mid else mean

    @jax.jit
    def base_actions(p, obs, key):
        return api.sample(p, obs, key, clip_intermediate=CLIP_INTERMEDIATE)

    def action_std(obs, key, reps):
        """Per-dimension std of the current (base) flow's ODE actions on obs, tiled to the chunk."""
        o = np.repeat(obs, reps, 0)
        a = np.concatenate([np.asarray(base_actions(flow, jnp.asarray(o[i:i + 4096]), jax.random.fold_in(key, i)))
                            for i in range(0, len(o), 4096)])
        sd = np.maximum(a.reshape(-1, A).std(0), 1e-3)
        return jnp.asarray(np.tile(sd, H) * cfg["sde_sigma"], jnp.float32), sd

    @jax.jit
    def sample(p, obs, key, sigma):
        """SDE rollout: x_{k+1} = x_k + v(x_k, t_k)/K + sigma * xi_k; returns clip(x_K) and the chain."""
        B = obs.shape[0]
        k0, kn = jax.random.split(key)
        x = jax.random.normal(k0, (B, D))
        xi = jax.random.normal(kn, (K, B, D))
        chain = [x]
        for i in range(K):
            x = drift(p, obs, x, jnp.full((B, 1), tgrid[i])) + sigma * xi[i]
            chain.append(x)
        return jnp.clip(x, -1.0, 1.0), jnp.stack(chain, 1)

    def step_logp(p, obs, chain, valid, sigma):
        """Per-denoising-step log-likelihood, summed over the valid chunk positions / (norm * H): (B, K)."""
        B = obs.shape[0]
        o = jnp.broadcast_to(obs[:, None], (B, K, obs_dim)).reshape(B * K, obs_dim)
        x = chain[:, :K].reshape(B * K, D)
        t = jnp.broadcast_to(tgrid[None, :, None], (B, K, 1)).reshape(B * K, 1)
        mean = drift(p, o, x, t).reshape(B, K, D)
        lp = jax.scipy.stats.norm.logpdf(chain[:, 1:], mean, sigma).reshape(B, K, H, A).sum(-1)
        return jnp.sum(lp * valid[:, None, :], -1) / (cfg["dppo_norm_factor"] * H)

    step_logp_jit = jax.jit(step_logp)
    values = jax.jit(lambda cp, o: critic.apply({"params": cp}, o))

    def loss_fn(ap, cp, mb, sigma, train_actor):
        obs0, chain, old_lp, valid, adv0, ret, pobs = mb
        B = obs0.shape[0]
        v = critic.apply({"params": cp}, pobs.reshape(B * H, obs_dim)).reshape(B, H)
        vl = 0.5 * jnp.sum(valid * (v - ret) ** 2) / jnp.maximum(valid.sum(), 1.0)
        if not train_actor:
            return cfg["vf_coef"] * vl, (vl, 0.0, 1.0, 0.0)
        ratio = jnp.exp(step_logp(ap, obs0, chain, valid, sigma) - old_lp)   # (B, K)
        a = (adv0 - adv0.mean()) / (adv0.std(ddof=1) + 1e-8)
        a = a[:, None]
        pg = jnp.maximum(-a * ratio, -a * jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"])).mean()
        clipfrac = jnp.mean(jnp.abs(ratio - 1.0) > cfg["clip"])
        return pg + cfg["vf_coef"] * vl, (vl, pg, ratio.mean(), clipfrac)   # fixed sigma: no entropy term

    def make_update(train_actor):
        @jax.jit
        def update(ap, cp, a_opt, c_opt, mb, sigma):
            (_, aux), (ga, gc) = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(ap, cp, mb, sigma,
                                                                                           train_actor)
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
    rng, ks = jax.random.split(rng)
    sigma, sd = action_std(obs, ks, 32)
    print(f"[{TAG}] base action std (initial obs) {np.round(sd, 3).tolist()}", flush=True)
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
        obs, rng, remaining, P, R, DONE, VALID, _, CH = collect(
            env, obs, lambda p, o, k: sample(p, o, k, sigma), flow, rng, n_chunks, n_envs, H, A, remaining, ep,
            sparse=sparse)
        n = R.shape[0]
        if n == 0:
            break
        if itr == 1:                                   # flow still = base: freeze the action-std estimate
            rng, ks, ks2 = jax.random.split(rng, 3)
            _, sd_all = action_std(P.reshape(-1, obs_dim)[VALID.reshape(-1)], ks2, 1)
            sm = (success_episode_mask(R, DONE, VALID).reshape(-1) if s["backend"] == "robomimic"
                  else np.zeros(VALID.size, bool))
            if sm.sum() >= 64:
                sigma, sd = action_std(P.reshape(-1, obs_dim)[sm], ks, 1)
            else:
                sigma, sd = action_std(P.reshape(-1, obs_dim)[VALID.reshape(-1)], ks, 1)
            print(f"[{TAG}] base action std (iteration-1 obs, all {int(VALID.sum())} states) "
                  f"{np.round(sd_all, 3).tolist()}", flush=True)
            print(f"[{TAG}] base action std (iteration-1 successful-episode states, {int(sm.sum())}) "
                  f"{np.round(sd, 3).tolist()}  <- used", flush=True)
        V = np.asarray(values(cp, jnp.asarray(P.reshape(-1, obs_dim)))).reshape(n, n_envs, H)
        Vlast = np.asarray(values(cp, jnp.asarray(obs)))
        ADV, RET = gae(V, Vlast, R, DONE.astype(np.float32), VALID, cfg["discount"], cfg["gae_lambda"])
        N = n * n_envs
        obs0 = P[:, :, 0].reshape(N, obs_dim)
        chain = np.stack([np.asarray(c) for c in CH]).reshape(N, K + 1, D)
        valid = VALID.reshape(N, H).astype(np.float32)
        old_lp = np.concatenate([np.asarray(step_logp_jit(flow, jnp.asarray(obs0[i:i + 1024]),
                                                          jnp.asarray(chain[i:i + 1024]), jnp.asarray(valid[i:i + 1024]),
                                                          sigma))
                                 for i in range(0, N, 1024)])
        data = (obs0, chain, old_lp, valid, ADV[:, :, 0].reshape(N), RET.reshape(N, H), P.reshape(N, H, obs_dim))
        mbs = max(N // cfg["num_minibatches"], 2)
        train_actor = itr > cfg["train_only_value_iters"]
        aux = None
        for _ in range(cfg["update_epochs"]):
            perm = np_rng.permutation(N)
            for b in range(0, N - mbs + 1, mbs):
                i = perm[b:b + mbs]
                mb = tuple(jnp.asarray(x[i]) for x in data)
                flow, cp, a_opt, c_opt, aux = updates[train_actor](flow, cp, a_opt, c_opt, mb, sigma)
        deploy(flow)
        t_itr = time.time() - t0
        vl, pg, rm, cf = (float(x) for x in aux)
        sr = np.mean(ep["succ"]) if ep["succ"] else float("nan")
        er = np.mean(ep["rets"]) if ep["rets"] else float("nan")
        print(f"[{TAG}] itr {itr} remaining {remaining} chunks {N} episodes {len(ep['rets'])} "
              f"succ {sr:.3f} ret {er:.1f} vloss {vl:.3g} pg {pg:.3g} ratio {rm:.4f} clipfrac {cf:.3f} "
              f"{t_itr:.0f}s", flush=True)
    deploy(flow)
