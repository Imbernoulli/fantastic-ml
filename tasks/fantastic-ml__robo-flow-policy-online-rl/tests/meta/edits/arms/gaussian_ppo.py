"""Gaussian PPO -- the "Gaussian" baseline of DPPO (Ren et al., "Diffusion Policy Policy Optimization", ICLR 2025,
arXiv 2409.00588): a BC-pretrained Gaussian MLP policy fine-tuned with PPO. Ported to JAX from the DPPO codebase
(irom-princeton/dppo, as vendored in ReinFlow/ReinFlow@e722e151):
  model/common/mlp_gaussian.Gaussian_MLP (residual Mish MLP mean with tanh output, learned per-dimension log-variance
      initialised at fixed_std and clamped to [std_min, std_max]), model/common/mlp.ResidualMLP,
  model/common/gaussian.GaussianModel (Normal(mean, std) sampling clamped to mean +- randn_clip_value * std),
  model/rl/gaussian_vpg.VPG_Gaussian.get_logprobs (log-prob averaged over the chunk dimensions),
  model/rl/gaussian_ppo.PPO_Gaussian.loss (log-probs clamped to [-5, 2], clipped ratio, advantages normalised per
      minibatch, value loss 0.5 * MSE), model/common/critic.CriticObs (residual Mish [256, 256, 256]),
  agent/finetune/dppo/train_ppo_gaussian_agent.py + train_ppo_agent.py (n_envs x n_steps chunk rollouts with envs
      reset at every iteration, running reward scaling, GAE, n_critic_warmup_itr, update epochs over shuffled
      minibatches of batch_size with the last partial one skipped, target_kl early stop, AdamW).
Hyper-parameters per setting are the authors' configs cfg/robomimic/finetune/{square,transport}/ft_ppo_gaussian_mlp.yaml
(n_envs 50, n_steps 400, gamma 0.999, actor lr 1e-4 / critic lr 1e-3 constant, critic warm-up 2 iterations,
gae_lambda 0.95, batch 10000, update_epochs 10 (square) / 5 (transport), vf_coef 0.5, target_kl 1, clip 0.01,
randn_clip 3, fixed_std 0.1 learned, std in [0.01, 0.2]). tool_hang has no DPPO config and uses transport's
(the state-input long-horizon config, as this task's ReinFlow arm does).
Start policy: the setting's shipped Gaussian checkpoint (api.base_gaussian()), BC-pretrained with DPPO's
cfg/robomimic/pretrain/<task>/pre_gaussian_mlp.yaml recipe (Gaussian_MLP [1024, 1024, 1024], residual, fixed std
0.1, 3000 epochs, AdamW 1e-4 cosine-warmup, batch 256, observation / action min-max normalisation) on the same
robomimic demonstrations the shipped flow was trained on (square-mh, tool_hang-ph, transport-mh; tool_hang with the
transport recipe). The fine-tuning std starts at 0.1 (the checkpoint has no learned std, as DPPO's).
Deployed policy: the fine-tuned Gaussian at its mean (DPPO evaluates with deterministic=True), the menu's
"gaussian_mlp" entry.
Deviations (harness-driven): the harness meters every env step, so DPPO's evaluation iterations (every val_freq)
are not run (the trusted evaluator scores the deployments); the update is fed the source's sparse reward (1 on the
success step, as robosuite returns it, see arms/fpo_pp.py), and episodes end on success / at the setting's horizon
as for every arm; whole iterations only (the loop runs while a full iteration fits in the remaining budget).
"""
import math
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from flow_nets import GaussianMLPMean, mish

_SQUARE = dict(n_envs=50, n_steps=400, gamma=0.999, actor_lr=1e-4, critic_lr=1e-3, critic_warmup_itr=2,
               gae_lambda=0.95, batch_size=10000, update_epochs=10, vf_coef=0.5, target_kl=1.0, ent_coef=0.0,
               clip=0.01, randn_clip=3.0, fixed_std=0.1, std_min=0.01, std_max=0.2, critic_dims=(256, 256, 256),
               max_grad_norm=None)
_TRANSPORT = dict(_SQUARE, update_epochs=5)
CONFIGS = {"square": _SQUARE, "tool_hang": _TRANSPORT, "transport": _TRANSPORT, "hopper": _SQUARE, "walker2d": _SQUARE}
SOURCE_REWARD = True             # sparse 1[success] reward of the source; False = harness -1 / +5


class ResidualCritic(nn.Module):
    """model/common/critic.CriticObs with residual_style=True (Mish)."""
    dims: tuple

    @nn.compact
    def __call__(self, s):
        h = nn.Dense(self.dims[0])(s)
        for _ in range((len(self.dims) + 2 - 3) // 2):
            r = h
            h = nn.Dense(self.dims[0])(mish(h))
            h = nn.Dense(self.dims[0])(mish(h))
            h = h + r
        return nn.Dense(1)(h)[..., 0]


class RunningRewardScaler:
    """util/reward_scaling.RunningRewardScaler (running std of the discounted return; rewards divided by it)."""

    def __init__(self, n, gamma, cliprew=10.0):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4
        self.ret, self.gamma, self.clip = np.zeros(n), gamma, cliprew

    def __call__(self, reward, first):           # reward/first: (n_envs, T)
        rets = np.zeros_like(reward)
        prev = self.ret
        for t in range(reward.shape[1]):
            prev = rets[:, t] = reward[:, t] + (1 - first[:, t]) * self.gamma * prev
        self.ret = rets[:, -1]
        x = rets.reshape(-1)
        bm, bv, bc = x.mean(), x.var(), x.size
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot
        return np.clip(reward / np.sqrt(self.var + 1e-8), -self.clip, self.clip)


def run(api):
    s = api.spec
    cfg = CONFIGS[api.setting_name]
    H, A, D, obs_dim = s["chunk"], s["act_dim"], api.D, s["obs_dim"]
    g = api.base_gaussian()
    assert g is not None and g["horizon"] == H, "this setting ships no Gaussian checkpoint for its chunk"
    meta = {k: g[k] for k in ("mlp_dims", "act", "obs_min", "obs_max", "act_min", "act_max")}
    o_min, o_max = jnp.asarray(g["obs_min"]), jnp.asarray(g["obs_max"])
    a_lo, a_hi = jnp.tile(jnp.asarray(g["act_min"]), H), jnp.tile(jnp.asarray(g["act_max"]), H)
    net = GaussianMLPMean(tuple(g["mlp_dims"]), D, g["act"])
    critic = ResidualCritic(cfg["critic_dims"])
    rng = jax.random.PRNGKey(api.seed)
    rng, kc = jax.random.split(rng)
    ap = {"mean": g["params"], "logvar": jnp.full((A,), math.log(cfg["fixed_std"] ** 2), jnp.float32)}
    cp = critic.init(kc, jnp.zeros((1, obs_dim)))
    lv_lo, lv_hi = math.log(cfg["std_min"] ** 2), math.log(cfg["std_max"] ** 2)
    gclip = [optax.clip_by_global_norm(cfg["max_grad_norm"])] if cfg["max_grad_norm"] else []
    a_tx = optax.chain(*gclip, optax.adamw(cfg["actor_lr"], eps=1e-8, weight_decay=0.0))
    c_tx = optax.adamw(cfg["critic_lr"], eps=1e-8, weight_decay=0.0)
    a_opt, c_opt = a_tx.init(ap), c_tx.init(cp)

    def norm_obs(o):
        return 2.0 * (o - o_min) / (o_max - o_min + 1e-6) - 1.0

    def dist(p, on):
        mean = net.apply({"params": p["mean"]}, on)
        std = jnp.tile(jnp.exp(0.5 * jnp.clip(p["logvar"], lv_lo, lv_hi)), H)[None]
        return mean, jnp.broadcast_to(std, mean.shape)

    def logprob(p, on, a):
        mean, std = dist(p, on)
        lp = jax.scipy.stats.norm.logpdf(a, mean, std).mean(-1)
        ent = (0.5 + 0.5 * jnp.log(2 * jnp.pi) + jnp.log(std)).mean()
        return lp, ent

    @jax.jit
    def act(p, cp, obs, key):
        on = norm_obs(obs)
        mean, std = dist(p, on)
        a = mean + std * jax.random.normal(key, mean.shape)
        a = jnp.clip(a, mean - cfg["randn_clip"] * std, mean + cfg["randn_clip"] * std)
        lp = jax.scipy.stats.norm.logpdf(a, mean, std).mean(-1)
        env_a = jnp.clip((a + 1.0) / 2.0 * (a_hi - a_lo) + a_lo, -1.0, 1.0)   # unnormalize_action
        return a, env_a, lp, critic.apply(cp, on)

    @jax.jit
    def update(ap, cp, a_opt, c_opt, mb, train_actor):
        on, a, ret, adv, olp = mb

        def loss_fn(ap, cp):
            nlp, ent = logprob(ap, on, a)
            nlp, o = jnp.clip(nlp, -5.0, 2.0), jnp.clip(olp, -5.0, 2.0)
            lr = nlp - o
            ratio = jnp.exp(lr)
            nadv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg = jnp.maximum(-nadv * ratio, -nadv * jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"])).mean()
            vl = 0.5 * jnp.mean((critic.apply(cp, on) - ret) ** 2)
            loss = pg - cfg["ent_coef"] * ent + cfg["vf_coef"] * vl
            return loss, (pg, vl, jnp.nanmean((ratio - 1) - lr))

        (_, aux), (ga, gc) = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(ap, cp)
        cu, c_opt = c_tx.update(gc, c_opt, cp)
        cp = optax.apply_updates(cp, cu)
        au, a_opt_n = a_tx.update(ga, a_opt, ap)
        ap_n = optax.apply_updates(ap, au)
        ap = jax.tree_util.tree_map(lambda n, o: jnp.where(train_actor, n, o), ap_n, ap)
        a_opt = jax.tree_util.tree_map(lambda n, o: jnp.where(train_actor, n, o), a_opt_n, a_opt)
        return ap, cp, a_opt, c_opt, aux

    vfn = jax.jit(lambda cp, o: critic.apply(cp, norm_obs(o)))
    n_envs, n_steps = cfg["n_envs"], cfg["n_steps"]
    env = api.make_vec_env(n_envs)
    scaler = RunningRewardScaler(n_envs, cfg["gamma"])
    sparse = SOURCE_REWARD and s["metric"] == "success"

    def deploy(p):
        api.deploy(p["mean"], sampler="gaussian_mlp", gaussian=meta)

    deploy(ap)
    itr = 0
    while api.remaining >= n_envs * n_steps * H:      # whole iterations only
        t0 = time.time()
        obs = env.reset()                             # reset_at_iteration: True (resets are free)
        first = np.ones(n_envs)
        O, AC, R, TERM, FIRST, V, LP = [], [], [], [], [], [], []
        n_succ = n_eps = 0
        for step in range(n_steps):
            rng, k = jax.random.split(rng)
            a, env_a, lp, v = act(ap, cp, jnp.asarray(obs), k)
            env_a = np.asarray(env_a).reshape(n_envs, H, A)
            rew = np.zeros(n_envs)
            term = np.zeros(n_envs, bool)
            done = np.zeros(n_envs, bool)
            o0 = obs
            for h in range(H):                         # MultiStep: run the chunk, sum rewards
                obs2, r, te, tr, info = env.step(np.where(done[:, None], 0.0, env_a[:, h]), active=~done)
                if sparse:
                    r = info["success"].astype(np.float64)
                rew += np.where(done, 0.0, r)
                n_succ += int(np.sum(info["success"] & ~done))
                n_eps += int(np.sum(info["done"] & ~done))
                term |= (~done) & te
                done |= info["done"]
                obs = obs2
                if done.all():
                    break
            O.append(o0); AC.append(np.asarray(a)); R.append(rew); TERM.append(term)
            FIRST.append(first.copy()); V.append(np.asarray(v)); LP.append(np.asarray(lp))
            first = done.astype(np.float64)
        T = len(O)
        R, TERM, FIRST, V = np.array(R), np.array(TERM, np.float64), np.array(FIRST), np.array(V)
        Rs = scaler(R.T, FIRST.T).T
        nextv_last = np.asarray(vfn(cp, jnp.asarray(obs)))
        adv = np.zeros_like(Rs)
        last = 0.0
        for t in reversed(range(T)):
            nv = nextv_last if t == T - 1 else V[t + 1]
            # cut only at termination (success); a horizon truncation bootstraps from the next episode's first
            # value, as DPPO does (train_ppo_gaussian_agent.py L253 nonterminal = 1 - terminated; MultiStep
            # resets within the step and its final_obs is not read by the PPO trainer)
            nt = 1.0 - TERM[t]
            delta = Rs[t] + cfg["gamma"] * nv * nt - V[t]
            adv[t] = last = delta + cfg["gamma"] * cfg["gae_lambda"] * nt * last
        ret = adv + V
        N = T * n_envs
        Of = np.asarray(norm_obs(jnp.asarray(np.array(O).reshape(N, obs_dim))))
        ACf = np.array(AC).reshape(N, D)
        RETf, ADVf, LPf = ret.reshape(-1), adv.reshape(-1), np.array(LP).reshape(-1)
        train_actor = jnp.asarray(itr >= cfg["critic_warmup_itr"])
        nb = max(1, N // cfg["batch_size"])
        kl, n_opt = 0.0, 0
        for ep in range(cfg["update_epochs"]):
            perm = np.random.default_rng(api.seed * 7919 + itr * 31 + ep).permutation(N)
            stop = False
            for b in range(nb):
                i = perm[b * cfg["batch_size"]:(b + 1) * cfg["batch_size"]]
                mb = tuple(jnp.asarray(x[i]) for x in (Of, ACf, RETf, ADVf, LPf))
                ap, cp, a_opt, c_opt, aux = update(ap, cp, a_opt, c_opt, mb, train_actor)
                n_opt += 1
                kl = float(aux[2])
                if cfg["target_kl"] is not None and kl > cfg["target_kl"]:
                    stop = True
                    break
            if stop:
                break
        itr += 1
        deploy(ap)
        std = float(np.exp(0.5 * np.clip(np.asarray(ap["logvar"]), lv_lo, lv_hi)).mean())
        print(f"[gaussian_ppo] itr {itr} used {api.used} episodes {n_eps} succ {n_succ} opt_steps {n_opt} "
              f"actor {int(bool(train_actor))} kl {kl:.2e} std {std:.3f} {time.time() - t0:.0f}s", flush=True)
