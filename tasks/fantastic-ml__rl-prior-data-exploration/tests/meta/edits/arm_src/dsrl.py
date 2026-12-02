# DSRL-NA -- Wagenmaker, Nakamoto, Zhang, Park, Yagoub, Nagabandi, Gupta & Levine, "Steering Your
# Diffusion Policy with Latent Space Reinforcement Learning" (CoRL 2025, PMLR 305),
# arXiv:2506.15799: a generative behaviour prior trained by behaviour cloning on the reward-free
# prior data, then steered online by reinforcement learning in its latent-noise space (the
# noise-aliased variant, Algorithm 1), without changing the prior's weights.
#
# Ported from ajwagen/dsrl@8d21b9c (train_dsrl.py, utils.py collect_rollouts, cfg/) and its
# Stable-Baselines3 fork ajwagen/stable-baselines3-dsrl@10e5d31 (stable_baselines3/dsrl/dsrl.py,
# the DSRL-NA learner), with the flow behaviour policy of seohongpark/fql@e8cd16e (agents/fql.py
# actor_bc_flow and compute_flow_actions), which the paper uses for every OGBench environment
# (App. C.2). Per update, as dsrl.py: the A-space critic Q^A(s, a) is trained by TD on
# (s, a, r, s') with a' = pi_dp(s', w'), w' ~ pi^W(s') and SAC's entropy term; the noise actor
# pi^W maximises alpha-regularised Q^W(s, w); after the actor-critic steps the noise critic Q^W is
# distilled from Q^A on w ~ N(0, I): Q^W(s, w) ~ Q^A(s, pi_dp(s, w)).
#   * behaviour prior: FQL's flow-matching BC policy, MLP 512x4 (GELU, no LayerNorm), 10 Euler
#     steps, Adam 3e-4, batch 256, 1M steps on the prior data (actions clipped to 1 - 1e-5);
#   * networks: the paper's OGBench configuration (Table 6): 512x4 GELU actor and critics, 10
#     critics with mean aggregation (no clipped double Q), lr 3e-4, batch 256, tau 0.005; critics
#     with LayerNorm (FQL's value networks); per environment (Table 7): noise magnitude b_W = 0.5
#     (humanoid maze medium), 0.75 (ant soccer arena), 0.75 (scene); discount 0.995 / 0.995 / 0.99;
#   * online schedule: the paper's online setup (App. C.1, Table 3): 4 parallel environments, 20
#     actor and critic gradient steps after every parallel environment step, 10 Q^W gradient steps,
#     SAC temperature tuned to target entropy 0 (initial value 1), and 32,000 initial environment
#     steps of pi_dp with w ~ N(0, I) before training; the actor is a tanh-squashed Gaussian scaled
#     to [-b_W, b_W] (SB3's SAC actor, log-std clipped to [-20, 2]); Q^W takes w / b_W, as SB3's
#     scaled actions.
# Deviations: no published configuration exists for this setting (online learning on OGBench with a
# behaviour prior from reward-free data); the network and per-environment constants follow the
# paper's OGBench (offline) tables and the update schedule its online experiments. The prior data
# has no rewards, so it trains the behaviour prior only and is not placed in the TD buffer (the
# paper's online runs also start from an empty buffer). The behaviour prior is cloned from
# task-agnostic navigate / play data rather than task demonstrations. Every network uses FQL's
# initialiser (variance scaling, fan-average uniform) instead of PyTorch's defaults. The deployed policy
# samples the noise actor, as DSRL's evaluation does (deterministic_eval: False); in-loop evaluation
# is replaced by api.deploy.
import math
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from r2_runtime import BudgetExhausted
from r2lib.opal import _smoke_cap

# ---- method knobs (dsrl)
NOISE_BOUND = {"antmaze-large-singletask-task1-v0": 0.5, "scene-singletask-task4-v0": 0.75, "humanoidmaze-medium-singletask-task1-v0": 0.5, "antsoccer-medium-singletask-task1-v0": 0.75, "scene-singletask-task1-v0": 0.75, "scene-singletask-task2-v0": 0.75, "humanoidmaze-large-singletask-task1-v0": 0.5, "antmaze-giant-singletask-task1-v0": 0.5, "antsoccer-arena-singletask-task1-v0": 0.75, "scene-singletask-task3-v0": 0.75}   # b_W, Table 7
DISCOUNT = {"antmaze-large-singletask-task1-v0": 0.995, "scene-singletask-task4-v0": 0.99, "humanoidmaze-medium-singletask-task1-v0": 0.995, "antsoccer-medium-singletask-task1-v0": 0.995, "scene-singletask-task1-v0": 0.99, "scene-singletask-task2-v0": 0.99, "humanoidmaze-large-singletask-task1-v0": 0.995, "antmaze-giant-singletask-task1-v0": 0.995, "antsoccer-arena-singletask-task1-v0": 0.995, "scene-singletask-task3-v0": 0.99}    # Table 7
HIDDEN = (512, 512, 512, 512)
N_CRITICS = 10
FLOW_STEPS = 10
BC_STEPS, BC_CHUNK = 1_000_000, 5_000
LR, BATCH, TAU = 3e-4, 256, 0.005
N_ENVS, UTD, NOISE_CRITIC_STEPS = 4, 20, 10
TARGET_ENTROPY = 0.0
INIT_ROLLOUT = 32_000
DEPLOY_EVERY = 5000
_INIT = nn.initializers.variance_scaling(1.0, "fan_avg", "uniform")


class MLP(nn.Module):
    """FQL's MLP: Dense -> GELU (-> LayerNorm) on the hidden layers, a linear output."""
    hidden: tuple
    out: int
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x):
        for size in self.hidden:
            x = nn.gelu(nn.Dense(size, kernel_init=_INIT)(x))
            if self.layer_norm:
                x = nn.LayerNorm()(x)
        return nn.Dense(self.out, kernel_init=_INIT)(x)


class FlowField(nn.Module):
    """FQL's ActorVectorField: v(s, x_t, t)."""
    act_dim: int

    @nn.compact
    def __call__(self, obs, x, t):
        return MLP(HIDDEN, self.act_dim)(jnp.concatenate([obs, x, t], -1))


class Critic(nn.Module):
    """An ensemble of N_CRITICS Q networks; returns [N_CRITICS, B]."""

    @nn.compact
    def __call__(self, obs, act):
        ens = nn.vmap(MLP, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=None,
                      out_axes=0, axis_size=N_CRITICS)
        return ens(HIDDEN, 1, layer_norm=True)(jnp.concatenate([obs, act], -1))[..., 0]


class NoiseActor(nn.Module):
    """SB3's SAC actor head on an MLP trunk: mean and clipped log-std of the pre-tanh Gaussian."""
    act_dim: int

    @nn.compact
    def __call__(self, obs):
        h = obs
        for size in HIDDEN:
            h = nn.gelu(nn.Dense(size, kernel_init=_INIT)(h))
        mu = nn.Dense(self.act_dim, kernel_init=_INIT)(h)
        return mu, jnp.clip(nn.Dense(self.act_dim, kernel_init=_INIT)(h), -20.0, 2.0)


def squashed_sample(mu, log_std, key):
    eps = jax.random.normal(key, mu.shape)
    u = jnp.tanh(mu + jnp.exp(log_std) * eps)
    logp = (-0.5 * eps ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1) - jnp.log(1.0 - u ** 2 + 1e-6).sum(-1)
    return u, logp


def run(api):
    seed, setting = api.seed, api.spec["setting"]
    np.random.seed(seed)
    od, ad, budget = api.spec["obs_dim"], api.spec["act_dim"], api.spec["budget"]
    bw, gamma = NOISE_BOUND[setting], DISCOUNT[setting]
    flow, critic, actor = FlowField(ad), Critic(), NoiseActor(ad)
    rng = jax.random.PRNGKey(seed)

    def flow_actions(bc_p, obs, w):
        a = w
        for i in range(FLOW_STEPS):
            t = jnp.full((*obs.shape[:-1], 1), i / FLOW_STEPS)
            a = a + flow.apply(bc_p, obs, a, t) / FLOW_STEPS
        return jnp.clip(a, -1.0, 1.0)

    # ---- behaviour prior: flow-matching BC on the reward-free prior data (FQL actor_bc_flow)
    prior = api.prior_data()
    p_obs = jnp.asarray(prior["observations"], jnp.float32)
    p_act = jnp.asarray(np.clip(prior["actions"], -1 + 1e-5, 1 - 1e-5), jnp.float32)
    n_prior = int(p_obs.shape[0])
    del prior
    rng, k = jax.random.split(rng)
    bc_p = flow.init(k, jnp.zeros((1, od)), jnp.zeros((1, ad)), jnp.zeros((1, 1)))
    bc_tx = optax.adam(LR)
    bc_opt = bc_tx.init(bc_p)

    bc_steps = _smoke_cap(BC_STEPS)
    chunk = min(BC_CHUNK, bc_steps)

    @jax.jit
    def bc_chunk(bc_p, bc_opt, p_obs, p_act, key):
        def step(carry, k):
            p, o = carry
            ki, kx, kt = jax.random.split(k, 3)
            idx = jax.random.randint(ki, (BATCH,), 0, n_prior)
            obs, x1 = p_obs[idx], p_act[idx]
            x0 = jax.random.normal(kx, x1.shape)
            t = jax.random.uniform(kt, (BATCH, 1))

            def loss_fn(p):
                pred = flow.apply(p, obs, (1 - t) * x0 + t * x1, t)
                return jnp.mean((pred - (x1 - x0)) ** 2)
            loss, g = jax.value_and_grad(loss_fn)(p)
            upd, o = bc_tx.update(g, o, p)
            return (optax.apply_updates(p, upd), o), loss
        (bc_p, bc_opt), losses = jax.lax.scan(step, (bc_p, bc_opt), jax.random.split(key, chunk))
        return bc_p, bc_opt, losses.mean()

    done_steps = 0
    while done_steps < bc_steps:
        rng, k = jax.random.split(rng)
        bc_p, bc_opt, loss = bc_chunk(bc_p, bc_opt, p_obs, p_act, k)
        done_steps += chunk
        if done_steps % 100_000 == 0:
            print(f"[dsrl] flow BC step {done_steps} loss {float(loss):.4f}", flush=True)
    del p_obs, p_act, bc_opt

    # ---- DSRL-NA learner state
    rng, ka, kc, kn = jax.random.split(rng, 4)
    zo, za = jnp.zeros((1, od)), jnp.zeros((1, ad))
    st = {"actor": actor.init(ka, zo), "critic": critic.init(kc, zo, za), "noise": critic.init(kn, zo, za),
          "log_alpha": jnp.zeros(())}
    st["target"] = st["critic"]
    tx = optax.adam(LR)
    opt = {k: tx.init(st[k]) for k in ("actor", "critic", "noise", "log_alpha")}

    cap = budget + N_ENVS
    buf = {"obs": jnp.zeros((cap, od)), "act": jnp.zeros((cap, ad)), "rew": jnp.zeros((cap,)),
           "mask": jnp.zeros((cap,)), "nobs": jnp.zeros((cap, od))}

    @partial(jax.jit, donate_argnums=(0,))
    def insert(buf, ptr, rows):
        return {k: jax.lax.dynamic_update_slice_in_dim(buf[k], rows[k], ptr, 0) for k in buf}

    @jax.jit
    def act_explore(actor_p, bc_p, obs, key):
        mu, log_std = actor.apply(actor_p, obs)
        u, _ = squashed_sample(mu, log_std, key)
        return flow_actions(bc_p, obs, bw * u)

    @jax.jit
    def act_prior(bc_p, obs, key):
        return flow_actions(bc_p, obs, jax.random.normal(key, (obs.shape[0], ad)))

    @jax.jit
    def update(st, opt, bc_p, buf, size, key):
        def grad_step(carry, k):
            st, opt = carry
            ki, ka, kn = jax.random.split(k, 3)
            idx = jax.random.randint(ki, (BATCH,), 0, size)
            b = {name: v[idx] for name, v in buf.items()}
            # temperature (SB3: alpha loss on the current actor sample, alpha detached elsewhere)
            mu, log_std = actor.apply(st["actor"], b["obs"])
            _, logp = squashed_sample(mu, log_std, ka)
            alpha = jnp.exp(st["log_alpha"])
            g_al = jax.grad(lambda la: -(la * jax.lax.stop_gradient(logp + TARGET_ENTROPY)).mean())(st["log_alpha"])
            upd, o_al = tx.update(g_al, opt["log_alpha"], st["log_alpha"])
            log_alpha = optax.apply_updates(st["log_alpha"], upd)
            # A-space critic: TD target through the behaviour prior at the next state
            nmu, nls = actor.apply(st["actor"], b["nobs"])
            nu, nlogp = squashed_sample(nmu, nls, kn)
            na = flow_actions(bc_p, b["nobs"], bw * nu)
            nq = critic.apply(st["target"], b["nobs"], na).mean(0) - alpha * nlogp
            y = jax.lax.stop_gradient(b["rew"] + b["mask"] * gamma * nq)

            def critic_loss(p):
                q = critic.apply(p, b["obs"], b["act"])
                return 0.5 * jnp.sum(jnp.mean((q - y[None]) ** 2, axis=1))
            g_c = jax.grad(critic_loss)(st["critic"])
            upd, o_c = tx.update(g_c, opt["critic"], st["critic"])
            c_p = optax.apply_updates(st["critic"], upd)

            # noise actor against the latent-noise critic Q^W
            def actor_loss(p):
                m, ls = actor.apply(p, b["obs"])
                u, lp = squashed_sample(m, ls, ka)
                return (alpha * lp - critic.apply(st["noise"], b["obs"], u).mean(0)).mean()
            g_a = jax.grad(actor_loss)(st["actor"])
            upd, o_a = tx.update(g_a, opt["actor"], st["actor"])
            a_p = optax.apply_updates(st["actor"], upd)
            tgt = jax.tree_util.tree_map(lambda p, q: TAU * p + (1 - TAU) * q, c_p, st["target"])
            st = dict(st, actor=a_p, critic=c_p, target=tgt, log_alpha=log_alpha)
            opt = dict(opt, actor=o_a, critic=o_c, log_alpha=o_al)
            return (st, opt), None

        def noise_step(carry, k):
            st, opt = carry
            ki, kw = jax.random.split(k)
            idx = jax.random.randint(ki, (BATCH,), 0, size)
            obs = buf["obs"][idx]
            w = jax.random.normal(kw, (BATCH, ad))
            qa = jax.lax.stop_gradient(critic.apply(st["critic"], obs, flow_actions(bc_p, obs, w)))

            def distill_loss(p):
                return 0.5 * jnp.sum(jnp.mean((critic.apply(p, obs, w / bw) - qa) ** 2, axis=1))
            g = jax.grad(distill_loss)(st["noise"])
            upd, o_n = tx.update(g, opt["noise"], st["noise"])
            return (dict(st, noise=optax.apply_updates(st["noise"], upd)), dict(opt, noise=o_n)), None

        k1, k2 = jax.random.split(key)
        (st, opt), _ = jax.lax.scan(grad_step, (st, opt), jax.random.split(k1, UTD))
        (st, opt), _ = jax.lax.scan(noise_step, (st, opt), jax.random.split(k2, NOISE_CRITIC_STEPS))
        return st, opt

    def ship():
        actor_p = st["actor"]

        def act(obs, state, key):
            mu, log_std = actor.apply(actor_p, obs)
            u, _ = squashed_sample(mu, log_std, key)
            return flow_actions(bc_p, obs, bw * u), state
        api.deploy(act, None)

    # ---- online: initial rollouts of pi_dp with w ~ N(0, I), then DSRL-NA
    init_steps = min(INIT_ROLLOUT, budget // 4)
    venv = api.make_vec_env(N_ENVS)
    first = venv.reset()
    obs = np.stack([first[i] for i in range(N_ENVS)]).astype(np.float32)
    size, ptr, next_ship = 0, 0, DEPLOY_EVERY
    try:
        while api.remaining > 0:
            n = min(N_ENVS, api.remaining)
            rng, k = jax.random.split(rng)
            if api.used < init_steps:
                a = np.asarray(act_prior(bc_p, jnp.asarray(obs), k))
            else:
                a = np.asarray(act_explore(st["actor"], bc_p, jnp.asarray(obs), k))
            active = np.arange(N_ENVS) < n
            nobs, rew, term, trunc, _ = venv.step(a, active=active)
            rows = {"obs": obs, "act": a, "rew": rew, "mask": 1.0 - term.astype(np.float32), "nobs": nobs}
            order = np.concatenate([np.flatnonzero(active), np.flatnonzero(~active)])
            buf = insert(buf, ptr, {key: jnp.asarray(v[order], jnp.float32) for key, v in rows.items()})
            ptr += n
            size += n
            obs = nobs.astype(np.float32).copy()
            ended = np.flatnonzero(active & (term | trunc))
            if len(ended):
                fresh = venv.reset(ended)
                for i in ended:
                    obs[i] = fresh[int(i)]
            if api.used >= init_steps:
                rng, k = jax.random.split(rng)
                st, opt = update(st, opt, bc_p, buf, size, k)
            if api.used >= next_ship:
                ship()
                next_ship += DEPLOY_EVERY
            if n < N_ENVS:
                break
    except BudgetExhausted:
        pass
    ship()
