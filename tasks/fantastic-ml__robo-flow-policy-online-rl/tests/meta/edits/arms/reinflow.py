"""ReinFlow (Zhang et al., NeurIPS 2025, arXiv 2505.22094), ported to JAX from the authors' code
ReinFlow/ReinFlow@e722e151:
  model/flow/ft_ppo/ppoflow.py (PPOFlow: get_actions / get_logprobs / loss),
  model/flow/mlp_flow.py (NoisyFlowMLP, ExploreNoiseNet), model/common/critic.py (CriticObs),
  agent/finetune/reinflow/train_ppo_flow_agent.py + train_ppo_agent.py (rollout, schedules,
  minibatch_generator_repeat, agent_update), agent/finetune/reinflow/buffer.py (GAE, running
  reward scaling), util/scheduler.py (CosineAnnealingWarmupRestarts).
Hyper-parameters per setting are the authors' configs:
  hopper, walker2d : cfg/gym/finetune/hopper-v2/ft_ppo_reflow_mlp.yaml (TrainPPOFlowAgent).
  square    : cfg/robomimic/finetune/square/ft_ppo_reflow_mlp_img.yaml, the same task (the authors
              only fine-tune Square from pixels); its PPO values with the image agent's update
              geometry (train_ppo_flow_img_agent.TrainPPOImgFlowAgent): minibatch duplicate
              multiplier 5 and grad_accumulate 20 (one optimizer step per 20 minibatches of 500,
              gradients summed, i.e. an effective batch of 10000).
  tool_hang : cfg/robomimic/finetune/transport/ft_ppo_reflow_mlp.yaml, the authors' only state-input
              Robomimic ReinFlow config and their hardest / longest-horizon task (chunk 8, gamma
              0.999, 800-step episodes vs Tool Hang's chunk 8, 1000 steps; TrainPPOFlowAgent:
              batch 10000, 5 epochs, duplicate multiplier 10, time-dependent noise net on the
              policy's detached time embedding, learn_decay noise bounds). transport uses it as is.

Method: a learned noise head sigma(.) turns the K-step Euler flow into a Gaussian Markov chain
(mean x_k + v dt clipped to [-1, 1], std clamped to [min_std, max_std]) whose exact log-likelihood,
normalised by (K + 1) and by the chunk dimension, feeds a clipped PPO objective (clip 0.01, logprob
clamp [-1, 1], entropy bonus, GAE over policy steps with a running reward scaler, value loss 0.5).
Rollouts: n_envs parallel envs, n_steps policy calls per iteration, envs not reset between
iterations. The deployed policy is the fine-tuned flow (noise head discarded).

Denoising steps: ReinFlow fine-tunes AND deploys at the authors' fine-tuning K = 4
on every setting (FT_K = "paper"; deploy menu K <= 10): the gym configs and the only state-input
Robomimic config (transport ft_ppo_reflow_mlp.yaml:28-29) use 4. The image configs' K = 1 is for
their 1-ReFlow image checkpoints and is not used. The per-step noise range [0.08, 0.14] is kept as is (the docs define min_std / max_std as the
noise "at each denoising step"). Knobs, off by default: FT_K = "setting" fine-tunes at the
setting's K (10 on Robomimic);
NOISE_MODE = "variance_preserving" scales the range by sqrt(src_K / K);
NOISE_PER_STEP_SCALE = 1 / sqrt(K) is a 1/sqrt(K) ablation, whose per-step std (< ~0.07)
puts the normalised log-likelihood above the logprob clamp of 1, so the actor gets no policy
gradient. Square runs on state observations with
the image config's PPO values (no ViT, no augmentation). The critic MLP depth/width follows the
configs. The authors evaluate with intermediate clipping (clip_intermediate_actions: "enable during
fine-tuning and evaluation"), as the settings' samplers do on every setting.
The square/tool_hang configs use the update geometry listed above for each (batch size,
duplicate multiplier, gradient accumulation), so the optimizer steps per iteration are the
source's. The first-step flags of an iteration carry the previous iteration's done flags
(train_ppo_agent.reset_env).
Reward: the update is fed the source's Robomimic reward, the sparse +1 on
task completion and 0 otherwise (paper App. Table / "we award the agent a reward of +1 only upon task
completion"; env/gym_utils/wrapper/robomimic_lowdim.py returns robosuite's reward and ends the episode
on success), then the running reward scaler as in the configs (reward_scale_running: true). The
harness's -1 / step and +5 on success is exactly (r + 1) / 6 of it, but fed directly it adds the
unobservable time-to-horizon to every value target (see arms/fpo_pp.py). SOURCE_REWARD = False
restores the harness reward.
Whole iterations: the loop runs while a full iteration (n_envs x n_steps
chunks) fits in the remaining budget, as the source trains a fixed number of whole iterations
(n_train_itr); the last partial iteration (25 % of one on tool_hang / transport) is not run.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import flax.linen as nn

from flow_nets import SinusoidalPosEmb, mish
from ogpo.networks.modules.time_embedding import SinusoidalTimeEmbedding

_GYM = dict(n_envs=40, n_steps=500, min_std=0.10, max_std=0.24, schedule="learn_decay",
            n_train_itr=1001, hold_ratio=0.35, decay_ratio=0.7, time_independent=False,
            noise_hidden=(64, 64), actor_lr=4.5e-5, actor_min_lr=2e-5, critic_lr=6.5e-4,
            critic_min_lr=3e-4, critic_wd=1e-5, warmup=10, cycle=100, critic_warmup_itr=0,
            gamma=0.99, gae_lambda=0.95, batch_size=50000, update_epochs=5, ent_coef=0.03,
            vf_coef=0.5, target_kl=1.0, clip=0.01, max_grad_norm=None, critic_dims=(256, 256, 256),
            critic_warmup_lr=10, repeat=10, grad_accumulate=1, src_K=4, ft_K=4)
# cfg/robomimic/finetune/square/ft_ppo_reflow_mlp_img.yaml + TrainPPOImgFlowAgent
_SQUARE_IMG = dict(n_envs=50, n_steps=400, min_std=0.08, max_std=0.14, schedule="learn",
                   n_train_itr=301, hold_ratio=None, decay_ratio=None, time_independent=True,
                   noise_hidden=(384, 384, 384), actor_lr=3.5e-6, actor_min_lr=3.5e-6, critic_lr=4.5e-4,
                   critic_min_lr=3e-4, critic_wd=0.0, warmup=10, cycle=100, critic_warmup_itr=2,
                   gamma=0.999, gae_lambda=0.95, batch_size=500, update_epochs=10, ent_coef=0.01,
                   vf_coef=0.5, target_kl=0.01, clip=0.01, max_grad_norm=25.0, critic_dims=(256, 256, 256),
                   critic_warmup_lr=25, repeat=5, grad_accumulate=20, src_K=1, ft_K=4)
# cfg/robomimic/finetune/transport/ft_ppo_reflow_mlp.yaml + TrainPPOFlowAgent (state input)
_TRANSPORT_STATE = dict(n_envs=50, n_steps=400, min_std=0.08, max_std=0.14, schedule="learn_decay",
                        n_train_itr=201, hold_ratio=0.35, decay_ratio=0.7, time_independent=False,
                        noise_hidden=(128, 128), actor_lr=4.5e-5, actor_min_lr=2e-5, critic_lr=6.5e-4,
                        critic_min_lr=3e-4, critic_wd=1e-5, warmup=10, cycle=100, critic_warmup_itr=2,
                        gamma=0.999, gae_lambda=0.95, batch_size=10000, update_epochs=5, ent_coef=0.01,
                        vf_coef=0.5, target_kl=0.01, clip=0.01, max_grad_norm=None,
                        critic_dims=(256, 256, 256), critic_warmup_lr=10, repeat=10, grad_accumulate=1,
                        src_K=4, ft_K=4)
CONFIGS = {"hopper": _GYM, "square": _SQUARE_IMG, "tool_hang": _TRANSPORT_STATE, "transport": _TRANSPORT_STATE, "walker2d": _GYM}
NOISE_PER_STEP_SCALE = 1.0       # ablation: 1 / sqrt(K) keeps the 1-step configs' total noise
NOISE_MODE = "per_step"          # "per_step" | "variance_preserving" (x sqrt(src_K / K))
FT_K = "paper"                   # "paper": the authors' fine-tuning K (ft_K) | "setting": the setting's K
#   ft_K = 4 everywhere: gym configs denoising_steps 4; the only state-input Robomimic config
#   (cfg/robomimic/finetune/transport/ft_ppo_reflow_mlp.yaml:28-29) fine-tunes at 4. The image
#   configs' K = 1 (square-img :31-32) is for their 1-ReFlow image checkpoints and is not used.
DEPLOY_EVERY_ITR = 1
SOURCE_REWARD = True             # sparse 1[success] reward of the source (see the docstring); False = harness -1 / +5

# per-setting deploy decoder, picked on validation states (decoder study); absent = own sampler
DECODER = {"square": dict(clip_intermediate=False), "tool_hang": dict(clip_intermediate=False), "transport": {}, "hopper": dict(clip_intermediate=False), "walker2d": dict(clip_intermediate=False)}


def _dec(api, **kw):
    """Deploy kwargs: the arm's own sampler options, overridden by the setting's chosen decoder (DECODER)."""
    return {**kw, **DECODER.get(api.setting_name, {})}


def cosine_warmup_restarts(itr, base, min_lr, warmup, cycle):
    """util/scheduler.CosineAnnealingWarmupRestarts with gamma 1 (per-iteration steps)."""
    c = itr % cycle
    if c < warmup:
        return min_lr + (base - min_lr) * c / warmup
    return min_lr + (base - min_lr) * (1 + math.cos(math.pi * (c - warmup) / (cycle - warmup))) / 2


class ExploreNoiseNet(nn.Module):
    out_dim: int
    hidden: tuple

    @nn.compact
    def __call__(self, feat, lo, hi):
        h = feat
        for d in self.hidden:
            h = jnp.tanh(nn.Dense(d)(h))
        lv = jnp.tanh(nn.Dense(self.out_dim)(h))
        return jnp.exp(0.5 * (lo + (hi - lo) * (lv + 1.0) / 2.0))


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
    K, H, A, D, obs_dim = s["K"], s["chunk"], s["act_dim"], api.D, s["obs_dim"]
    if FT_K == "paper":
        K = cfg["ft_K"]
    scale = NOISE_PER_STEP_SCALE * (math.sqrt(cfg["src_K"] / K) if NOISE_MODE == "variance_preserving" else 1.0)
    min_std, max_std = cfg["min_std"] * scale, cfg["max_std"] * scale
    clip_mid = True                                   # denoised_clip_value 1.0 in every config
    rng = jax.random.PRNGKey(api.seed)
    flow = api.base_flow()
    time_dependent = not cfg["time_independent"]
    arch = s["base"]["arch"]
    tdim = s["base"]["time_dim"] if arch == "reinflow" else s["base"]["time_embedding_dim"]
    ogpo_temb = SinusoidalTimeEmbedding(embed_dim=tdim) if arch != "reinflow" else None
    noise_net = ExploreNoiseNet(D, cfg["noise_hidden"])
    critic = ResidualCritic(cfg["critic_dims"])
    rng, k1, k2 = jax.random.split(rng, 3)
    feat_dim = obs_dim + (tdim if time_dependent else 0)
    noise_p = noise_net.init(k1, jnp.zeros((1, feat_dim)), 0.0, 1.0)
    critic_p = critic.init(k2, jnp.zeros((1, obs_dim)))
    ap = {"flow": flow, "noise": noise_p}
    # torch Adam semantics: optional grad-norm clip, L2 weight decay added to the gradient, then
    # Adam; the per-iteration learning rate multiplies the step (passed into the jitted update).
    gclip = [optax.clip_by_global_norm(cfg["max_grad_norm"])] if cfg["max_grad_norm"] else []
    # grad_accumulate > 1 (TrainPPOImgFlowAgent): gradients of grad_accumulate consecutive minibatches
    # are summed (loss.backward without zero_grad) before one clipped optimizer step.
    a_tx = optax.chain(*gclip, optax.scale_by_adam())
    c_tx = optax.chain(*gclip, optax.add_decayed_weights(cfg["critic_wd"]), optax.scale_by_adam())
    GA, REPEAT = cfg["grad_accumulate"], cfg["repeat"]
    a_opt, c_opt = a_tx.init(ap), c_tx.init(critic_p)
    ts = np.arange(K) / K

    def time_emb(fp, t):                              # the policy's own time embedding (detached)
        if ogpo_temb is not None:
            return ogpo_temb.apply({"params": fp["time_embedding"]}, t)
        e = SinusoidalPosEmb(tdim)(t)
        e = e @ fp["time_l0"]["kernel"] + fp["time_l0"]["bias"]
        return mish(e) @ fp["time_l2"]["kernel"] + fp["time_l2"]["bias"]

    def stds(p, obs, i, lo, hi):
        if time_dependent:
            t = jnp.full((obs.shape[0], 1), ts[i])
            feat = jnp.concatenate([jax.lax.stop_gradient(time_emb(p["flow"], t)), obs], -1)
        else:
            feat = obs
        return noise_net.apply(p["noise"], feat, jnp.log(lo ** 2), jnp.log(hi ** 2))

    @jax.jit
    def sample(p, obs, key, lo, hi):
        B = obs.shape[0]
        key, k0 = jax.random.split(key)
        x = jax.random.normal(k0, (B, D))
        chain = [x]
        lp = jnp.sum(jax.scipy.stats.norm.logpdf(x), -1)
        for i in range(K):
            t = jnp.full((B, 1), ts[i])
            mean = x + api.velocity(p["flow"], obs, x, t) / K
            if clip_mid:
                mean = jnp.clip(mean, -1.0, 1.0)
            std = jnp.maximum(stds(p, obs, i, lo, hi), min_std)
            key, ki = jax.random.split(key)
            x = mean + std * jnp.clip(jax.random.normal(ki, (B, D)), -3.0, 3.0)
            if i == K - 1:
                x = jnp.clip(x, -1.0, 1.0)
            lp = lp + jnp.sum(jax.scipy.stats.norm.logpdf(x, mean, std), -1)
            chain.append(x)
        return x, jnp.stack(chain, 1), lp / (K + 1) / D

    def logprob(p, obs, chain, lo, hi):
        B = obs.shape[0]
        lp = jnp.sum(jax.scipy.stats.norm.logpdf(chain[:, 0]), -1)
        ent = 0.5 * jnp.log(2 * jnp.pi * jnp.e) * D * jnp.ones(B)
        for i in range(K):
            t = jnp.full((B, 1), ts[i])
            mean = chain[:, i] + api.velocity(p["flow"], obs, chain[:, i], t) / K
            if clip_mid:
                mean = jnp.clip(mean, -1.0, 1.0)
            std = stds(p, obs, i, lo, hi)
            lp = lp + jnp.sum(jax.scipy.stats.norm.logpdf(chain[:, i + 1], mean, std), -1)
            ent = ent + jnp.sum(0.5 * jnp.log(2 * jnp.pi * jnp.e * std ** 2), -1)
        return lp / (K + 1) / D, ent / (K + 1) / D

    @jax.jit
    def grads(ap, cp, mb, lo, hi):
        obs, chain, ret, adv, olp = mb

        def loss_fn(ap, cp):
            nlp, ent = logprob(ap, obs, chain, lo, hi)
            nlp = jnp.clip(nlp, -1.0, 1.0)
            o = jnp.clip(olp, -1.0, 1.0)
            a = (adv - adv.mean()) / (adv.std() + 1e-8)
            lr = nlp - o
            ratio = jnp.exp(lr)
            pg = jnp.maximum(-a * ratio, -a * jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"])).mean()
            v = critic.apply(cp, obs)
            vl = 0.5 * jnp.mean((v - ret) ** 2)
            loss = pg - cfg["ent_coef"] * ent.mean() + cfg["vf_coef"] * vl
            return loss, (pg, vl, jnp.mean((ratio - 1) - lr), ratio.mean())

        (_, aux), (ga, gc) = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(ap, cp)
        return ga, gc, aux

    @jax.jit
    def apply(ap, cp, a_opt, c_opt, ga, gc, lr_a, lr_c, train_actor):
        cu, c_opt = c_tx.update(gc, c_opt, cp)
        cp = optax.apply_updates(cp, jax.tree_util.tree_map(lambda u: lr_c * u, cu))
        au, a_opt_n = a_tx.update(ga, a_opt, ap)
        ap_n = optax.apply_updates(ap, jax.tree_util.tree_map(lambda u: lr_a * u, au))
        ap = jax.tree_util.tree_map(lambda n, o: jnp.where(train_actor, n, o), ap_n, ap)
        a_opt = jax.tree_util.tree_map(lambda n, o: jnp.where(train_actor, n, o), a_opt_n, a_opt)
        return ap, cp, a_opt, c_opt

    tree_add = jax.jit(lambda x, y: jax.tree_util.tree_map(jnp.add, x, y))

    vfn = jax.jit(lambda cp, o: critic.apply(cp, o))
    n_envs, n_steps = cfg["n_envs"], cfg["n_steps"]
    env = api.make_vec_env(n_envs)
    obs = env.reset()
    scaler = RunningRewardScaler(n_envs, cfg["gamma"])
    sparse = SOURCE_REWARD and s["metric"] == "success"   # Robomimic settings (sparse success)
    api.deploy(flow, **_dec(api, K=K))
    itr = 0
    first = np.zeros(n_envs)
    acc = None                                        # accumulated (actor, critic) gradients
    while api.remaining >= n_envs * n_steps * H:      # whole iterations only (see the docstring)
        if cfg["schedule"] == "learn_decay":
            hold = cfg["n_train_itr"] * cfg["hold_ratio"]
            anneal = cfg["n_train_itr"] * (1 - cfg["hold_ratio"])
            hi_dec = cfg["min_std"] * (1 - cfg["decay_ratio"]) + cfg["max_std"] * cfg["decay_ratio"]
            frac = min(max(itr - hold, 0) / anneal, 1.0)
            hi = (hi_dec + (cfg["max_std"] - hi_dec) * (1 + math.cos(math.pi * frac)) / 2) * scale
        else:
            hi = max_std
        lo = min_std
        O, CH, R, TERM, FIRST, V, LP = [], [], [], [], [], [], []
        n_succ = n_eps = 0
        steps = n_steps
        for step in range(n_steps):
            if api.remaining < n_envs * H:
                steps = step
                break
            rng, k = jax.random.split(rng)
            a, ch, lp = sample(ap, jnp.asarray(obs), k, lo, hi)
            v = np.asarray(vfn(critic_p, jnp.asarray(obs)))
            a = np.asarray(a).reshape(n_envs, H, A)
            rew = np.zeros(n_envs)
            term = np.zeros(n_envs, bool)
            done = np.zeros(n_envs, bool)
            o0 = obs
            for h in range(H):                         # MultiStep: run the chunk, sum rewards,
                act = np.where(done[:, None], 0.0, a[:, h])  # envs that ended stop until reset
                obs2, r, te, tr, info = env.step(act, active=~done)
                if sparse:                     # the source's reward: 1 on the success step, else 0
                    r = info["success"].astype(np.float64)
                rew += np.where(done, 0.0, r)
                n_succ += int(np.sum(info["success"] & ~done))
                n_eps += int(np.sum(info["done"] & ~done))
                term |= (~done) & te
                done |= info["done"]
                obs = obs2
                if done.all():
                    break
            O.append(o0); CH.append(np.asarray(ch)); R.append(rew); TERM.append(term)
            FIRST.append(first.copy()); V.append(v); LP.append(np.asarray(lp))
            first = done.astype(np.float64)
        if steps == 0:
            break
        T = len(O)
        R, TERM, FIRST, V = np.array(R), np.array(TERM, np.float64), np.array(FIRST), np.array(V)
        Rs = scaler(R.T, FIRST.T).T
        nextv_last = np.asarray(vfn(critic_p, jnp.asarray(obs)))
        adv = np.zeros_like(Rs)
        last = 0.0
        for t in reversed(range(T)):
            nv = nextv_last if t == T - 1 else V[t + 1]
            nt = 1.0 - TERM[t]
            delta = Rs[t] + cfg["gamma"] * nv * nt - V[t]
            adv[t] = last = delta + cfg["gamma"] * cfg["gae_lambda"] * nt * last
        ret = adv + V
        N = T * n_envs
        Of = np.array(O).reshape(N, obs_dim)
        CHf = np.array(CH).reshape(N, K + 1, D)
        RETf, ADVf, LPf = ret.reshape(-1), adv.reshape(-1), np.array(LP).reshape(-1)
        lr_a = -cosine_warmup_restarts(itr, cfg["actor_lr"], cfg["actor_min_lr"], cfg["warmup"], cfg["cycle"])
        lr_c = -cosine_warmup_restarts(itr, cfg["critic_lr"], cfg["critic_min_lr"], cfg["critic_warmup_lr"], cfg["cycle"])
        train_actor = itr >= cfg["critic_warmup_itr"]
        kl = 0.0
        n_opt = 0
        for ep in range(cfg["update_epochs"]):
            perm = np.random.default_rng(api.seed * 7919 + itr * 31 + ep).permutation(N * REPEAT) % N
            stop = False
            for bid, b in enumerate(range(0, len(perm), cfg["batch_size"])):
                if cfg["target_kl"] and kl > cfg["target_kl"]:
                    stop = True
                    break
                i = perm[b:b + cfg["batch_size"]]
                mb = tuple(jnp.asarray(x[i]) for x in (Of, CHf, RETf, ADVf, LPf))
                ga, gc, aux = grads(ap, critic_p, mb, lo, hi)
                acc = (ga, gc) if acc is None else tree_add(acc, (ga, gc))
                kl = float(aux[2])
                if (bid + 1) % GA == 0:
                    ap, critic_p, a_opt, c_opt = apply(ap, critic_p, a_opt, c_opt, acc[0], acc[1], lr_a, lr_c,
                                                       jnp.asarray(train_actor))
                    acc = None
                    n_opt += 1
            if stop:
                break
        itr += 1
        if itr % DEPLOY_EVERY_ITR == 0:
            api.deploy(ap["flow"], **_dec(api, K=K))
        print(f"[reinflow] itr {itr} used {api.used} train_ret {R.sum(0).mean():.1f} episodes {n_eps} succ {n_succ} "
              f"opt_steps {n_opt} actor {int(train_actor)} kl {kl:.2e} hi {hi:.3f}", flush=True)
    api.deploy(ap["flow"], **_dec(api, K=K))
