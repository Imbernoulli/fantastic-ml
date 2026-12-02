"""alphaflow_cos_ema: the alpha-Flow reference (arXiv:2510.20771) with a modified training recipe.

The objective is the alpha-Flow reference unchanged (edits/objectives/alphaflow.py.txt: loss,
curriculum, time draws, adaptive weight, target clip, sampler, lr 6e-4 U-Net / 1e-4 DiT, 10k linear
warm-up, gradient clip 16). Four training-recipe menu values change:

  OPTIMIZER schedule  "piecewise" (linear ramp 0.02 -> 1 over the first 4% of the run, then cosine
                      to 0 in 12 linear pieces), every backbone; alpha-Flow's 10k linear warm-up
                      multiplies the knots' own 4% ramp.
  OPTIMIZER b2        0.99 on every backbone (alpha-Flow: 0.999 U-Net, 0.95 DiT).
  EMA_DECAY           0.99 (default 0.9999).
  BATCH_SIZE          64 (default 128; the sample budget is fixed, so 200k steps instead of 100k).

The recipe is not part of alpha-Flow; the citation is the base arm's.
"""

_FILE = "flow-maps/py/common/losses.py"
START_LINE = 36
END_LINE = 148

_CONTENT = r'''# alpha-Flow (Zhang, Siarohin, Menapace, Vasilkovsky, Tulyakov, Qu, Skorokhodov;
# "AlphaFlow: Understanding and Improving MeanFlow Models", arXiv:2510.20771,
# 2025). Port of the official code snap-research/alphaflow@b0fef77d
# (src/training/loss.py AlphaFlowLoss: sample_traj_params, get_ratio,
# _compute_mean_velocity_c/_d, forward) with the recipe of its unconditional
# B/2 run (infra/experiments/experiments-alphaflow.yaml
# alphaflow-sigmoid-latentspace-B-2 over configs/loss/alphaflow.yaml): alpha
# follows a sigmoid curriculum from 1 (trajectory flow matching) to 0
# (MeanFlow) over the whole run (gamma 25, clamp 0.005), ratio_fm 0.5,
# logit-normal(-0.4, 1.0) times with the min/max pairing, adaptive weight
# 1 / (loss + 1e-3) on the per-element mean squared error, target clip 4.0,
# no CFG (omega 1, kappa 0), unit-variance noise. The curriculum is laid over
# this benchmark's step budget (the paper's run uses its own 400k steps).
#
# Time convention: alpha-Flow's t = 1 is noise and u(x_t, t_next, t) is the
# average velocity from t to t_next; here that is the flow map from 1 - t to
# 1 - t_next with phi = -u.
#
# Provenance: faithful port of the loss, the curriculum and the sampler;
# the harness (network, optimizer, budget) is the same for every arm.

# Transformer: the official B/2 run (experiments-alphaflow.yaml model.optim; paper Table 3):
# Adam lr 1e-4, betas (0.9, 0.95), no weight decay (AdamW at weight decay 0 is Adam),
# 10k warmup (lr_scheduler/composite.yaml), constant (final_lr = lr), grad_clip norm 16;
# logit-normal(-0.4, 1.0) times, r = t on half of the batch, adaptive-weight power 1.
#
# U-Nets: the paper has no U-Net configuration; it "applies the same training details as
# MeanFlow when training L_MF (except a lower ratio of flow matching)" (Sec. 4.2). The
# constants it shares with MeanFlow are therefore those of MeanFlow's CIFAR-10 U-Net
# configuration (py-meanflow scripts/cifar10_v0.sh; MeanFlow paper, App. A): Adam lr 6e-4,
# betas (0.9, 0.999), 10k warmup, logit-normal(-2, 2) times, r = t on 25% of the batch
# (MeanFlow's CIFAR-10 value and this paper's DiT-B/2 value, Table 3), adaptive-weight
# power 0.75. The curriculum, the discrete target and its clip, the alpha factor of the
# weight and the gradient clip (norm 16) are alpha-Flow's own on every backbone.

NOISE_STD = 1.0
PARAMETERIZATION = "euler"
SAMPLER = {"rule": "compose", "t_eps": 0.0}
# Training recipe (not part of alpha-Flow): Adam b2 0.99 and a piecewise schedule (4% ramp from
# 0.02, then cosine to 0 in 12 linear pieces) on every backbone, plus EMA_DECAY 0.99 and BATCH_SIZE 64
# below; alpha-Flow's own lr, 10k linear warm-up and clip 16 are kept.
_RECIPE_KNOTS = [[0.0, 0.02], [0.04, 1.0], [0.12, 0.9829629131445341], [0.2, 0.9330127018922194], [0.27999999999999997, 0.8535533905932737], [0.36, 0.75], [0.43999999999999995, 0.6294095225512604], [0.52, 0.5], [0.6, 0.3705904774487397], [0.68, 0.2500000000000001], [0.7600000000000001, 0.14644660940672627], [0.84, 0.06698729810778065], [0.9199999999999999, 0.0170370868554659], [1.0, 0.0]]
_AF_DIT_OPT = {"type": "adamw", "lr": 1e-4, "b2": 0.99, "weight_decay": 0.0, "warmup_steps": 10000, "schedule": "piecewise", "knots": _RECIPE_KNOTS, "clip": 16.0}
_AF_UNET_OPT = {"type": "adam", "lr": 6e-4, "b2": 0.99, "warmup_steps": 10000, "schedule": "piecewise", "knots": _RECIPE_KNOTS, "clip": 16.0}
OPTIMIZER = {"edm2": _AF_UNET_OPT, "songunet": _AF_UNET_OPT, "dit": _AF_DIT_OPT}
EMA_DECAY = 0.99
BATCH_SIZE = 64

# transformer
AF_RATIO_FM = 0.5
AF_T_LOC, AF_T_SCALE = -0.4, 1.0
AF_ADP_P = 1.0
# U-Nets
AF_UNET_RATIO_FM = 0.25
AF_UNET_T_LOC, AF_UNET_T_SCALE = -2.0, 2.0
AF_UNET_ADP_P = 0.75
AF_ALPHA_GAMMA = 25.0
AF_ALPHA_CLAMP = 0.005
AF_ADP_EPS = 1e-3
AF_CLAMP_UTGT = 4.0


def alpha_schedule(step, total_steps):
    """get_ratio, scheduler 'sigmoid', 1 -> 0 over [0, total_steps], with the clamps."""
    middle = total_steps / 2.0
    progress = (step - middle) / total_steps
    a = 1.0 + (0.0 - 1.0) * jax.nn.sigmoid(progress * AF_ALPHA_GAMMA)
    a = jnp.where(a < AF_ALPHA_CLAMP, 0.0, a)
    a = jnp.where(a > 1.0 - AF_ALPHA_CLAMP, 1.0, a)
    return a


def _u(params, x, t_next, t, label, rng, net, train=True):
    """u(x_t, t_next, t) = -phi_{1-t, 1-t_next}(x_t)."""
    return -net.apply(params, 1.0 - t, 1.0 - t_next, x, label, train=train,
                      method="calc_phi", rngs=rng)


def setup_loss(
    cfg: config_dict.ConfigDict, net: flow_map.FlowMap, interp: interpolant.Interpolant
) -> Callable:
    total_steps = float(cfg.optimization.total_steps)
    dit = str(cfg.network.get("backbone", "edm2") if "network" in cfg else "edm2") == "dit"
    ratio_fm, t_loc, t_scale, adp_p = (
        (AF_RATIO_FM, AF_T_LOC, AF_T_SCALE, AF_ADP_P) if dit
        else (AF_UNET_RATIO_FM, AF_UNET_T_LOC, AF_UNET_T_SCALE, AF_UNET_ADP_P))

    def target_continuous(params, x_t, v, t, t_next, label, rng):
        # _compute_mean_velocity_c: v - (t - t_next) du/dt along (v, 0, 1); = v when t_next == t
        def f(x_, tn_, t_):
            return _u(params, x_, tn_, t_, label, rng, net)
        _, dudt = jax.jvp(f, (x_t, t_next, t), (v, jnp.zeros_like(t_next), jnp.ones_like(t)))
        return jnp.where(t_next == t, v, v - (t - t_next) * dudt)

    def target_discrete(params, x_t, v, t, t_next, dt, label, rng):
        # _compute_mean_velocity_d
        x_mid = x_t - dt * v
        u_next = _u(params, x_mid, t_next, t - dt, label, rng, net)
        gap = t - t_next
        safe = jnp.where(gap == 0.0, 1.0, gap)
        u_next = jnp.where(jnp.abs(1.0 - dt / safe) < 1e-6, 0.0, u_next)
        u_t = (dt * v + (t - dt - t_next) * u_next) / safe
        # dt == 0 (t_next == t) is the official mask_c case: target = v
        return jnp.where(dt == 0.0, v, jnp.clip(u_t, -AF_CLAMP_UTGT, AF_CLAMP_UTGT))

    def loss(params, teacher_params, x0, x1, label, key, step):
        del teacher_params
        bs = x0.shape[0]
        alpha = alpha_schedule(step.astype(jnp.float32), total_steps)
        bs_fm = int(bs * ratio_fm)
        bs_mf = bs - bs_fm
        k1, k2, k3, k_drop, k_drop_t = jax.random.split(key, 5)
        lgn = lambda k, n: jax.nn.sigmoid(jax.random.normal(k, (n,)) * t_scale + t_loc)
        t_fm = lgn(k1, bs_fm)
        a, b = lgn(k2, bs_mf), lgn(k3, bs_mf)
        t_mf, tn_mf = jnp.maximum(a, b), jnp.minimum(a, b)
        t = jnp.concatenate([t_fm, t_mf])
        t_next = jnp.concatenate([t_fm, tn_mf])
        dt = jnp.concatenate([jnp.zeros_like(t_fm), alpha * (t_mf - tn_mf)])
        # x_t = (1 - t) x + t * noise, v = noise - x
        bshape = (-1,) + (1,) * (x1.ndim - 1)
        x_t = (1.0 - t.reshape(bshape)) * x1 + t.reshape(bshape) * x0
        v = x0 - x1
        # the official target passes and the prediction pass draw independent dropout masks
        rng = {"dropout": jax.random.split(k_drop_t, bs)}
        rng_pred = {"dropout": jax.random.split(k_drop, bs)}
        vm = lambda f: jax.vmap(f, in_axes=(None, 0, 0, 0, 0, 0, 0))

        def cont_all(_):
            return vm(target_continuous)(params, x_t, v, t, t_next, label, rng)

        def mixed(_):
            # FM samples (dt == 0) continuous (target v); MF samples discrete
            tgt_d = jax.vmap(target_discrete, in_axes=(None, 0, 0, 0, 0, 0, 0, 0))(
                params, x_t[bs_fm:], v[bs_fm:], t[bs_fm:], t_next[bs_fm:], dt[bs_fm:],
                None if label is None else label[bs_fm:], {"dropout": rng["dropout"][bs_fm:]})
            return jnp.concatenate([v[:bs_fm], tgt_d])

        target = jax.lax.stop_gradient(jax.lax.cond(alpha == 0.0, cont_all, mixed, None))
        pred = jax.vmap(lambda x_, tn_, t_, lab_, r_: _u(params, x_, tn_, t_, lab_, r_, net))(
            x_t, t_next, t, label, rng_pred)
        per = jnp.mean((pred - target).reshape(bs, -1) ** 2, axis=1)
        # official weights: 1 on the continuous set (dt == 0), alpha on the discrete set
        w = jnp.where(dt == 0.0, 1.0, alpha)
        adp = jax.lax.stop_gradient(per) + AF_ADP_EPS
        w = w / (adp if adp_p == 1.0 else adp ** adp_p)
        return jnp.mean(w * per)

    return loss
'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": START_LINE,
        "end_line": END_LINE,
        "content": _CONTENT,
    }
]
