# SUPE + offline empowerment bonus -- Garg, Myers, Li, Ji, Eysenbach & Levine, "Measuring
# Empowerment from Offline Data for Intrinsically Motivated Exploration" (arXiv:2610.24461),
# Sec. 5.2 "SUPE + Empowerment", on SUPE (Wilcoxson et al., ICML 2025, arXiv:2410.18076).
#
# The SUPE part is this task's SUPE baseline unchanged (a port of rail-berkeley/supe@b4d1dfb
# train_finetuning_supe.py with the README's OGBench commands; see supe.edit.py). Added, ported
# from ishirgarg/offline-empowerment@7c2b32e (agents/supe.py add_explore='distill-to-rlpd',
# utils/rollout.py flush_empowerment, agents/empowerment_skill.py, train_offline.py):
#   * the offline empowerment estimator E(s) (paper Table 1: K = 50, d = 256, sigma_a = 0.01,
#     alpha_bc = 0.001, 1M steps) pretrained on the prior data, then frozen;
#   * a twin-head bonus network B(s, u) (512x3, LayerNorm, Adam 3e-4) trained, on both the online
#     and the prior high-level rows, to predict the maximum E reached along the row's trajectory minus the
#     mean of E over the prior data (eq. 16; an online row's target exists once its episode ended);
#     one B step per critic minibatch step;
#   * the high-level actor loss alpha log pi - (mean_Q Q(s, u) + beta(t) min_heads B(s, u)), with
#     beta annealed linearly to 0 at 50 % of the online budget (Sec. 5.2).
# beta: Table 6 lists SUPE + Emp. beta = 10 on the antmaze / antsoccer datasets and 30 on the
# manipulation (cube) datasets; the locomotion settings here use 10 and the manipulation one 30.
# Deviations: the bonus is attached to the reference SUPE learner (upstream attaches it to its own
# re-implementation of SUPE, whose schedule it documents as the same); E for online rows is
# evaluated on the high-level states, as upstream's macro buffer stores them.
from functools import partial

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

import r2lib
from configs import rlpd_config, rm_config, rnd_config
from r2_runtime import BudgetExhausted
from r2lib import deploy as R2deploy
from r2lib import emp as R2emp
from r2lib import opal as R2opal
from r2lib.data import supe_dataset, traj_ends
from supe.agents import RM, RND, SACLearner
from supe.data import ChunkDataset, ReplayBuffer
from supe.utils import combine
from supe.wrappers import MetaPolicyActionWrapper, TanhConverter, Wrapper
from utils.networks import GCValue

OFFLINE_RATIO = 0.5
RND_OFFLINE = True
RND_ONLINE = True
NUM_MIN_QS = {"antmaze-large-singletask-task1-v0": 1, "scene-singletask-task4-v0": 2, "humanoidmaze-medium-singletask-task1-v0": 1, "antsoccer-medium-singletask-task1-v0": 1, "scene-singletask-task1-v0": 2, "scene-singletask-task2-v0": 2, "humanoidmaze-large-singletask-task1-v0": 1, "antmaze-giant-singletask-task1-v0": 1, "antsoccer-arena-singletask-task1-v0": 1, "scene-singletask-task3-v0": 2}
OPAL_KL = {"antmaze-large-singletask-task1-v0": 0.1, "scene-singletask-task4-v0": 0.2, "humanoidmaze-medium-singletask-task1-v0": 0.1, "antsoccer-medium-singletask-task1-v0": 0.1, "scene-singletask-task1-v0": 0.2, "scene-singletask-task2-v0": 0.2, "humanoidmaze-large-singletask-task1-v0": 0.1, "antmaze-giant-singletask-task1-v0": 0.1, "antsoccer-arena-singletask-task1-v0": 0.1, "scene-singletask-task3-v0": 0.2}
BETA = {"antmaze-large-singletask-task1-v0": 10.0, "scene-singletask-task4-v0": 30.0, "humanoidmaze-medium-singletask-task1-v0": 10.0, "antsoccer-medium-singletask-task1-v0": 10.0, "scene-singletask-task1-v0": 30.0, "scene-singletask-task2-v0": 30.0, "humanoidmaze-large-singletask-task1-v0": 10.0, "antmaze-giant-singletask-task1-v0": 10.0, "antsoccer-arena-singletask-task1-v0": 10.0, "scene-singletask-task3-v0": 30.0}
ANNEAL_FRAC = 0.5
DISCOUNT = 0.995
H = 4
BATCH, UTD, UPDATES_PER_STEP, START_TRAINING = 256, 20, 4, 5000
DEPLOY_EVERY = 5000


class EmpSAC(flax.struct.PyTreeNode):
    sac: SACLearner
    bonus: TrainState
    emp_mean: jnp.ndarray


def _bonus_apply(bonus, params, obs, u):
    return bonus.apply_fn({"params": params}, obs, actions=u)           # [2, B]


@partial(jax.jit, static_argnames="utd")
def emp_update(agent, batch, utd, scale):
    """SACLearner.update with the distilled empowerment bonus (one B step per critic minibatch, the bonus in
    the actor loss)."""
    batch = jax.tree_util.tree_map(lambda x: x.reshape(utd, x.shape[0] // utd, *x.shape[1:]), batch)

    def step(ag, mb):
        sac, _ = ag.sac.update_critic(mb)

        def dl(p):
            es = _bonus_apply(ag.bonus, p, mb["observations"], mb["actions"])
            w = mb["distill_ready"]
            target = jnp.where(w > 0, mb["distill_target"] - ag.emp_mean, 0.0)
            return (jnp.square(es - target[None]) * w[None]).sum() / (jnp.maximum(w.sum(), 1.0) * es.shape[0])
        g = jax.grad(dl)(ag.bonus.params)
        return ag.replace(sac=sac, bonus=ag.bonus.apply_gradients(grads=g)), None

    agent, _ = jax.lax.scan(step, agent, batch)
    last = jax.tree_util.tree_map(lambda x: x[-1], batch)
    sac = agent.sac
    key, rng = jax.random.split(sac.rng)

    def actor_loss(ap):
        dist = sac.actor.apply_fn({"params": ap}, last["observations"])
        u = dist.sample(seed=key)
        lp = dist.log_prob(u)
        q = sac.critic.apply_fn({"params": sac.critic.params}, last["observations"], u).mean(axis=0)
        b = jnp.min(_bonus_apply(agent.bonus, agent.bonus.params, last["observations"], u), axis=0)
        loss = (lp * sac.temp.apply_fn({"params": sac.temp.params}) - (q + scale * b)).mean()
        return loss, -lp.mean()
    g, entropy = jax.grad(actor_loss, has_aux=True)(sac.actor.params)
    sac = sac.replace(actor=sac.actor.apply_gradients(grads=g), rng=rng)
    sac, _ = sac.update_temperature(entropy)
    return agent.replace(sac=sac)


def run(api):
    seed, setting = api.seed, api.spec["setting"]
    np.random.seed(seed)
    prior = api.prior_data()
    budget = api.spec["budget"]

    # ---- pretraining on the prior data: skills, then the empowerment estimator
    opal = R2opal.pretrain(prior, R2opal.default_config(OPAL_KL[setting]), seed, horizon=H)
    estimator = R2emp.pretrain(prior, seed)
    estimator = R2emp.with_eval_samples(estimator, 64)
    e_prior = R2emp.empowerment(estimator, prior["observations"], seed=seed)
    te = traj_ends(prior) | (prior["terminals"] == 1.0)
    traj_id = np.concatenate([[0], np.cumsum(te[:-1])]).astype(np.int64)
    traj_max = np.full(traj_id.max() + 1, -np.inf, np.float32)
    np.maximum.at(traj_max, traj_id, e_prior)
    emp_mean = float(e_prior.mean())

    env = Wrapper(api.make_env())
    rng = jax.random.PRNGKey(seed)
    rng, episode_rng = jax.random.split(rng)
    skill_dim = 8
    meta_env = MetaPolicyActionWrapper(env, opal, episode_rng, H, subtract_one=False, hilp=False,
                                       skill_dim=skill_dim)
    tanh = TanhConverter()
    ds = ChunkDataset.create(supe_dataset(prior), chunk_size=H, agent=opal, tanh_converter=tanh,
                             discount=opal.discount, batch_size=32768, label_skills=True, skill_dim=skill_dim)
    ds.dataset_dict["distill_target"] = traj_max[traj_id].astype(np.float32)
    ds.dataset_dict["distill_ready"] = np.ones(len(traj_id), np.float32)
    ds_minr = ds.sample(None)["rewards"].min()
    del prior, e_prior

    cfg = rlpd_config.get_config()
    cfg.hidden_dims = (512, 512, 512)
    cfg.backup_entropy = False
    cfg.num_min_qs = NUM_MIN_QS[setting]
    cfg.discount = DISCOUNT
    kw = dict(cfg)
    kw.pop("model_cls")
    obs_space = env.observation_space
    sac = SACLearner.create(seed, obs_space, meta_env.action_space, **kw)
    bdef = GCValue(hidden_dims=(512, 512, 512), layer_norm=True, ensemble=True)
    od = api.spec["obs_dim"]
    bparams = bdef.init(jax.random.PRNGKey(seed + 7), jnp.zeros((1, od)), actions=jnp.zeros((1, skill_dim)))["params"]
    agent = EmpSAC(sac=sac, bonus=TrainState.create(apply_fn=bdef.apply, params=bparams, tx=optax.adam(3e-4)),
                   emp_mean=jnp.asarray(emp_mean, jnp.float32))

    replay = ReplayBuffer(obs_space, meta_env.action_space, budget)
    replay.seed(seed)
    cap = budget // H + 2
    on_target = np.zeros(cap, np.float32)
    on_ready = np.zeros(cap, np.float32)
    k = dict(rnd_config.get_config())
    k.pop("model_cls")
    rnd = RND.create(seed + 123, obs_space, meta_env.action_space, **k)
    k = dict(rm_config.get_config())
    k.pop("model_cls")
    rm = RM.create(seed + 123, obs_space, meta_env.action_space, **k)
    B = api.spec["eval_batch"]
    erng = np.random.default_rng(seed)

    def ship():
        act, st = R2deploy.opal_skills(agent.sac, opal, H, B, skill_dim)
        api.deploy(act, st)

    obs, done = meta_env.reset(), False
    ep_rows, ep_states = [], [obs]
    last_ship = 0
    try:
        for i in range(0, budget, H):
            if api.remaining < H:
                break
            if i < START_TRAINING:
                rng, cur = jax.random.split(rng)
                action = tanh.to_tanh(opal.prior_model(obs[None, :])[0].sample(seed=cur))
            else:
                action, sac = agent.sac.sample_actions(obs)
                agent = agent.replace(sac=sac)
            nobs, reward, done, info = meta_env.step(tanh.from_tanh(action))
            timelimit = "TimeLimit.truncated" in info
            mask = 1.0 if (not done or timelimit) else 0.0
            ep_rows.append(len(replay))
            replay.insert(dict(observations=obs, actions=action, rewards=reward, masks=mask, dones=done,
                               next_observations=nobs))
            ep_states.append(nobs)
            if done or timelimit:      # the episode's targets: max E over its high-level states
                e = R2emp.empowerment(estimator, np.stack(ep_states).astype(np.float32), seed=int(erng.integers(1 << 30)))
                on_target[ep_rows] = float(e.max())
                on_ready[ep_rows] = 1.0
                ep_rows, ep_states = [], []
            if i >= START_TRAINING:
                scale = BETA[setting] * max(0.0, 1.0 - api.used / (ANNEAL_FRAC * budget))
                for _ in range(UPDATES_PER_STEP):
                    n_on = int(BATCH * UTD * (1 - OFFLINE_RATIO))
                    idx = replay.np_random.integers(len(replay), size=n_on)
                    online = replay.sample(n_on, indx=idx).unfreeze()
                    online["distill_target"], online["distill_ready"] = on_target[idx], on_ready[idx]
                    on_bonus = rnd.get_reward(online["observations"], online["actions"])
                    online["rewards"] += on_bonus
                    off = ds.sample(int(BATCH * UTD * OFFLINE_RATIO)).unfreeze()
                    off["rewards"] = ds_minr * np.ones_like(off["rewards"])
                    off["masks"] = rm.get_mask(off["observations"], off["actions"])
                    off_bonus = rnd.get_reward(off["observations"], off["actions"])
                    off["rewards"] += off_bonus
                    batch = combine(off, online)
                    agent = emp_update(agent, batch, UTD, jnp.asarray(scale, jnp.float32))
            if i >= 2 * START_TRAINING:
                online["rewards"] -= on_bonus
                off["rewards"] -= off_bonus
                rm, _ = rm.update({k: v for k, v in online.items() if not k.startswith("distill")}, UTD)
                rnd, _ = rnd.update({"observations": obs[None], "actions": action[None],
                                     "next_observations": nobs[None], "rewards": np.array(reward)[None],
                                     "masks": np.array(mask)[None], "dones": np.array(done)[None]})
            obs = nobs
            if done or timelimit:
                obs, done = meta_env.reset(), False
                ep_states = [obs]
            if api.used - last_ship >= DEPLOY_EVERY:
                ship()
                last_ship = api.used
    except BudgetExhausted:
        pass
    ship()
