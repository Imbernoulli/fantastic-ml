"""SUPE -- Wilcoxson, Li, Frans & Levine, "Leveraging Skills from Unlabeled Prior Data for
Efficient Online Exploration" (ICML 2025), arXiv:2410.18076: trajectory skills (OPAL VAE)
pretrained on the prior data, and the prior data labelled with skills and optimistic rewards
replayed by the high-level agent.

Port of train_finetuning_supe.py (rail-berkeley/supe@b4d1dfb) with the README's OGBench commands:
  --config.backup_entropy=False --config.num_min_qs=1 (2 on the manipulation setting)
  --offline_relabel_type=min --use_rnd_offline=True --use_rnd_online=True
  --config.discount=0.995 
Skills: OPAL VAE, H = 4, latent dim 8, KL coef 0.1 (0.2 on the manipulation setting), 1M steps.
Online: a high-level SAC agent (RLPD critic ensemble: 10 Qs with LayerNorm, 512x3, no entropy
backup) picks a latent skill every H = 4 env steps (MetaPolicyActionWrapper executes it with the
frozen low-level decoder and returns the discounted H-step reward); batch 256 x UTD 20, 4 updates
per high-level step; 5000 env steps of skills drawn from the VAE's state-conditioned prior before training; the RND
bonus (coefficient 8) on the high-level transitions; prior trajectories labelled with
skills, rewards set to the dataset minimum and masks from a reward model trained online.
Deviations: pretraining runs inside the run (upstream loads the authors' checkpoints of the same
recipe); the loop stops at the env-step budget; in-loop evaluation is replaced by api.deploy
(the trusted evaluator runs the same eval path: high-level mode, decoder sample).
"""
import jax
import numpy as np

import r2lib
from configs import rlpd_config, rm_config, rnd_config
from r2_runtime import BudgetExhausted
from r2lib import deploy as R2deploy
from r2lib import hilp as R2hilp
from r2lib import opal as R2opal
from r2lib.data import supe_dataset
from supe.agents import RM, RND, SACLearner
from supe.data import ChunkDataset, ReplayBuffer
from supe.utils import combine
from supe.wrappers import MetaPolicyActionWrapper, TanhConverter, Wrapper

# ---- method knobs
SKILLS = "opal"               # "opal": trajectory skills (VAE) | "hilp": HILP skills
OFFLINE_RATIO = 0.5        # fraction of every high-level batch from the skill-labelled prior data
RND_OFFLINE = True            # optimistic RND bonus on the prior transitions
RND_ONLINE = True
NUM_MIN_QS = {"antmaze-large-singletask-task1-v0": 1, "scene-singletask-task4-v0": 2, "humanoidmaze-medium-singletask-task1-v0": 1, "antsoccer-medium-singletask-task1-v0": 1, "scene-singletask-task1-v0": 2, "scene-singletask-task2-v0": 2, "humanoidmaze-large-singletask-task1-v0": 1, "antmaze-giant-singletask-task1-v0": 1, "antsoccer-arena-singletask-task1-v0": 1, "scene-singletask-task3-v0": 2}
OPAL_KL = {"antmaze-large-singletask-task1-v0": 0.1, "scene-singletask-task4-v0": 0.2, "humanoidmaze-medium-singletask-task1-v0": 0.1, "antsoccer-medium-singletask-task1-v0": 0.1, "scene-singletask-task1-v0": 0.2, "scene-singletask-task2-v0": 0.2, "humanoidmaze-large-singletask-task1-v0": 0.1, "antmaze-giant-singletask-task1-v0": 0.1, "antsoccer-arena-singletask-task1-v0": 0.1, "scene-singletask-task3-v0": 0.2}
DISCOUNT = 0.995
H = 4
BATCH, UTD, UPDATES_PER_STEP, START_TRAINING = 256, 20, 4, 5000
DEPLOY_EVERY = 5000


def run(api):
    seed, setting = api.seed, api.spec["setting"]
    np.random.seed(seed)
    prior = api.prior_data()

    # ---- skills from the prior data
    if SKILLS == "opal":
        skill_agent = R2opal.pretrain(prior, R2opal.default_config(OPAL_KL[setting]), seed, horizon=H)
        skill_dim, hilp = 8, False
    else:
        skill_agent = R2hilp.pretrain(prior, seed)
        skill_dim, hilp = R2hilp.CONFIG["skill_dim"], True

    env = Wrapper(api.make_env())
    rng = jax.random.PRNGKey(seed)
    rng, episode_rng = jax.random.split(rng)
    meta_env = MetaPolicyActionWrapper(env, skill_agent, episode_rng, H, subtract_one=False, hilp=hilp,
                                       skill_dim=skill_dim)
    tanh = TanhConverter()
    ds = ChunkDataset.create(supe_dataset(prior), chunk_size=H, agent=skill_agent, tanh_converter=tanh,
                             discount=(skill_agent.discount if not hilp else 0.99), batch_size=32768,
                             label_skills=True, skill_dim=skill_dim, hilp=hilp)
    ds_minr = ds.sample(None)["rewards"].min()
    del prior

    cfg = rlpd_config.get_config()
    cfg.hidden_dims = (512, 512, 512)
    cfg.backup_entropy = False
    cfg.num_min_qs = NUM_MIN_QS[setting]
    cfg.discount = DISCOUNT
    kw = dict(cfg)
    kw.pop("model_cls")
    obs_space = env.observation_space
    meta = SACLearner.create(seed, obs_space, meta_env.action_space, **kw)
    budget = api.spec["budget"]
    replay = ReplayBuffer(obs_space, meta_env.action_space, budget)
    replay.seed(seed)
    k = dict(rnd_config.get_config())
    k.pop("model_cls")
    rnd = RND.create(seed + 123, obs_space, meta_env.action_space, **k)
    k = dict(rm_config.get_config())
    k.pop("model_cls")
    rm = RM.create(seed + 123, obs_space, meta_env.action_space, **k)

    B, od = api.spec["eval_batch"], api.spec["obs_dim"]

    def ship():
        if hilp:
            act, st = R2deploy.hilp_skills(meta, skill_agent, H, B, skill_dim)
        else:
            act, st = R2deploy.opal_skills(meta, skill_agent, H, B, skill_dim)
        api.deploy(act, st)

    obs, done = meta_env.reset(), False
    last_ship = 0
    try:
        for i in range(0, budget, H):
            if api.remaining < H:
                break
            if i < START_TRAINING:
                if hilp:
                    action = np.clip(np.random.rand(skill_dim) * 2 - 1.0, -1.0 + 1e-6, 1.0 - 1e-6)
                else:
                    rng, cur = jax.random.split(rng)
                    action = tanh.to_tanh(skill_agent.prior_model(obs[None, :])[0].sample(seed=cur))
            else:
                action, meta = meta.sample_actions(obs)
            z = tanh.from_tanh(action)
            if hilp:
                z = z / np.linalg.norm(z)
            nobs, reward, done, info = meta_env.step(z)
            timelimit = "TimeLimit.truncated" in info
            mask = 1.0 if (not done or timelimit) else 0.0
            replay.insert(dict(observations=obs, actions=action, rewards=reward, masks=mask, dones=done,
                               next_observations=nobs))
            if i >= START_TRAINING:
                for _ in range(UPDATES_PER_STEP):
                    online = replay.sample(int(BATCH * UTD * (1 - OFFLINE_RATIO))).unfreeze()
                    if RND_ONLINE:
                        on_bonus = rnd.get_reward(online["observations"], online["actions"])
                        online["rewards"] += on_bonus
                    batch = online
                    if OFFLINE_RATIO > 0:
                        off = ds.sample(int(BATCH * UTD * OFFLINE_RATIO)).unfreeze()
                        off["rewards"] = ds_minr * np.ones_like(off["rewards"])
                        off["masks"] = rm.get_mask(off["observations"], off["actions"])
                        if RND_OFFLINE:
                            off_bonus = rnd.get_reward(off["observations"], off["actions"])
                            off["rewards"] += off_bonus
                        batch = combine(off, online)
                    meta, _ = meta.update(batch, UTD)
            if i >= 2 * START_TRAINING:
                if RND_ONLINE:
                    online["rewards"] -= on_bonus
                if OFFLINE_RATIO > 0 and RND_OFFLINE:
                    off["rewards"] -= off_bonus
                rm, _ = rm.update(online, UTD)
                rnd, _ = rnd.update({"observations": obs[None], "actions": action[None],
                                     "next_observations": nobs[None], "rewards": np.array(reward)[None],
                                     "masks": np.array(mask)[None], "dones": np.array(done)[None]})
            obs = nobs
            if done or timelimit:
                obs, done = meta_env.reset(), False
            if api.used - last_ship >= DEPLOY_EVERY:
                ship()
                last_ship = api.used
    except BudgetExhausted:
        pass
    ship()
