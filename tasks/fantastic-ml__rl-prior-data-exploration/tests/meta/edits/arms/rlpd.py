"""RLPD -- Ball, Smith, Kostrikov & Levine, "Efficient Online Reinforcement Learning with Offline
Data" (ICML 2023), arXiv:2302.02948, with reward-free prior data: every batch is half prior
data, the prior transitions labelled with the dataset's minimum reward: ExPLORe's 'MinR'
comparison (arXiv:2311.05067, Sec. 5.2, the UDS min-reward labelling of Yu et al. 2022 with
RLPD). No exploration bonus.

Port of train_finetuning_explore.py (rail-berkeley/supe@b4d1dfb, which carries the official
ExPLORe code, facebookresearch/ExPLORe@fff95eb) with the README's OGBench commands:
  --config.backup_entropy=False --config.num_min_qs=1 (2 on the manipulation setting)
  --offline_relabel_type=min --use_rnd_offline=False --use_rnd_online=False --rnd_config.coeff=2
  --config.discount=0.995
and the script's OGBench branch: RLPD critic ensemble (10 Qs, LayerNorm, 512x3), batch 256 with
half online / half prior data (offline_ratio 0.5), UTD 20, 5000 random-action steps before
training, prior rewards set to the dataset minimum and prior masks from a reward model trained on
online data (started after 2 x 5000 steps), the RND bonus (when on) added to the halves the knobs
below select.
Deviations: the env-step loop stops at the budget instead of max_steps + 1; in-loop evaluation
and plotting are replaced by api.deploy (the trusted evaluator scores the deterministic actor,
the same eval_actions upstream evaluates).
"""
import gymnasium
import jax
import numpy as np

import r2lib
from configs import rlpd_config, rm_config, rnd_config
from r2_runtime import BudgetExhausted
from r2lib import deploy as R2deploy
from r2lib.data import supe_dataset
from supe.agents import RM, RND, SACLearner
from supe.data import ReplayBuffer
from supe.utils import combine
from supe.wrappers import Wrapper

# ---- method knobs (rlpd)
OFFLINE_RATIO = 0.5          # fraction of every batch drawn from the prior data (0 = online only)
RND_OFFLINE = False           # optimistic (RND) bonus on the relabelled prior transitions
RND_ONLINE = False            # RND bonus on the online transitions
RND_COEFF = 2.0
NUM_MIN_QS = {"antmaze-large-singletask-task1-v0": 1, "scene-singletask-task4-v0": 2, "humanoidmaze-medium-singletask-task1-v0": 1, "antsoccer-medium-singletask-task1-v0": 1, "scene-singletask-task1-v0": 2, "scene-singletask-task2-v0": 2, "humanoidmaze-large-singletask-task1-v0": 1, "antmaze-giant-singletask-task1-v0": 1, "antsoccer-arena-singletask-task1-v0": 1, "scene-singletask-task3-v0": 2}
DISCOUNT = 0.995
BATCH, UTD, START_TRAINING = 256, 20, 5000
DEPLOY_EVERY = 5000


def run(api):
    seed, setting = api.seed, api.spec["setting"]
    np.random.seed(seed)
    env = Wrapper(api.make_env())                       # old-gym API (obs, r, done, info), as upstream
    env.action_space.seed(seed)
    obs_space, act_space = env.observation_space, env.action_space

    ds = supe_dataset(api.prior_data(), keep_traj_ends=False)
    ds.seed(seed)
    ds_minr = ds.dataset_dict["rewards"].min()

    cfg = rlpd_config.get_config()
    cfg.hidden_dims = (512, 512, 512)
    cfg.backup_entropy = False
    cfg.num_min_qs = NUM_MIN_QS[setting]
    cfg.discount = DISCOUNT
    kw = dict(cfg)
    kw.pop("model_cls")
    agent = SACLearner.create(seed, obs_space, act_space, **kw)

    budget = api.spec["budget"]
    replay = ReplayBuffer(obs_space, act_space, budget)
    replay.seed(seed)
    rnd = None
    if RND_OFFLINE or RND_ONLINE:
        k = dict(rnd_config.get_config())
        k.pop("model_cls")
        k["coeff"] = RND_COEFF
        rnd = RND.create(seed + 123, obs_space, act_space, **k)
    k = dict(rm_config.get_config())
    k.pop("model_cls")
    rm = RM.create(seed + 123, obs_space, act_space, **k)

    def ship():
        act, st = R2deploy.flat(agent)
        api.deploy(act, st)

    obs, done = env.reset(), False
    try:
        for i in range(budget):
            if i < START_TRAINING:
                action = env.action_space.sample()
            else:
                action, agent = agent.sample_actions(obs)
            nobs, reward, done, info = env.step(action)
            timelimit = "TimeLimit.truncated" in info
            mask = 1.0 if (not done or timelimit) else 0.0
            replay.insert(dict(observations=obs, actions=action, rewards=reward, masks=mask, dones=done,
                               next_observations=nobs))
            if i >= START_TRAINING:
                online = replay.sample(int(BATCH * UTD * (1 - OFFLINE_RATIO))).unfreeze()
                if RND_ONLINE:
                    on_bonus = rnd.get_reward(online["observations"], online["actions"])
                    online["rewards"] += on_bonus
                batch = online
                if OFFLINE_RATIO > 0:
                    off = ds.sample(int(BATCH * UTD * OFFLINE_RATIO)).unfreeze()
                    off["rewards"][:] = ds_minr
                    off["masks"] = rm.get_mask(off["observations"], off["actions"])
                    if RND_OFFLINE:
                        off_bonus = rnd.get_reward(off["observations"], off["actions"])
                        off["rewards"] = off["rewards"] + off_bonus
                    batch = combine(off, online)
                agent, _ = agent.update(batch, UTD)
            if i >= 2 * START_TRAINING:
                if RND_ONLINE:
                    online["rewards"] -= on_bonus           # the reward model learns the task reward only
                if OFFLINE_RATIO > 0 and RND_OFFLINE:
                    off["rewards"] -= off_bonus
                rm, _ = rm.update(online, UTD)
                if rnd is not None:
                    rnd, _ = rnd.update({"observations": obs[None], "actions": action[None],
                                         "next_observations": nobs[None], "rewards": np.array(reward)[None],
                                         "masks": np.array(mask)[None], "dones": np.array(done)[None]})
            obs = nobs
            if done:
                obs, done = env.reset(), False
            if (i + 1) % DEPLOY_EVERY == 0:
                ship()
    except BudgetExhausted:
        pass
    ship()
