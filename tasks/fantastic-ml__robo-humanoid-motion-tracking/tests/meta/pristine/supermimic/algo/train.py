"""PPO in the simulator with failure-driven adaptive sampling of episode starts (BeyondMimic configuration).

Actor: the features of ``algo.features`` (sensor history and goal window) computed from the noisy policy inputs,
normalized, then a 512-256-128 ELU MLP giving the mean of a Gaussian policy. Critic: the environment's privileged
``critic`` observation group, normalized, then a 512-256-128 ELU MLP. The deployed policy is the actor's mean.
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn

from algo.features import supermimic_features
from algo.ppo import PPO, Critic, GaussianActor, RolloutStorage
from tracklab import task
from tracklab.task import PolicyInputs

NUM_ENVS = 8192
NUM_STEPS_PER_ENV = 24
HIDDEN_DIMS = (512, 256, 128)
INIT_STD = 1.0
PPO_CFG = dict(
    num_learning_epochs=5,
    num_mini_batches=4,
    clip_param=0.2,
    gamma=0.99,
    lam=0.95,
    value_loss_coef=1.0,
    entropy_coef=0.005,
    learning_rate=1.0e-3,
    max_grad_norm=1.0,
    use_clipped_value_loss=True,
    schedule="adaptive",
    desired_kl=0.01,
)
LOG_EVERY = 10
SUBMIT_EVERY = 200
TIME_SAFETY = 1.25  # an iteration is assumed to take up to this multiple of the slowest recent iteration


class DeployedPolicy(nn.Module):
    """Eight policy inputs -> features -> actor normalizer -> actor MLP (the Gaussian mean)."""

    def __init__(self, actor: GaussianActor) -> None:
        super().__init__()
        self.obs_normalizer = actor.obs_normalizer
        self.mlp = actor.mlp

    def forward(self, sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos, ref_root_quat,
                ref_root_lin_vel, ref_root_ang_vel):
        history, goal = supermimic_features(sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos,
                                            ref_root_quat, ref_root_lin_vel, ref_root_ang_vel)
        return self.mlp(self.obs_normalizer(torch.cat([history, goal], dim=-1)))


def actor_features(inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return torch.cat(supermimic_features(*inputs), dim=-1)


def train(ctx):
    device = ctx.device
    env = ctx.make_env(NUM_ENVS, reset_sampling="adaptive")
    num_envs = env.num_envs
    # Episodes start at random points of their time limit so that time-outs are spread over iterations.
    env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))

    obs = env.get_observations()
    inputs = PolicyInputs(env, noisy=True)
    actor_obs = actor_features(inputs.reset(obs))
    critic_obs = obs["critic"]

    actor = GaussianActor(actor_obs.shape[-1], task.ACTION_DIM, HIDDEN_DIMS, init_std=INIT_STD)
    critic = Critic(critic_obs.shape[-1], HIDDEN_DIMS)
    storage = RolloutStorage(num_envs, NUM_STEPS_PER_ENV, actor_obs.shape[-1], critic_obs.shape[-1],
                             task.ACTION_DIM, device)
    alg = PPO(actor, critic, storage, device=device, **PPO_CFG)
    alg.train_mode()
    deployed = DeployedPolicy(alg.actor)
    ctx.submit(deployed)  # every mark has a policy even if the first iteration is slow

    # Episode statistics, accumulated on the device and read only when logging.
    cur_return = torch.zeros(num_envs, device=device)
    cur_length = torch.zeros(num_envs, device=device)
    done_return = torch.zeros((), device=device)
    done_length = torch.zeros((), device=device)
    done_count = torch.zeros((), device=device)

    recent_times: list[float] = []
    submitted_marks: set[float] = set()
    it = 0
    while True:
        need = TIME_SAFETY * max(recent_times[-5:]) if recent_times else 0.0
        now = ctx.elapsed()
        mark = ctx.next_mark()
        if mark is not None and mark not in submitted_marks and now + need > mark:
            ctx.submit(deployed)
            submitted_marks.add(mark)
        if now + need > ctx.budget_s:
            break

        start = time.monotonic()
        with torch.inference_mode():
            for _ in range(NUM_STEPS_PER_ENV):
                actions = alg.act(actor_obs, critic_obs)
                obs, rewards, dones, extras = env.step(actions)
                actor_obs = actor_features(inputs.step(obs, dones))
                critic_obs = obs["critic"]
                alg.process_env_step(rewards, dones, extras.get("time_outs"))

                cur_return += rewards
                cur_length += 1
                ended = dones > 0
                done_return += torch.where(ended, cur_return, 0.0).sum()
                done_length += torch.where(ended, cur_length, 0.0).sum()
                done_count += ended.sum()
                cur_return.masked_fill_(ended, 0.0)
                cur_length.masked_fill_(ended, 0.0)
            alg.compute_returns(critic_obs)
        losses = alg.update()
        it += 1
        recent_times.append(time.monotonic() - start)

        if it % SUBMIT_EVERY == 0:
            ctx.submit(deployed)
        if it % LOG_EVERY == 0:
            n = max(done_count.item(), 1.0)
            ctx.log(
                iteration=it,
                mean_reward=done_return.item() / n,
                mean_episode_length=done_length.item() / n,
                episodes=int(done_count.item()),
                lr=alg.learning_rate,
                action_std=alg.actor.std_param.mean().item(),
                value_loss=losses["value_loss"],
                surrogate_loss=losses["surrogate_loss"],
                entropy=losses["entropy"],
                iteration_s=recent_times[-1],
            )
            done_return.zero_()
            done_length.zero_()
            done_count.zero_()

    ctx.submit(deployed)
