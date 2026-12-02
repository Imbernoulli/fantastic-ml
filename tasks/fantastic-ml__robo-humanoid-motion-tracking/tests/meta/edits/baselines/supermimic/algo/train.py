"""SuperMimic: one differentiable world model, policy improvement by backpropagation through imagined rollouts
with a critic bootstrap, return-based reset sampling (Liao et al., arXiv:2610.28480).

The package ``algo/supermimic`` is the authors' implementation. This file runs its training loop against the wall
clock and hands over the motion-tracking actor in the task's deployment interface.
"""

from __future__ import annotations

import os
import statistics
import sys
from collections import deque

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from algo.features import supermimic_features  # noqa: E402
from supermimic.runners.supermimic_runner import Ratio, SuperMimicRunner, SuperMimicRunnerCfg  # noqa: E402

NUM_ENVS = 4096  # simulator environments (paper Table A.5)
SUBMIT_EVERY = 500  # iterations between hand-overs
SUBMIT_LEAD_S = 2.0  # hand over this long before a mark
LOG_EVERY = 200


class DeployActor(nn.Module):
    """The motion encoder and shared decoder of the multi-encoder actor on the task's eight policy inputs."""

    def __init__(self, actor: nn.Module):
        super().__init__()
        self.obs_normalizer = actor.obs_normalizer
        self.goal_normalizer = actor.goal_normalizers["motion"]
        self.encoder = actor.encoders["motion"]
        self.decoder = actor.decoder

    def forward(self, sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos, ref_root_quat,
                ref_root_lin_vel, ref_root_ang_vel):
        _, goal = supermimic_features(sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos,
                                      ref_root_quat, ref_root_lin_vel, ref_root_ang_vel)
        z = torch.tanh(self.encoder(self.goal_normalizer(goal)))
        history_n = self.obs_normalizer(sensor)
        return self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))


class WallClockRunner(SuperMimicRunner):
    """The authors' runner; ``run`` is their loop with the iteration limit replaced by the wall-clock budget and
    without experiment tracking or checkpoint files."""

    def train_until(self, ctx) -> nn.Module:
        deploy = DeployActor(self.policy_learner.actor)
        ctx.submit(deploy)  # every mark has a policy even while the first iterations compile
        self.env.reset()
        self._seed_sim_history()
        should_train = Ratio(
            self.env.num_envs
            / self.cfg.wm.num_batches
            / self.cfg.wm.batch_size
            / self.cfg.wm.horizon
            * self.cfg.replay_ratio
        )
        step = 0
        updates = 0
        last_submit = 0
        handed_for = None
        recent = deque(maxlen=10)  # durations of the last iterations
        loss_dict: dict[str, torch.Tensor] = {}
        while True:
            t_iter = ctx.elapsed()
            self.step()
            for _ in range(should_train(step)):
                if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
                    continue
                data = (
                    self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
                    for _ in range(self.cfg.wm.num_batches)
                )
                loss_dict.update(self.world_model_learner.update(data))
                loss_dict.update(self.policy_learner.update())
                updates += 1
            step += 1
            now = ctx.elapsed()
            recent.append(now - t_iter)
            lead = SUBMIT_LEAD_S + 2.0 * max(recent)  # room for the hand-over and one more iteration
            mark = ctx.next_mark()
            due = mark is not None and mark != handed_for and mark - now < lead  # once for each mark
            if due or step - last_submit >= SUBMIT_EVERY:
                ctx.submit(deploy)
                last_submit = step
                if due:
                    handed_for = mark
            if step % LOG_EVERY == 0:
                values = {k.replace("/", "_"): float(v) for k, v in loss_dict.items()}
                if len(self.logger.rewbuffer) > 0:
                    values["mean_reward"] = statistics.mean(self.logger.rewbuffer)
                    values["mean_episode_length"] = statistics.mean(self.logger.lenbuffer)
                ctx.log(iteration=step, updates=updates, **values)
            if ctx.remaining() < lead:
                break
        return deploy


def train(ctx) -> nn.Module:
    cfg = SuperMimicRunnerCfg(
        actor_obs="proprio",  # the deployed actor reads the proprioceptive sensor ...
        history_length=10,  # ... over the last ten frames (paper App. A)
        sampling_mode="return",
    )
    env = ctx.make_env(NUM_ENVS, reset_sampling="external")  # the reset distribution is set by the return sampler
    runner = WallClockRunner(env=env, cfg=cfg, task_id="tracking", registry_name=None, device=ctx.device)
    return runner.train_until(ctx)
