"""The deployed policy: the actor on features computed from the eight policy inputs.

The features are those of the training environment (``algo.env``), rebuilt from the task's inputs: the sensor
history in the actor's layout and scaling, the reference-intrinsic features of the ten reference frames from the
robot's current frame on, and the orientation of the reference root in the robot's root frame. With residual
actions the actor's output is an offset to the joint angles of the reference frame the step is rewarded against;
the module returns the task's action (setpoint = default pose + action scale * action), and converts the previous
actions of the sensor history back to the actor's offsets.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from algo.env import FUTURE, SCALE_ANG_VEL, SCALE_JOINT_VEL, goal_features, quat_to_columns
from algo.nets import Actor
from tracklab import diffsim, task

NOW = task.REF_NOW  # index of the frame the step is rewarded against; the robot is at the frame before it


class DeployedPolicy(nn.Module):
    def __init__(self, actor: Actor, default_joint_pos: torch.Tensor, action_scale: torch.Tensor, residual: bool):
        super().__init__()
        self.actor = actor
        self.residual = residual
        self.register_buffer("q0", default_joint_pos.clone())
        self.register_buffer("scale", action_scale.clone())

    def features(self, sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos, ref_root_quat,
                 ref_root_lin_vel, ref_root_ang_vel):
        batch = sensor.shape[0]
        gravity, ang_vel = sensor[..., 0:3], sensor[..., 3:6]
        joint_pos, joint_vel, prev = sensor[..., 6:35], sensor[..., 35:64], sensor[..., 64:93]
        if self.residual:
            # row k of the history is the observation k - 9 steps ago; the action before it was an offset to the
            # reference frame of window index k. Rows copied at a reset carry a zero previous action and keep it.
            base = (ref_joint_pos[:, : task.HISTORY] - self.q0) / self.scale
            fresh = (prev == 0).all(-1, keepdim=True)
            prev = torch.where(fresh, prev, prev - base)
        hist = torch.cat([joint_pos, joint_vel * SCALE_JOINT_VEL, ang_vel * SCALE_ANG_VEL, gravity, prev], -1)
        window = slice(NOW - 1, NOW - 1 + FUTURE)
        goal = goal_features(ref_joint_pos[:, window], ref_joint_vel[:, window], ref_root_pos[:, window],
                             ref_root_quat[:, window], ref_root_lin_vel[:, window], ref_root_ang_vel[:, window],
                             self.q0)
        robot = root_quat[:, -1]
        anchor = quat_to_columns(diffsim.quat_multiply(diffsim.quat_conjugate(robot), ref_root_quat[:, NOW - 1]))
        return hist.reshape(batch, -1), goal.reshape(batch, -1), anchor

    def forward(self, sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos, ref_root_quat,
                ref_root_lin_vel, ref_root_ang_vel):
        hist, goal, anchor = self.features(sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos,
                                           ref_root_quat, ref_root_lin_vel, ref_root_ang_vel)
        action = self.actor(hist, goal, anchor)
        if self.residual:
            action = action + (ref_joint_pos[:, NOW] - self.q0) / self.scale
        return action
