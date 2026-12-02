"""The policy in the task's deployment interface: a function of the eight policy inputs.

The policy network reads a history of observations (:meth:`algo.mdp.MDP.obs`: q - q0 - offset, qd, root angular
velocity, projected gravity, previous action, reference-relative root orientation) and a goal of the next K reference
frames (:meth:`algo.motion.MotionLib.goal`). Both are computed here from the eight inputs:

* the task's sensor frame holds the first five observation terms in another order;
* the reference window ``ref_*`` is centred on the command frame c at index ``REF_NOW``; the robot's current frame in
  the convention of :mod:`algo.env` is f = c - 1, so history slot k (oldest first) belongs to reference frame
  c - 10 + k = window index k, and the K future frames f + 1 ... f + K are window indices ``REF_NOW`` ...
  ``REF_NOW + K - 1``. The window is clamped to the clip exactly as the motion library clamps its frames.

The networks run in single precision, without autocast.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from tracklab import task

from algo.networks import Policy
from algo.rotations import mat_to_6d, mm3, mv3, quat_to_mat, yaw_mat


class DeployedPolicy(nn.Module):
    def __init__(self, pi: Policy, num_joints: int, goal_frames: int):
        """``pi`` is shared, not copied: the module follows the policy it wraps until it is handed over."""
        super().__init__()
        assert pi.hist == task.HISTORY and goal_frames <= task.REF_FUTURE + 1
        assert task.SENSOR_TERM_WIDTHS == (3, 3, num_joints, num_joints, num_joints)
        self.pi = pi
        self.J, self.K = num_joints, goal_frames

    def features(self, sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos, ref_root_quat,
                 ref_root_lin_vel, ref_root_ang_vel) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Observation history (B, 10, obs_dim) and goal (B, goal_dim) of the policy network."""
        J, K, H, now = self.J, self.K, task.HISTORY, task.REF_NOW
        # sensor frame: projected gravity, angular velocity, joint positions (relative, with encoder offset),
        # joint velocities, previous action
        g_b, ang_vel, q, qd, a_prev = sensor.split((3, 3, J, J, J), -1)
        Rt = quat_to_mat(root_quat).transpose(-1, -2)
        rel = mat_to_6d(mm3(Rt, quat_to_mat(ref_root_quat[:, now - H : now])))
        obs_hist = torch.cat((q, qd, ang_vel, g_b, a_prev, rel), -1)

        cur, fut = now - 1, slice(now, now + K)
        R_fut = quat_to_mat(ref_root_quat[:, fut])
        Rt_fut = R_fut.transpose(-1, -2)
        Ht = yaw_mat(quat_to_mat(ref_root_quat[:, cur])).transpose(-1, -2).unsqueeze(1)
        dp = mv3(Ht, ref_root_pos[:, fut] - ref_root_pos[:, cur : cur + 1])
        rot = mat_to_6d(mm3(Ht, R_fut))
        feats = torch.cat(
            (dp, rot, mv3(Rt_fut, ref_root_lin_vel[:, fut]), mv3(Rt_fut, ref_root_ang_vel[:, fut]),
             ref_joint_pos[:, fut], ref_joint_vel[:, fut] * 0.1), -1
        )  # fmt: skip
        return obs_hist, feats.flatten(1)

    def forward(self, sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos, ref_root_quat,
                ref_root_lin_vel, ref_root_ang_vel) -> torch.Tensor:  # fmt: skip
        obs_hist, goal = self.features(sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos, ref_root_quat,
                                       ref_root_lin_vel, ref_root_ang_vel)  # fmt: skip
        pi = self.pi
        o = pi.obs_norm(obs_hist).flatten(-2)
        z = torch.tanh(pi.enc(pi.goal_norm(goal)))
        a = pi.dec(torch.cat((z, o), -1))
        if pi.ref_off is not None:
            q_ref = goal[..., pi.ref_off : pi.ref_off + a.shape[-1]]
            a = a + (q_ref - pi.ref_q0) / pi.ref_alpha
        return a
