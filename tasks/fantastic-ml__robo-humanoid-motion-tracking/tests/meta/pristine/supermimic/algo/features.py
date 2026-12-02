"""Policy features in the SuperMimic layout, computed from the eight inputs of a deployed policy.

``history`` [B, 930]: the ten sensor frames, oldest first, flattened.
``goal``    [B, 640]: ten reference frames spaced five steps apart, starting at the current frame: per frame the
            reference joint positions and velocities (580 values in all), then for the same frames the reference
            root orientation relative to the robot's current root orientation as the first two columns of the
            rotation matrix (60 values).

This equals what the reference environment's ``goal`` observation group gives without its relative-position
block, so a network trained on environment observations can be deployed on these features.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul

from tracklab import task

GOAL_FRAMES = 10
GOAL_STRIDE = 5
HISTORY_DIM = task.HISTORY * task.SENSOR_DIM
GOAL_DIM = GOAL_FRAMES * (2 * task.NUM_JOINTS + 6)


def supermimic_features(
    sensor: torch.Tensor,
    root_quat: torch.Tensor,
    ref_joint_pos: torch.Tensor,
    ref_joint_vel: torch.Tensor,
    ref_root_pos: torch.Tensor,
    ref_root_quat: torch.Tensor,
    ref_root_lin_vel: torch.Tensor,
    ref_root_ang_vel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = sensor.shape[0]
    first, last = task.REF_NOW, task.REF_NOW + GOAL_STRIDE * GOAL_FRAMES
    q = ref_joint_pos[:, first:last:GOAL_STRIDE]
    qd = ref_joint_vel[:, first:last:GOAL_STRIDE]
    content = torch.cat([q, qd], dim=-1).reshape(batch, -1)
    target_quat = ref_root_quat[:, first:last:GOAL_STRIDE]
    robot_quat = root_quat[:, -1:].expand(batch, GOAL_FRAMES, 4)
    rel_quat = quat_mul(quat_inv(robot_quat.reshape(-1, 4)), target_quat.reshape(-1, 4))
    rel_ori = matrix_from_quat(rel_quat)[..., :2].flatten(-2, -1).reshape(batch, -1)
    return sensor.flatten(start_dim=1), torch.cat([content, rel_ori], dim=-1)
