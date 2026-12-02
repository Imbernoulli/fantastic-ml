"""Robot API of the bimanual insertion environment.

Every function takes the arm (0 or 1) as an argument.  Poses are expressed in the frame of
arm 0's base; quaternions are WXYZ.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from capx.envs.base import BaseEnv
from capx.integrations.base_api import ApiBase
from capx.integrations.franka.common import (
    extract_arm_joints,
    solve_ik_with_convergence,
    transform_pose_arm0_to_arm1,
)
from capx.integrations.motion.pyroki import init_pyroki


class FrankaBimanualInsertionApi(ApiBase):
    """Control of a pair of Franka arms that each carry an object fixed in the hand.

    Functions:
      - get_arm_pose(arm) -> (position, quaternion_wxyz)
      - get_held_object_pose(arm) -> (position, quaternion_wxyz)
      - move_arm(arm, position, quaternion_wxyz) -> None
      - move_arms(position0, quaternion0_wxyz, position1, quaternion1_wxyz) -> None
    """

    _JOINT_TOLERANCE = 0.01  # rad, norm over the 7 joints of an arm
    _MAX_STEPS = 150  # control steps one motion may take

    def __init__(self, env: BaseEnv) -> None:
        super().__init__(env)
        self.ik_solve_fn = init_pyroki()
        # Inverse-kinematics warm starts, one per arm (cleared when the environment resets).
        self.cfg_0: np.ndarray | None = None
        self.cfg_1: np.ndarray | None = None

    def functions(self) -> dict[str, Any]:
        return {
            "get_arm_pose": self.get_arm_pose,
            "get_held_object_pose": self.get_held_object_pose,
            "move_arm": self.move_arm,
            "move_arms": self.move_arms,
        }

    # ------------------------------ helpers ------------------------------

    @staticmethod
    def _check_arm(arm: int) -> int:
        if arm not in (0, 1):
            raise ValueError(f"arm must be 0 or 1, got {arm!r}")
        return int(arm)

    def _solve(self, arm: int, position: np.ndarray, quaternion_wxyz: np.ndarray) -> np.ndarray:
        """Joint positions (7,) that bring the arm's hand to the pose given in arm 0's base frame."""
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        norm = float(np.linalg.norm(quat))
        if not np.isfinite(norm) or norm < 1e-9 or not np.all(np.isfinite(pos)):
            raise ValueError("position and quaternion_wxyz must be finite and the quaternion non-zero")
        quat = quat / norm
        if arm == 1:
            pos, quat = transform_pose_arm0_to_arm1(pos, quat, self._env)
        prev = self.cfg_0 if arm == 0 else self.cfg_1
        if prev is None:
            # Start from where the arm is, so that the solution stays close to it.
            prev = np.concatenate([self._env.joint_positions(arm), [0.0]])
        cfg = solve_ik_with_convergence(self.ik_solve_fn, quat, pos, prev)
        if arm == 0:
            self.cfg_0 = cfg
        else:
            self.cfg_1 = cfg
        return extract_arm_joints(cfg)

    # ------------------------------ functions ------------------------------

    def get_arm_pose(self, arm: int) -> tuple[np.ndarray, np.ndarray]:
        """Get the current pose of one arm's hand.

        The hand is the last link of the arm; the object the arm carries is fixed to it.

        Args:
            arm: 0 or 1.

        Returns:
            position: (3,) XYZ in meters, in the frame of arm 0's base.
            quaternion_wxyz: (4,) WXYZ unit quaternion, in the frame of arm 0's base.
        """
        return self._env.hand_pose(self._check_arm(arm))

    def get_held_object_pose(self, arm: int) -> tuple[np.ndarray, np.ndarray]:
        """Get the current pose of the object fixed in one arm's hand.

        The object cannot move in the hand, so its pose follows from the arm's joint angles.
        Arm 0 carries the rod: position is the rod's centre and the z-axis of the orientation
        is the rod's long axis, pointing away from the hand. The rod is 0.26 m long.
        Arm 1 carries the plate: position is the centre of the plate's square opening
        (0.10 m wide) and the z-axis of the orientation is the opening's axis, the normal of
        the plate.

        Args:
            arm: 0 or 1.

        Returns:
            position: (3,) XYZ in meters, in the frame of arm 0's base.
            quaternion_wxyz: (4,) WXYZ unit quaternion, in the frame of arm 0's base.
        """
        return self._env.held_object_pose(self._check_arm(arm))

    def move_arm(self, arm: int, position: np.ndarray, quaternion_wxyz: np.ndarray) -> None:
        """Move one arm so that its hand reaches a pose; the other arm keeps its pose.

        The motion is solved by inverse kinematics from the arm's current joint angles and
        executed in joint space. It is not collision-checked, and a pose the arm cannot reach
        is approached as closely as the arm can: move in small steps and read the pose back.

        Args:
            arm: 0 or 1.
            position: (3,) target XYZ of the hand in meters, in the frame of arm 0's base.
            quaternion_wxyz: (4,) target WXYZ quaternion of the hand, in the frame of arm 0's base.

        Returns:
            None
        """
        arm = self._check_arm(arm)
        joints = self._solve(arm, position, quaternion_wxyz)
        if arm == 0:
            self._env.move_to_joints_blocking(
                joints, tolerance=self._JOINT_TOLERANCE, max_steps=self._MAX_STEPS
            )
        else:
            self._env.move_to_joints_blocking_arm1(
                joints, tolerance=self._JOINT_TOLERANCE, max_steps=self._MAX_STEPS
            )

    def move_arms(
        self,
        position0: np.ndarray,
        quaternion0_wxyz: np.ndarray,
        position1: np.ndarray,
        quaternion1_wxyz: np.ndarray,
    ) -> None:
        """Move both arms at the same time so that each hand reaches its pose.

        Same motion as move_arm, for arm 0 and arm 1 together; not collision-checked.

        Args:
            position0: (3,) target XYZ of arm 0's hand in meters, in the frame of arm 0's base.
            quaternion0_wxyz: (4,) target WXYZ quaternion of arm 0's hand.
            position1: (3,) target XYZ of arm 1's hand in meters, in the frame of arm 0's base.
            quaternion1_wxyz: (4,) target WXYZ quaternion of arm 1's hand.

        Returns:
            None
        """
        joints0 = self._solve(0, position0, quaternion0_wxyz)
        joints1 = self._solve(1, position1, quaternion1_wxyz)
        self._env.move_to_joints_blocking_both(
            joints0, joints1, tolerance=self._JOINT_TOLERANCE, max_steps=self._MAX_STEPS
        )


__all__ = ["FrankaBimanualInsertionApi"]
