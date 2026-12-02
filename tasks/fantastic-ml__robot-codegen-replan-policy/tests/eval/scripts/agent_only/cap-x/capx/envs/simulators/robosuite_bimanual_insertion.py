"""Low-level Robosuite environment with a pair of Franka arms facing each other.

Arm 0 carries a rod and arm 1 carries a plate with a square opening; both objects are fixed in the
hands (the arms have no grippers).  The task is done when the rod passes through the opening.
The environment is Robosuite's own bimanual insertion scene, driven with the joint-position
controller the other Robosuite environments of this package use.

Frames: every pose this environment reports is expressed in the frame of arm 0's base.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import robosuite as suite
import viser.transforms as vtf
from robosuite.controllers.composite.composite_controller_factory import (
    load_composite_controller_config,
)

from capx.envs.simulators.robosuite_base import RobosuiteBaseEnv

# Robosuite's name for the scene (its bimanual insertion environment).
_ROBOSUITE_ENV_NAME = "TwoArmPegInHole"


class FrankaRobosuiteBimanualInsertionLowLevel(RobosuiteBaseEnv):
    """Robosuite bimanual insertion scene with a joint-position interface for each arm."""

    _SUBSAMPLE_RATE = 2
    _ACTION_SLICE = 0  # the action holds the joint targets of both arms and nothing else

    ROD_LENGTH = 0.26  # metres, end to end
    OPENING_WIDTH = 0.10  # metres, side of the square opening
    # Centre of the opening in the plate's own frame (the plate lies in its x-y plane).
    _OPENING_IN_PLATE = np.array([0.11, 0.0, 0.0], dtype=np.float64)

    def __init__(
        self,
        controller_cfg: str = "capx/integrations/robosuite/controllers/config/robots/panda_joint_ctrl2.json",
        max_steps: int = 4000,
        seed: int | None = None,
        viser_debug: bool = False,
        privileged: bool = False,
        enable_render: bool = False,
    ) -> None:
        super().__init__(
            controller_cfg=controller_cfg,
            max_steps=max_steps,
            seed=seed,
            viser_debug=False,
            privileged=privileged,
            enable_render=enable_render,
        )
        # A camera that sees both arms from the side.
        self.save_camera_name = "frontview"
        self.render_camera_names = [self.save_camera_name]

        controller = load_composite_controller_config(controller=self.controller_cfg)
        common: dict[str, Any] = dict(
            robots=["Panda", "Panda"],
            env_configuration="opposed",
            renderer="mujoco",
            camera_heights=self._render_height,
            camera_widths=self._render_width,
            controller_configs=[controller, controller],
            horizon=max_steps,
            ignore_done=True,
        )
        if privileged and not enable_render:
            self.render_camera_names = []
            self.robosuite_env = suite.make(
                _ROBOSUITE_ENV_NAME,
                use_camera_obs=False,
                has_renderer=False,
                has_offscreen_renderer=False,
                camera_names=self.render_camera_names,
                **common,
            )
        else:
            self.robosuite_env = suite.make(
                _ROBOSUITE_ENV_NAME,
                has_renderer=False,
                has_offscreen_renderer=True,
                camera_names=self.render_camera_names,
                camera_depths=True,
                **common,
            )

        model = self.robosuite_env.sim.model
        self._base_ids = [model.body_name2id("robot0_base"), model.body_name2id("robot1_base")]
        self._hand_ids = [
            model.body_name2id("robot0_right_hand"),
            model.body_name2id("robot1_right_hand"),
        ]
        # The held object is the body fixed to the hand that is not part of the (empty) gripper.
        self._object_ids = [self._held_body(model, hand) for hand in self._hand_ids]
        self._joints = [np.zeros(7, dtype=np.float64), np.zeros(7, dtype=np.float64)]
        self._object_in_hand: list[vtf.SE3 | None] = [None, None]
        self._refresh_base_frames()

    # ----------------------------- frames -----------------------------

    @staticmethod
    def _held_body(model: Any, hand_id: int) -> int:
        held = [
            body
            for body in range(model.nbody)
            if model.body_parentid[body] == hand_id
            and not model.body_id2name(body).startswith("gripper")
        ]
        if len(held) != 1:
            raise RuntimeError(f"expected one object fixed to hand body {hand_id}, found {len(held)}")
        return held[0]

    def _body_pose_world(self, body_id: int) -> vtf.SE3:
        data = self.robosuite_env.sim.data
        return vtf.SE3(wxyz_xyz=np.concatenate([data.xquat[body_id], data.xpos[body_id]]))

    def _refresh_base_frames(self) -> None:
        data = self.robosuite_env.sim.data
        self.base_link_wxyz_xyz_0 = np.concatenate(
            [data.xquat[self._base_ids[0]], data.xpos[self._base_ids[0]]]
        )
        self.base_link_wxyz_xyz_1 = np.concatenate(
            [data.xquat[self._base_ids[1]], data.xpos[self._base_ids[1]]]
        )
        # The camera helpers of the base class express camera poses in this frame.
        self.base_link_wxyz_xyz = self.base_link_wxyz_xyz_0

    def _check_arm(self, arm: int) -> int:
        if arm not in (0, 1):
            raise ValueError(f"arm must be 0 or 1, got {arm!r}")
        return int(arm)

    def hand_pose(self, arm: int) -> tuple[np.ndarray, np.ndarray]:
        """Pose of an arm's hand in the frame of arm 0's base: (position, quaternion_wxyz)."""
        arm = self._check_arm(arm)
        pose = vtf.SE3(wxyz_xyz=self.base_link_wxyz_xyz_0).inverse() @ self._body_pose_world(
            self._hand_ids[arm]
        )
        return (
            np.asarray(pose.translation(), dtype=np.float64),
            np.asarray(pose.rotation().wxyz, dtype=np.float64),
        )

    def held_object_pose(self, arm: int) -> tuple[np.ndarray, np.ndarray]:
        """Pose of the object fixed in an arm's hand, in the frame of arm 0's base.

        The object does not move in the hand, so the pose is the hand's pose (the arm's joint
        state) composed with a transform that is fixed at reset.  Arm 0: the rod's centre, long
        axis along the returned z-axis.  Arm 1: the centre of the plate's opening, the opening's
        axis (the normal of the plate) along the returned z-axis.
        """
        arm = self._check_arm(arm)
        offset = self._object_in_hand[arm]
        if offset is None:
            raise RuntimeError("the environment has not been reset")
        position, quaternion_wxyz = self.hand_pose(arm)
        pose = (
            vtf.SE3.from_rotation_and_translation(vtf.SO3(wxyz=quaternion_wxyz), position) @ offset
        )
        return (
            np.asarray(pose.translation(), dtype=np.float64),
            np.asarray(pose.rotation().wxyz, dtype=np.float64),
        )

    # ----------------------------- control -----------------------------

    def _build_action(self) -> np.ndarray:
        return np.concatenate([self._joints[0], self._joints[1]])

    def _step_once(self) -> None:
        self._do_robosuite_step(self._build_action())
        if self._record_frames and self._sim_step_count % self._subsample_rate == 0:
            self._record_frame()
        self._sim_step_count += 1

    def joint_positions(self, arm: int) -> np.ndarray:
        """Current joint positions (7,) of an arm, read from the simulator state."""
        arm = self._check_arm(arm)
        robot = self.robosuite_env.robots[arm]
        return np.array(
            self.robosuite_env.sim.data.qpos[robot._ref_joint_pos_indexes], dtype=np.float64
        )

    def _joint_error(self) -> float:
        return max(
            float(np.linalg.norm(self.joint_positions(arm) - self._joints[arm])) for arm in (0, 1)
        )

    def _move_blocking(self, tolerance: float, max_steps: int) -> None:
        steps = 0
        while steps < max_steps and self._joint_error() >= tolerance:
            self._step_once()
            steps += 1

    def move_to_joints_blocking(
        self, joints: np.ndarray, *, tolerance: float = 0.02, max_steps: int = 100
    ) -> None:
        """Move arm 0 to the joint positions (7,), arm 1 holding its target."""
        self._joints[0] = np.asarray(joints, dtype=np.float64).reshape(7)
        self._move_blocking(tolerance, max_steps)

    def move_to_joints_blocking_arm1(
        self, joints: np.ndarray, *, tolerance: float = 0.02, max_steps: int = 100
    ) -> None:
        """Move arm 1 to the joint positions (7,), arm 0 holding its target."""
        self._joints[1] = np.asarray(joints, dtype=np.float64).reshape(7)
        self._move_blocking(tolerance, max_steps)

    def move_to_joints_blocking_both(
        self,
        joints0: np.ndarray,
        joints1: np.ndarray,
        *,
        tolerance: float = 0.02,
        max_steps: int = 100,
    ) -> None:
        """Move both arms to their joint positions (7,) each, at the same time."""
        self._joints[0] = np.asarray(joints0, dtype=np.float64).reshape(7)
        self._joints[1] = np.asarray(joints1, dtype=np.float64).reshape(7)
        self._move_blocking(tolerance, max_steps)

    def move_to_joints_non_blocking(self, joints: np.ndarray) -> None:
        self._joints[0] = np.asarray(joints, dtype=np.float64).reshape(7)
        self._step_once()

    # ----------------------------- episode -----------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.robosuite_env.reset()
        self._step_count = 0
        self._sim_step_count = 0

        self._joints = [self.joint_positions(0), self.joint_positions(1)]
        # Let the arms settle on their targets.
        for _ in range(10):
            self._do_robosuite_step(self._build_action())

        self._refresh_base_frames()
        opening_in_plate = vtf.SE3.from_rotation_and_translation(
            vtf.SO3.identity(), self._OPENING_IN_PLATE
        )
        for arm, extra in ((0, vtf.SE3.identity()), (1, opening_in_plate)):
            hand = self._body_pose_world(self._hand_ids[arm])
            obj = self._body_pose_world(self._object_ids[arm]) @ extra
            self._object_in_hand[arm] = hand.inverse() @ obj

        obs = self.get_observation()
        info = {
            "task_prompt": "Bring the rod held by arm 0 through the opening of the plate held by arm 1. Quaternions are WXYZ."
        }
        return obs, info

    def compute_reward(self) -> float:
        return float(self.robosuite_env.reward())

    def task_completed(self) -> bool:
        return bool(self.robosuite_env._check_success())

    def get_observation(self) -> dict[str, Any]:
        robosuite_obs = self.robosuite_env._get_observations()
        self._process_camera_observations(robosuite_obs)
        for arm in (0, 1):
            position, quaternion_wxyz = self.hand_pose(arm)
            robosuite_obs[f"arm{arm}_joint_pos"] = np.asarray(
                robosuite_obs[f"robot{arm}_joint_pos"], dtype=np.float64
            )
            robosuite_obs[f"arm{arm}_hand_pose"] = np.concatenate([position, quaternion_wxyz])
        return robosuite_obs

    def _update_viser_server(self) -> None:  # no viser view for this environment
        return None


__all__ = ["FrankaRobosuiteBimanualInsertionLowLevel"]
