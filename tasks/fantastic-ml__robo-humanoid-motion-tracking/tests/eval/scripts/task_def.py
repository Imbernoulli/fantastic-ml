"""The fixed tracking task: reference simulation, motion library, and the inputs of a deployed policy.

Robot: Unitree G1, 29 actuated joints, 50 Hz control (4 physics steps of 5 ms), simulated with MuJoCo Warp.
The task definition below is the SuperMimic motion-tracking interface (Liao et al., arXiv:2610.28480, App. A),
which follows the BeyondMimic formulation (Liao et al., arXiv:2508.08241): the tracking reward without the
self-collision penalty, joint-limit weight -2, termination on root height / tilt error only, and domain
randomization over foot friction, joint calibration offsets and the torso centre of mass. Evaluation runs a
deployed policy in exactly this simulation.

A deployed policy is a stateless function of eight tensors (``POLICY_INPUTS``):

  sensor            [B, 10, 93]  proprioceptive frames, oldest first, newest last. Per frame: projected gravity (3),
                                 base angular velocity (3), joint positions relative to the default pose (29),
                                 joint velocities (29), previous action (29).
  root_quat         [B, 10, 4]   orientation of the robot's root (pelvis) in the world frame, (w, x, y, z), for the
                                 same ten steps.
  ref_joint_pos     [B, 61, 29]  reference motion around the current frame c of the clip being tracked: frames
  ref_joint_vel     [B, 61, 29]  c-10 ... c+50, clamped to the clip's first / last frame. Index REF_NOW (= 10) is
  ref_root_pos      [B, 61, 3]   frame c: the frame the robot is rewarded against at the end of the control step
  ref_root_quat     [B, 61, 4]   that the returned action starts (the simulation then advances to c+1).
  ref_root_lin_vel  [B, 61, 3]   Root quantities are in the world frame; positions are relative to the
  ref_root_ang_vel  [B, 61, 3]   environment origin.

and returns ``action [B, 29]``: the joint position setpoint is ``default_joint_pos + action_scale * action``.
"""

from __future__ import annotations

import dataclasses
import json
import os
from typing import cast

import mjlab.envs.mdp as mdp
import mujoco_warp as mjwarp
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sim import SimulationCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.lab_api.math import matrix_from_quat, subtract_frame_transforms
from mjlab.utils.noise import UniformNoiseCfg as Unoise

# ---------------------------------------------------------------------------------------------------------
# Interface constants
# ---------------------------------------------------------------------------------------------------------
NUM_JOINTS = 29
ACTION_DIM = 29
SENSOR_DIM = 93
HISTORY = 10
REF_PAST = 10
REF_FUTURE = 50
REF_NOW = REF_PAST
REF_FRAMES = REF_PAST + 1 + REF_FUTURE
CONTROL_DT = 0.02
FULL_STATE_DIM = 13 + 2 * NUM_JOINTS

POLICY_INPUTS = (
    ("sensor", (HISTORY, SENSOR_DIM)),
    ("root_quat", (HISTORY, 4)),
    ("ref_joint_pos", (REF_FRAMES, NUM_JOINTS)),
    ("ref_joint_vel", (REF_FRAMES, NUM_JOINTS)),
    ("ref_root_pos", (REF_FRAMES, 3)),
    ("ref_root_quat", (REF_FRAMES, 4)),
    ("ref_root_lin_vel", (REF_FRAMES, 3)),
    ("ref_root_ang_vel", (REF_FRAMES, 3)),
)

# Uniform sensor-noise half widths per sensor term, in the order of the sensor frame.
SENSOR_NOISE_HALF_WIDTHS: dict[str, float] = {
    "projected_gravity": 0.05,
    "base_ang_vel": 0.2,
    "joint_pos": 0.01,
    "joint_vel": 0.5,
    "actions": 0.0,
}
SENSOR_TERM_WIDTHS = (3, 3, NUM_JOINTS, NUM_JOINTS, ACTION_DIM)

DEFAULT_MOTION_DIR = "/data/motions/library"

# ---------------------------------------------------------------------------------------------------------
# Goal window of the reference environment's "goal" observation group (SuperMimic layout)
# ---------------------------------------------------------------------------------------------------------
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5
GOAL_REL_POS_DIM = 3 * NUM_GOAL_FRAMES
GOAL_REL_ORI_DIM = 6 * NUM_GOAL_FRAMES


def quat_to_rot6d(quat: torch.Tensor) -> torch.Tensor:
    mat = matrix_from_quat(quat)
    return mat[..., :2].flatten(-2, -1)


def goal_window_indices(motion, motion_times: torch.Tensor) -> torch.Tensor:
    clip = torch.searchsorted(motion.motion_ends, motion_times, right=True)
    clip = clip.clamp(max=motion.motion_ends.numel() - 1)
    last_valid = motion.motion_ends[clip] - 1
    offsets = torch.arange(NUM_GOAL_FRAMES, device=motion_times.device) * GOAL_FRAME_STRIDE
    return torch.minimum(motion_times[:, None] + offsets, last_valid[:, None])


def motion_goal_window(motion, motion_times: torch.Tensor) -> torch.Tensor:
    idx = goal_window_indices(motion, motion_times)
    frames = torch.cat([motion.joint_pos[idx], motion.joint_vel[idx]], dim=-1)
    return frames.reshape(frames.shape[0], -1)


def motion_anchor_window(motion, motion_times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    idx = goal_window_indices(motion, motion_times)
    return motion.root_pos_w[idx], motion.root_quat_w[idx]


def assemble_anchor_window(
    root_pos: torch.Tensor, root_quat: torch.Tensor, target_pos: torch.Tensor, target_quat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    num_envs, num_frames = target_pos.shape[:2]
    root_pos = root_pos[:, None, :].expand(num_envs, num_frames, 3).reshape(-1, 3)
    root_quat = root_quat[:, None, :].expand(num_envs, num_frames, 4).reshape(-1, 4)
    rel_pos, rel_ori_w = subtract_frame_transforms(
        root_pos, root_quat, target_pos.reshape(-1, 3), target_quat.reshape(-1, 4)
    )
    rel_pos = rel_pos.reshape(num_envs, -1)
    rel_ori = quat_to_rot6d(rel_ori_w).reshape(num_envs, -1)
    return rel_pos, rel_ori


# ---------------------------------------------------------------------------------------------------------
# Reference environment configuration
# ---------------------------------------------------------------------------------------------------------
_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _make_asset_obs_fn(attr_name: str, *, subtract_origins: bool = False):
    def fn(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        val = getattr(asset.data, attr_name)
        return val - env.scene.env_origins if subtract_origins else val

    return fn


root_pos = _make_asset_obs_fn("root_link_pos_w", subtract_origins=True)
root_ori = _make_asset_obs_fn("root_link_quat_w")
root_lin_vel = _make_asset_obs_fn("root_link_lin_vel_w")
root_ang_vel = _make_asset_obs_fn("root_link_ang_vel_w")
joint_pos = _make_asset_obs_fn("joint_pos")
joint_vel = _make_asset_obs_fn("joint_vel")


def motion_command_window(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    return motion_goal_window(command.motion, command.time_steps)


def _motion_anchor_rel(env: ManagerBasedRlEnv, command_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    target_pos, target_quat = motion_anchor_window(command.motion, command.time_steps)
    target_pos = target_pos + env.scene.env_origins[:, None, :]
    return assemble_anchor_window(
        command.robot_anchor_pos_w, command.robot_anchor_quat_w, target_pos, target_quat
    )


def motion_anchor_pos_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    return _motion_anchor_rel(env, command_name)[0]


def motion_anchor_ori_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    return _motion_anchor_rel(env, command_name)[1]


def _add_term(terms: dict[str, ObservationTermCfg], name: str, func, **params) -> None:
    half = SENSOR_NOISE_HALF_WIDTHS[name]
    kwargs: dict = {"func": func}
    if params:
        kwargs["params"] = params
    if half > 0:
        kwargs["noise"] = Unoise(n_min=-half, n_max=half)
    terms[name] = ObservationTermCfg(**kwargs)


def _sensor_actor_group() -> ObservationGroupCfg:
    terms: dict[str, ObservationTermCfg] = {}
    _add_term(terms, "projected_gravity", mdp.projected_gravity)
    _add_term(terms, "base_ang_vel", mdp.builtin_sensor, sensor_name="robot/imu_ang_vel")
    _add_term(terms, "joint_pos", mdp.joint_pos_rel, biased=True)
    _add_term(terms, "joint_vel", mdp.joint_vel_rel)
    _add_term(terms, "actions", mdp.last_action)
    return ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=False)


def _goal_obs_group() -> ObservationGroupCfg:
    return ObservationGroupCfg(
        terms={
            "command": ObservationTermCfg(func=motion_command_window),
            "motion_anchor_pos_b": ObservationTermCfg(func=motion_anchor_pos_b),
            "motion_anchor_ori_b": ObservationTermCfg(func=motion_anchor_ori_b),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


@dataclasses.dataclass(kw_only=True)
class QuietSimulationCfg(SimulationCfg):
    """The task's simulation settings without the console line the solver prints for every world and substep in
    which it stops at its iteration limit. The physics is the same."""

    def apply_wp_opt(self, wp_opt) -> None:
        super().apply_wp_opt(wp_opt)
        silent = int(mjwarp.OverflowType.ITERATIONS | mjwarp.OverflowType.LS_ITERATIONS)
        wp_opt.warn_overflow = int(wp_opt.warn_overflow) & ~silent


def reference_env_cfg() -> ManagerBasedRlEnvCfg:
    """The task as a training environment configuration.

    Observation groups: ``actor`` (the noise-free sensor frame, 93), ``goal`` (ten reference frames spaced five
    steps apart: joint positions and velocities, then the reference root position and orientation relative to
    the robot's root; 670), ``full_state`` (root position, root quaternion, joint positions, root linear and
    angular velocity, joint velocities; 71) and ``critic`` (the BeyondMimic privileged group).
    """
    cfg = unitree_g1_flat_tracking_env_cfg(play=False)
    cfg.commands["motion"].anchor_body_name = "pelvis"
    cfg.observations["actor"] = _sensor_actor_group()
    cfg.observations["full_state"] = ObservationGroupCfg(
        terms={
            "root_pos": ObservationTermCfg(func=root_pos),
            "root_ori": ObservationTermCfg(func=root_ori),
            "joint_pos": ObservationTermCfg(func=joint_pos),
            "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
            "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
            "joint_vel": ObservationTermCfg(func=joint_vel),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    cfg.observations["goal"] = _goal_obs_group()
    cfg.events = {
        name: term for name, term in cfg.events.items() if name in {"foot_friction", "base_com", "encoder_bias"}
    }
    cfg.rewards.pop("self_collisions", None)
    cfg.rewards["joint_limit"].weight = -2.0
    cfg.terminations.pop("ee_body_pos", None)
    cfg.sim = QuietSimulationCfg(**{f.name: getattr(cfg.sim, f.name) for f in dataclasses.fields(cfg.sim)})
    return cfg


def max_step_reward(cfg: ManagerBasedRlEnvCfg | None = None) -> float:
    """Largest reward of one control step: the positive reward weights times the control period."""
    cfg = cfg or reference_env_cfg()
    return CONTROL_DT * sum(term.weight for term in cfg.rewards.values() if term.weight > 0.0)


def make_env(
    num_envs: int,
    *,
    device: str = "cuda:0",
    seed: int = 0,
    motion_dir: str | None = None,
    reset_sampling: str = "uniform",
    pushes: bool = False,
) -> RslRlVecEnvWrapper:
    """A training environment of the task.

    ``reset_sampling``: how episode start frames are drawn from the motion library: ``"uniform"``,
    ``"adaptive"`` (failure-driven, BeyondMimic) or ``"external"`` (a per-bin distribution set with
    ``env.unwrapped.command_manager.get_term("motion").set_sampling_distribution(probs)``).
    ``pushes``: BeyondMimic's random root-velocity pushes every 1-3 s during training.
    """
    if reset_sampling not in ("uniform", "adaptive", "external"):
        raise ValueError(f"reset_sampling must be uniform, adaptive or external, got {reset_sampling!r}")
    cfg = reference_env_cfg()
    cfg.seed = int(seed)
    cfg.scene.num_envs = int(num_envs)
    command = cfg.commands["motion"]
    command.motion_file = motion_dir or os.environ.get("TRACK_MOTION_DIR", DEFAULT_MOTION_DIR)
    command.sampling_mode = reset_sampling
    command.debug_vis = False
    if pushes:
        cfg.events["push_robot"] = make_tracking_env_cfg().events["push_robot"]
    return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))


# ---------------------------------------------------------------------------------------------------------
# Motion library
# ---------------------------------------------------------------------------------------------------------
MOTION_FIELDS = ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w")


class MotionLibrary:
    """The packed motion library as tensors: one row per 50 Hz frame, clips concatenated.

    ``joint_pos`` / ``joint_vel`` [T, 29], ``root_pos_w`` [T, 3], ``root_quat_w`` [T, 4] (w, x, y, z),
    ``root_lin_vel_w`` / ``root_ang_vel_w`` [T, 3]; ``clip_start`` / ``clip_end`` [C] (end exclusive);
    ``clip_of_frame`` [T]; ``names`` (C clip names).
    """

    def __init__(self, arrays: dict[str, torch.Tensor], motion_ends: torch.Tensor, names: list[str]):
        for name in MOTION_FIELDS:
            setattr(self, name, arrays[name])
        self.clip_end = motion_ends.to(torch.long)
        self.clip_start = torch.cat([torch.zeros(1, dtype=torch.long, device=motion_ends.device), self.clip_end[:-1]])
        self.num_frames = int(self.clip_end[-1])
        self.num_clips = int(self.clip_end.numel())
        lengths = self.clip_end - self.clip_start
        self.clip_of_frame = torch.repeat_interleave(
            torch.arange(self.num_clips, device=motion_ends.device), lengths
        )
        self.names = list(names)

    @classmethod
    def load(cls, motion_dir: str | None = None, device: str = "cpu") -> "MotionLibrary":
        root = motion_dir or os.environ.get("TRACK_MOTION_DIR", DEFAULT_MOTION_DIR)
        arrays = {
            name: torch.from_numpy(np.load(os.path.join(root, f"{name}.npy"))).to(device=device, dtype=torch.float32)
            for name in MOTION_FIELDS
        }
        ends = torch.from_numpy(np.load(os.path.join(root, "motion_ends.npy"))).to(device)
        names_path = os.path.join(root, "motion_names.json")
        if os.path.exists(names_path):
            with open(names_path) as fh:
                names = json.load(fh)
        else:
            names = [f"clip_{i}" for i in range(int(ends.numel()))]
        return cls(arrays, ends, names)

    @classmethod
    def from_env(cls, env) -> "MotionLibrary":
        """The library a reference environment tracks (shares the environment's tensors)."""
        motion = env.unwrapped.command_manager.get_term("motion").motion
        arrays = {name: getattr(motion, name) for name in MOTION_FIELDS}
        return cls(arrays, motion.motion_ends, list(motion.motion_names))

    def window_indices(self, frames: torch.Tensor) -> torch.Tensor:
        """Frame indices ``frames - REF_PAST ... frames + REF_FUTURE`` clamped to each frame's clip, [B, 61]."""
        clip = self.clip_of_frame[frames]
        lo = self.clip_start[clip][:, None]
        hi = (self.clip_end[clip] - 1)[:, None]
        offsets = torch.arange(-REF_PAST, REF_FUTURE + 1, device=frames.device)
        return torch.minimum(torch.maximum(frames[:, None] + offsets, lo), hi)

    def reference_window(self, frames: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The six ``ref_*`` policy inputs at current frames ``frames`` [B]."""
        idx = self.window_indices(frames)
        return (
            self.joint_pos[idx],
            self.joint_vel[idx],
            self.root_pos_w[idx],
            self.root_quat_w[idx],
            self.root_lin_vel_w[idx],
            self.root_ang_vel_w[idx],
        )


# ---------------------------------------------------------------------------------------------------------
# Inputs of a deployed policy, built from a reference environment
# ---------------------------------------------------------------------------------------------------------
def sensor_noise_bounds(device) -> torch.Tensor:
    return torch.cat(
        [
            torch.full((width,), half, device=device)
            for width, half in zip(SENSOR_TERM_WIDTHS, SENSOR_NOISE_HALF_WIDTHS.values(), strict=True)
        ]
    )


class PolicyInputs:
    """Builds the eight policy inputs step by step from a reference environment.

    ``noisy=True`` adds the uniform sensor noise of ``SENSOR_NOISE_HALF_WIDTHS`` to every new sensor frame.
    After a reset the history holds the first frame of the new episode ten times.

        inputs = PolicyInputs(env, noisy=True)
        args = inputs.reset(env.get_observations())
        while True:
            obs, reward, dones, extras = env.step(policy(*args))
            args = inputs.step(obs, dones)
    """

    def __init__(self, env, noisy: bool, generator: torch.Generator | None = None):
        self.env = env
        self.device = env.unwrapped.device
        self.command = env.unwrapped.command_manager.get_term("motion")
        self.robot = env.unwrapped.scene["robot"]
        self.library = MotionLibrary.from_env(env)
        self.noisy = noisy
        self.generator = generator
        self._bounds = sensor_noise_bounds(self.device)
        self._sensor: torch.Tensor | None = None
        self._root_quat: torch.Tensor | None = None

    def _frame(self, obs) -> tuple[torch.Tensor, torch.Tensor]:
        sensor = obs["actor"]
        if self.noisy:
            noise = torch.rand(sensor.shape, device=sensor.device, generator=self.generator) * 2 - 1
            sensor = sensor + noise * self._bounds
        return sensor, self.robot.data.root_link_quat_w.clone()

    def _inputs(self) -> tuple[torch.Tensor, ...]:
        return (self._sensor, self._root_quat, *self.library.reference_window(self.command.time_steps))

    def reset(self, obs) -> tuple[torch.Tensor, ...]:
        sensor, quat = self._frame(obs)
        self._sensor = sensor.unsqueeze(1).repeat(1, HISTORY, 1)
        self._root_quat = quat.unsqueeze(1).repeat(1, HISTORY, 1)
        return self._inputs()

    def step(self, obs, dones: torch.Tensor) -> tuple[torch.Tensor, ...]:
        assert self._sensor is not None and self._root_quat is not None, "call reset() first"
        sensor, quat = self._frame(obs)
        restart = dones.bool().view(-1, 1, 1)
        self._sensor = torch.where(
            restart, sensor.unsqueeze(1), torch.cat([self._sensor[:, 1:], sensor.unsqueeze(1)], dim=1)
        )
        self._root_quat = torch.where(
            restart, quat.unsqueeze(1), torch.cat([self._root_quat[:, 1:], quat.unsqueeze(1)], dim=1)
        )
        return self._inputs()


def example_inputs(batch: int, device: str = "cpu", seed: int = 0) -> tuple[torch.Tensor, ...]:
    """Random tensors with the shapes of the policy inputs (unit quaternions where a quaternion is expected)."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for name, shape in POLICY_INPUTS:
        x = torch.randn((batch, *shape), generator=gen)
        if name.endswith("quat"):
            x = x / x.norm(dim=-1, keepdim=True)
        out.append(x.to(device))
    return tuple(out)
