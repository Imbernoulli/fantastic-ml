"""Unitree G1 (29 DoF) exactly as the task simulates it.

The robot description is read from the reference environment's configuration
(``tracklab.task.reference_env_cfg``) instead of being restated: the entity (MJCF, implicit PD actuators,
collision geometry), the MuJoCo options and contact / constraint capacities, decimation, action scale, default pose,
tracked bodies, domain randomization ranges, sensor noise and reset perturbations. The reward and termination
constants of :class:`algo.mdp.RewardCfg` are fixed in code and checked against the configuration here.
"""

from __future__ import annotations

import copy
import math
import re

from tracklab import task

from algo.dr import DomainRandCfg
from algo.mdp import MAX_STEP_REWARD, RewardCfg
from algo.motion import CONTROL_DT
from algo.robot import RobotSpec
from algo.sensing import SensingCfg


def _half(rng) -> float:
    lo, hi = rng
    assert lo == -hi, f"range {rng} is not symmetric"
    return float(hi)


def check_reference(cfg, r: RewardCfg = RewardCfg()) -> None:
    """The analytic reward and termination of :mod:`algo.mdp` are the reference environment's."""
    assert abs(cfg.sim.mujoco.timestep * cfg.decimation - CONTROL_DT) < 1e-12
    rew = cfg.rewards
    assert set(rew) == {"motion_global_root_pos", "motion_global_root_ori", "motion_body_pos", "motion_body_ori",
                        "motion_body_lin_vel", "motion_body_ang_vel", "action_rate_l2", "joint_limit"}, set(rew)  # fmt: skip
    expected = {
        "motion_global_root_pos": (0.5, r.root_pos_std), "motion_global_root_ori": (0.5, r.root_ori_std),
        "motion_body_pos": (1.0, r.body_pos_std), "motion_body_ori": (1.0, r.body_ori_std),
        "motion_body_lin_vel": (1.0, r.body_linvel_std), "motion_body_ang_vel": (1.0, r.body_angvel_std),
    }  # fmt: skip
    for name, (weight, std) in expected.items():
        assert rew[name].weight == weight and rew[name].params["std"] == std, (name, rew[name])
    assert rew["action_rate_l2"].weight == r.w_action_rate and rew["joint_limit"].weight == r.w_joint_limit
    assert abs(task.max_step_reward(cfg) - MAX_STEP_REWARD) < 1e-9
    term = cfg.terminations
    assert set(term) == {"time_out", "motion_end", "anchor_pos", "anchor_ori"}, set(term)
    assert term["anchor_pos"].params["threshold"] == r.term_height
    assert term["anchor_ori"].params["threshold"] == r.term_tilt
    assert cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor == r.soft_limit_factor
    command = cfg.commands["motion"]
    assert command.anchor_body_name == command.body_names[0], "the anchor must be the first tracked body (the root)"


def reference_spec() -> RobotSpec:
    cfg = task.reference_env_cfg()
    check_reference(cfg)
    entity_cfg = cfg.scene.entities["robot"]
    entity = entity_cfg.build()
    model = entity.compile()
    joint_names = tuple(entity.joint_names)

    scale = cfg.actions["joint_pos"].scale
    if isinstance(scale, dict):
        action_scale = {n: float(v) for n in joint_names for pat, v in scale.items() if re.fullmatch(pat, n)}
    else:
        action_scale = {n: float(scale) for n in joint_names}
    assert set(action_scale) == set(joint_names)

    command, events = cfg.commands["motion"], cfg.events
    assert set(events) == {"foot_friction", "base_com", "encoder_bias"}, set(events)
    friction, com = events["foot_friction"].params, events["base_com"].params
    assert friction["operation"] == "abs" and friction["shared_random"] and com["operation"] == "add"
    geoms = friction["asset_cfg"].geom_names
    (com_body,) = com["asset_cfg"].body_names
    pose, vel = command.pose_range, command.velocity_range
    dr = DomainRandCfg(
        friction_range=tuple(friction["ranges"]),
        friction_geoms=geoms if isinstance(geoms, str) else "|".join(f"(?:{g})" for g in geoms),
        joint_offset={".*": _half(events["encoder_bias"].params["bias_range"])},
        reset_pos=tuple(_half(pose[k]) for k in ("x", "y", "z")),
        reset_rot=tuple(_half(pose[k]) for k in ("roll", "pitch", "yaw")),
        reset_lin_vel=tuple(_half(vel[k]) for k in ("x", "y", "z")),
        reset_ang_vel=tuple(_half(vel[k]) for k in ("roll", "pitch", "yaw")),
        reset_joint_pos=_half(command.joint_position_range),
    )
    noise = task.SENSOR_NOISE_HALF_WIDTHS
    sensing = SensingCfg(noise_joint_pos=noise["joint_pos"], noise_joint_vel=noise["joint_vel"],
                         noise_ang_vel=noise["base_ang_vel"], noise_gravity=noise["projected_gravity"])  # fmt: skip
    return RobotSpec(
        name="g1",
        mj_model=lambda: model,
        joint_names=joint_names,
        tracked_bodies=tuple(command.body_names),
        default_joint_pos=dict(entity_cfg.init_state.joint_pos),
        action_scale=action_scale,
        com_body=com_body,
        com_range=tuple(tuple(com["ranges"][i]) for i in range(3)),
        robot_cfg=lambda: task.reference_env_cfg().scene.entities["robot"],
        sim_cfg=lambda: copy.deepcopy(cfg.sim),
        decimation=cfg.decimation,
        max_episode_steps=math.ceil(cfg.episode_length_s / (cfg.sim.mujoco.timestep * cfg.decimation)),
        dr=dr,
        sensing=sensing,
    )
