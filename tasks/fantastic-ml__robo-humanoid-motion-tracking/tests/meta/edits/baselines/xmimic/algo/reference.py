"""The robot and its settings read from the task's reference environment configuration, in the form the trainer uses
(``meta``): joint and body order, default pose, action scale, kinematic tree, joint limits, domain randomization and
reset ranges, simulation capacities. The reward, termination and observation-noise constants of :mod:`algo.mdp` are
fixed in code and checked against the configuration here.
"""

from __future__ import annotations

import math
import re

import mujoco
import numpy as np

from tracklab import task

from . import mdp as M
from .motion import CONTROL_DT


def _half(rng) -> float:
    lo, hi = rng
    assert lo == -hi, f"range {rng} is not symmetric"
    return float(hi)


def check_reference(cfg) -> None:
    """The analytic reward, termination and observation noise of algo.mdp are the reference environment's."""
    assert abs(cfg.sim.mujoco.timestep * cfg.decimation - CONTROL_DT) < 1e-12
    rew = cfg.rewards
    assert set(rew) == {"motion_global_root_pos", "motion_global_root_ori", "motion_body_pos", "motion_body_ori",
                        "motion_body_lin_vel", "motion_body_ang_vel", "action_rate_l2", "joint_limit"}, set(rew)  # fmt: skip
    expected = {
        "motion_global_root_pos": (0.5, M.ROOT_POS_STD), "motion_global_root_ori": (0.5, M.ROOT_ORI_STD),
        "motion_body_pos": (1.0, M.BODY_POS_STD), "motion_body_ori": (1.0, M.BODY_ORI_STD),
        "motion_body_lin_vel": (1.0, M.BODY_LINVEL_STD), "motion_body_ang_vel": (1.0, M.BODY_ANGVEL_STD),
    }  # fmt: skip
    for name, (weight, std) in expected.items():
        assert rew[name].weight == weight and rew[name].params["std"] == std, (name, rew[name])
    assert rew["action_rate_l2"].weight == M.W_ACTION_RATE and rew["joint_limit"].weight == M.W_JOINT_LIMIT
    assert abs(task.max_step_reward(cfg) - M.MAX_STEP_REWARD) < 1e-9
    term = cfg.terminations
    assert set(term) == {"time_out", "motion_end", "anchor_pos", "anchor_ori"}, set(term)
    assert term["anchor_pos"].params["threshold"] == M.TERM_HEIGHT
    assert term["anchor_ori"].params["threshold"] == M.TERM_TILT
    assert cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor == M.SOFT_LIMIT_FACTOR
    command = cfg.commands["motion"]
    assert command.anchor_body_name == command.body_names[0], "the anchor must be the first tracked body (the root)"
    n = task.SENSOR_NOISE_HALF_WIDTHS
    q, qd, w, g, a, _ = M.NOISE
    assert (q, qd, w, g, a) == (n["joint_pos"], n["joint_vel"], n["base_ang_vel"], n["projected_gravity"], n["actions"]), n


def _quat_to_mat_np(q):
    q = np.asarray(q, np.float32)
    q = q / np.maximum(np.linalg.norm(q), np.float32(1e-12))
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]], np.float32)  # fmt: skip


def kinematic_tree(m: mujoco.MjModel, joint_names, tracked) -> dict:
    """The kinematic tree of the robot's MuJoCo model (moving bodies in tree order) and its joint limits."""
    jname_to_idx = {n: i for i, n in enumerate(joint_names)}
    bodies, parent, joint_idx, axes, offs_p, offs_R, local = [], [], [], [], [], [], {}
    for b in range(1, m.nbody):
        if m.body_jntnum[b] == 0:
            continue  # fixed links are merged visually only; none are tracked
        jid = m.body_jntadr[b]
        local[b] = len(bodies)
        bodies.append(m.body(b).name)
        if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            parent.append(-1)
            joint_idx.append(-1)
        else:
            pb = m.body_parentid[b]
            if pb not in local:
                raise RuntimeError(f"fixed parent for {m.body(b).name}")
            parent.append(local[pb])
            joint_idx.append(jname_to_idx[m.joint(jid).name])
        axes.append(m.jnt_axis[jid].tolist())
        offs_p.append(m.body_pos[b].tolist())
        offs_R.append(_quat_to_mat_np(m.body_quat[b]).tolist())
    lo, hi = np.zeros(len(joint_names)), np.zeros(len(joint_names))
    for j in range(m.njnt):
        n = m.joint(j).name
        if n in jname_to_idx:
            lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
    return {"kin_parent": parent, "kin_joint_idx": joint_idx, "kin_axes": axes, "kin_off_p": offs_p, "kin_off_R": offs_R,
            "kin_tracked_idx": [bodies.index(n) for n in tracked], "kin_bodies": bodies,
            "q_lo": lo.tolist(), "q_hi": hi.tolist()}  # fmt: skip


def reference_meta() -> dict:
    """Everything the trainer needs to know about the robot and the simulation, from the reference configuration."""
    cfg = task.reference_env_cfg()
    check_reference(cfg)
    entity_cfg = cfg.scene.entities["robot"]
    entity = entity_cfg.build()
    model = entity.compile()
    joint_names = list(entity.joint_names)
    scale = cfg.actions["joint_pos"].scale
    if isinstance(scale, dict):
        action_scale = {n: float(v) for n in joint_names for pat, v in scale.items() if re.fullmatch(pat, n)}
    else:
        action_scale = {n: float(scale) for n in joint_names}
    assert set(action_scale) == set(joint_names)
    default = {}
    for n in joint_names:
        for pat, v in entity_cfg.init_state.joint_pos.items():
            if re.fullmatch(pat, n):
                default[n] = float(v)
        default.setdefault(n, 0.0)
    command, events = cfg.commands["motion"], cfg.events
    assert set(events) == {"foot_friction", "base_com", "encoder_bias"}, set(events)
    friction, com = events["foot_friction"].params, events["base_com"].params
    assert friction["operation"] == "abs" and friction["shared_random"] and com["operation"] == "add"
    geoms = friction["asset_cfg"].geom_names
    (com_body,) = com["asset_cfg"].body_names
    pose, vel = command.pose_range, command.velocity_range
    tracked = list(command.body_names)
    meta = {
        "joint_names": joint_names,
        "tracked_bodies": tracked,
        "default_joint_pos": [default[n] for n in joint_names],
        "action_scale": [action_scale[n] for n in joint_names],
        "com_body": com_body,
        "com_range": [list(com["ranges"][i]) for i in range(3)],
        "friction_geoms": geoms if isinstance(geoms, str) else "|".join(f"(?:{g})" for g in geoms),
        "dr": {
            "friction_range": list(friction["ranges"]),
            "joint_offset": {".*": _half(events["encoder_bias"].params["bias_range"])},
            "reset_pos": [_half(pose[k]) for k in ("x", "y", "z")],
            "reset_rot": [_half(pose[k]) for k in ("roll", "pitch", "yaw")],
            "reset_lin_vel": [_half(vel[k]) for k in ("x", "y", "z")],
            "reset_ang_vel": [_half(vel[k]) for k in ("roll", "pitch", "yaw")],
            "reset_joint_pos": _half(command.joint_position_range),
            "reset_joint_vel": 0.0,
        },
        "sim": {"nconmax": int(cfg.sim.nconmax), "njmax": int(cfg.sim.njmax)},
        "decimation": int(cfg.decimation),
        "max_episode_steps": math.ceil(cfg.episode_length_s / (cfg.sim.mujoco.timestep * cfg.decimation)),
        **kinematic_tree(model, joint_names, tracked),
    }
    return meta
