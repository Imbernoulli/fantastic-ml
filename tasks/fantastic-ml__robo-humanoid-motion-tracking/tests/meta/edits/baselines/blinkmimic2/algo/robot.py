"""Robot description shared by the motion library, FK, MDP and simulator.

``algo.g1.reference_spec`` builds the ``RobotSpec`` of the task's robot from the reference environment's
configuration: the entity (MJCF, actuators, collisions), the simulation settings, joint and body names, default
pose, action scale, domain randomization and sensing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field
from typing import Callable

import mujoco
from mjlab.entity import EntityCfg
from mjlab.sim import SimulationCfg

from algo.dr import DomainRandCfg
from algo.sensing import SensingCfg


@dataclass(frozen=True)
class RobotSpec:
    name: str
    mj_model: Callable[[], mujoco.MjModel]
    """MuJoCo model of the entity alone (unprefixed names); the torch FK and the joint limits are built from it."""
    joint_names: tuple[str, ...]
    """Actuated joints in motion-library / action order (must equal the simulated entity's joint order)."""
    tracked_bodies: tuple[str, ...]
    """Bodies in the tracking reward; the first one is the root (anchor) body."""
    default_joint_pos: dict[str, float]
    """Regex -> nominal joint position; actions are offsets from it."""
    action_scale: dict[str, float]
    """Joint name -> action scale (rad per unit action)."""
    com_body: str
    """Body whose center of mass is randomized (part of the sim context xi)."""
    com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    robot_cfg: Callable[[], EntityCfg]
    sim_cfg: Callable[[], SimulationCfg]
    """Simulation settings: MuJoCo options and the constraint / contact capacity per world."""
    decimation: int = 4
    """Physics steps per control step."""
    max_episode_steps: int = 500
    dr: DomainRandCfg = field(default_factory=DomainRandCfg)
    """Simulator randomization."""
    sensing: SensingCfg = field(default_factory=SensingCfg)
    """Noise of the policy observation."""

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def default_joint_pos_list(self) -> list[float]:
        out = []
        for name in self.joint_names:
            val = 0.0
            for pat, v in self.default_joint_pos.items():
                if re.fullmatch(pat, name):
                    val = v
            out.append(val)
        return out

    def action_scale_list(self) -> list[float]:
        return [self.action_scale[n] for n in self.joint_names]

    @property
    def has_action_delay(self) -> bool:
        """Whether any actuator delays its command (then s_{t+1} also depends on a_{t-1})."""
        art = self.robot_cfg().articulation
        return art is not None and any(act.delay_max_lag > 0 for act in art.actuators)
