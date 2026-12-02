"""Differentiable simulation of the task's robot: a training tool.

The reference simulation (``tracklab.task``: stock MuJoCo Warp through mjlab) has no derivative, and evaluation
always runs it. This module steps the same robot model with the same actuation through ``mujoco_warp_adjoint``,
MuJoCo Warp with an analytic adjoint of the physics step, installed beside the stock package under its own name, and
exposes one control step (four physics steps) as a differentiable torch operation:

    sim = DiffSim(num_worlds, device)
    qpos2, qvel2, warm2 = sim.step(qpos, qvel, setpoint, warm)     # gradients flow to qpos, qvel and setpoint

State and control conventions (MuJoCo's):
    qpos      [B, 36]  root position (3, world), root quaternion (4; w, x, y, z), joint positions (29)
    qvel      [B, 35]  root linear velocity (3, world), root angular velocity (3, root frame), joint velocities (29)
    setpoint  [B, 29]  joint position setpoints of the PD actuators, in the joint order of the motion library and
                       of the policy's action (the reference environment commands
                       ``default_joint_pos + action_scale * action - encoder_bias``)
    warm      [B, 35]  the constraint solver's warm start (the previous step's acceleration); carried without a
                       gradient, zeros at an episode start

The derivative is the exact derivative of the discrete step with the solver's discrete decisions (contact set,
active constraints, clamped actuators) held fixed, taken at the converged solution of the constraint solver. Where
that derivative is unbounded it is replaced by a bounded one (``GRADIENT_OPTIONS``).

The source of ``mujoco_warp_adjoint`` is also in the workspace, as a copy you may edit
(``engines/mujoco_warp_adjoint``): once that copy differs from the installed package, this module steps your copy
(``adjoint_package()``; see ``tracklab/engines.py``).

The forward pass is a separate build of the same dynamics as the reference simulation; the two agree to float32
rounding per step, not bitwise, and rollouts of the two drift apart as rollouts of any two float32 runs of a
contact-rich system do.

Besides the step: the robot's constants as the reference environment has them (``RobotConstants``), the tracked
bodies' poses and velocities as differentiable functions of ``(qpos, qvel)`` (``body_state``), and the task's
reward and termination as functions of them (``TrackingTerms``).
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import gc
import json
import os
import re
import subprocess
import sys
import time

import mujoco
import numpy as np
import torch
import warp as wp
from mjlab.scene import Scene
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.spec import compile_spec

from tracklab import task

# ---------------------------------------------------------------------------------------------------------
# Gradient conventions of the adjoint (read once, when the adjoint package is first imported)
# ---------------------------------------------------------------------------------------------------------
GRADIENT_OPTIONS: dict[str, float | int] = {
    # derivative of the contact normal v / |v| of sphere and capsule contacts: 0 exact, 1 normal held constant,
    # 2 regularized 1 / max(|v|, eps), 3 held constant where |v| < eps
    "contact_normal": 3,
    "contact_normal_eps": 1e-3,  # m
    # capsule pairs with nearly parallel axes keep their segment parameters constant in the backward pass
    "parallel_capsules": 1,
    "parallel_capsules_eps": 1.2e-3,  # sin^2 of the angle between the axes
    # implicit-function solve: 0 as the solver factorizes it, 1 right-hand side scaled by a power of two (no overflow
    # of the augmented factorization for large cotangents), 2 without the augmented border
    "ift_solve": 1,
    # 1: the actuator damping of a dof whose actuator force is clamped is dropped from the velocity derivative
    "clamp_kv_fix": 0,
    # > 0: soft surrogate derivative of the actuator force clamp with this width
    "clamp_soft": 0.0,
}
_ENV_NAMES = {
    "contact_normal": "MJW_ADJ_NORMAL",
    "contact_normal_eps": "MJW_ADJ_NORMAL_EPS",
    "parallel_capsules": "MJW_ADJ_PARALLEL",
    "parallel_capsules_eps": "MJW_ADJ_PARALLEL_EPS",
    "ift_solve": "MJW_IFT_SOLVE",
    "clamp_kv_fix": "MJW_CLAMP_KV_FIX",
    "clamp_soft": "MJW_CLAMP_SOFT",
}
_ADJOINT = None  # the imported adjoint package
SUBSTEPS = 4
NOMINAL_FRICTION = 1.0  # foot friction of the nominal simulation (tracklab.measure without perturbation)


def configure(**options: float | int) -> None:
    """Change ``GRADIENT_OPTIONS``. Only before the first ``DiffSim`` of the process: the adjoint package reads its
    options when it is imported."""
    unknown = set(options) - set(GRADIENT_OPTIONS)
    if unknown:
        raise ValueError(f"unknown gradient options {sorted(unknown)}; known: {sorted(GRADIENT_OPTIONS)}")
    if _ADJOINT is not None and any(GRADIENT_OPTIONS[k] != v for k, v in options.items()):
        raise RuntimeError("the adjoint package is already loaded; configure() must run before the first DiffSim")
    GRADIENT_OPTIONS.update(options)


def adjoint_package():
    """``mujoco_warp_adjoint``, imported with ``GRADIENT_OPTIONS`` and with its step adjoint enabled: your copy
    (``engines/mujoco_warp_adjoint``) if you changed it, else the installed package."""
    global _ADJOINT
    if _ADJOINT is None:
        for key, name in _ENV_NAMES.items():
            value = GRADIENT_OPTIONS[key]
            os.environ[name] = str(int(value)) if isinstance(value, int) else repr(float(value))
        from tracklab import engines

        _ADJOINT = engines.load("mujoco_warp_adjoint")
        _ADJOINT.enable_grad()
    return _ADJOINT


# ---------------------------------------------------------------------------------------------------------
# The robot as the reference environment has it
# ---------------------------------------------------------------------------------------------------------
def _per_joint(spec, names: list[str]) -> list[float]:
    """A scalar or a {regex: value} table resolved per joint name (the last matching pattern wins)."""
    if not isinstance(spec, dict):
        return [float(spec)] * len(names)
    out = []
    for name in names:
        value = None
        for pattern, v in spec.items():
            if re.fullmatch(pattern, name):
                value = float(v)
        if value is None:
            raise ValueError(f"no entry for joint {name}")
        out.append(value)
    return out


def _names(spec) -> list[str]:
    return [spec] if isinstance(spec, str) else list(spec)


@dataclasses.dataclass(frozen=True)
class RobotConstants:
    """The task's robot and task constants, read from ``tracklab.task.reference_env_cfg()``."""

    mj_model: mujoco.MjModel
    """The compiled model of the reference environment's scene (floor and robot) with its simulation options."""
    joint_names: tuple[str, ...]
    default_joint_pos: np.ndarray  # [29]
    action_scale: np.ndarray  # [29]
    soft_joint_limits: np.ndarray  # [29, 2]
    actuator_joint: np.ndarray  # [29] joint index (0..28) each actuator drives, in actuator order
    tracked_bodies: tuple[str, ...]
    anchor_index: int  # index of the anchor body among the tracked bodies
    foot_geoms: np.ndarray  # geom ids whose friction the reference environment randomizes
    com_body: int  # body id whose centre of mass it randomizes
    friction_range: tuple[float, float]
    com_range: tuple[tuple[float, float], ...]
    encoder_bias_range: tuple[float, float]
    nconmax: int
    njmax: int
    control_dt: float
    reward: dict  # term name -> (weight, std or None)
    term_height: float
    term_tilt: float

    @property
    def nq(self) -> int:
        return int(self.mj_model.nq)

    @property
    def nv(self) -> int:
        return int(self.mj_model.nv)

    @property
    def nu(self) -> int:
        return int(self.mj_model.nu)


_CONSTANTS: RobotConstants | None = None


def robot_constants() -> RobotConstants:
    """Build (once) the reference environment's model and constants without creating an environment."""
    global _CONSTANTS
    if _CONSTANTS is not None:
        return _CONSTANTS
    cfg = task.reference_env_cfg()
    cfg.scene.num_envs = 1
    scene = Scene(cfg.scene, device="cpu")
    model = compile_spec(scene.spec)
    cfg.sim.mujoco.apply(model)

    prefix = "robot/"
    hinge = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    joint_names = [model.joint(j).name.removeprefix(prefix) for j in hinge]
    if model.njnt != len(hinge) + 1 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise RuntimeError("expected one free joint followed by hinge joints")
    if [int(model.jnt_qposadr[j]) for j in hinge] != list(range(7, 7 + len(hinge))):
        raise RuntimeError("unexpected joint layout")
    entity = cfg.scene.entities["robot"]
    default = _per_joint({".*": 0.0, **dict(entity.init_state.joint_pos)}, joint_names)
    scale = _per_joint(cfg.actions["joint_pos"].scale, joint_names)
    limits = model.jnt_range[hinge]
    mean, half = limits.mean(1), 0.5 * (limits[:, 1] - limits[:, 0])
    factor = entity.articulation.soft_joint_pos_limit_factor
    soft = np.stack([mean - half * factor, mean + half * factor], 1)
    actuator_joint = model.actuator_trnid[:, 0] - 1
    if sorted(actuator_joint.tolist()) != list(range(len(hinge))):
        raise RuntimeError("expected one position actuator per joint")

    command, events = cfg.commands["motion"], cfg.events
    friction, com = events["foot_friction"].params, events["base_com"].params
    foot = [
        g
        for g in range(model.ngeom)
        if any(re.fullmatch(p, model.geom(g).name.removeprefix(prefix)) for p in _names(friction["asset_cfg"].geom_names))
    ]
    (com_name,) = _names(com["asset_cfg"].body_names)
    rewards = {
        name: (float(term.weight), float(term.params["std"]) if "std" in term.params else None)
        for name, term in cfg.rewards.items()
    }
    _CONSTANTS = RobotConstants(
        mj_model=model,
        joint_names=tuple(joint_names),
        default_joint_pos=np.asarray(default, np.float32),
        action_scale=np.asarray(scale, np.float32),
        soft_joint_limits=soft.astype(np.float32),
        actuator_joint=actuator_joint.astype(np.int64),
        tracked_bodies=tuple(command.body_names),
        anchor_index=list(command.body_names).index(command.anchor_body_name),
        foot_geoms=np.asarray(foot, np.int32),
        com_body=int(model.body(prefix + com_name).id),
        friction_range=tuple(float(x) for x in friction["ranges"]),
        com_range=tuple(tuple(float(x) for x in com["ranges"][i]) for i in range(3)),
        encoder_bias_range=tuple(float(x) for x in events["encoder_bias"].params["bias_range"]),
        nconmax=int(cfg.sim.nconmax),
        njmax=int(cfg.sim.njmax),
        control_dt=float(cfg.sim.mujoco.timestep * cfg.decimation),
        reward=rewards,
        term_height=float(cfg.terminations["anchor_pos"].params["threshold"]),
        term_tilt=float(cfg.terminations["anchor_ori"].params["threshold"]),
    )
    if cfg.decimation != SUBSTEPS:
        raise RuntimeError(f"the reference environment takes {cfg.decimation} physics steps per control step")
    return _CONSTANTS


# ---------------------------------------------------------------------------------------------------------
# Warp side: forward and backward of one control step on fixed buffers
# ---------------------------------------------------------------------------------------------------------
@wp.kernel(enable_backward=False)
def _set_randomization(
    friction: wp.array(dtype=float),
    com: wp.array2d(dtype=float),
    foot_geoms: wp.array(dtype=int),
    com_body: int,
    base_ipos: wp.vec3,
    geom_friction: wp.array2d(dtype=wp.vec3),
    body_ipos: wp.array2d(dtype=wp.vec3),
):
    w = wp.tid()
    f = friction[w]
    for i in range(foot_geoms.shape[0]):
        g = foot_geoms[i]
        v = geom_friction[w, g]
        v[0] = f
        geom_friction[w, g] = v
    body_ipos[w, com_body] = base_ipos + wp.vec3(com[w, 0], com[w, 1], com[w, 2])


@wp.kernel(enable_backward=False)
def _store_warm(src: wp.array2d(dtype=float), k: int, nv: int, dst: wp.array2d(dtype=float)):
    w, i = wp.tid()
    dst[w, k * nv + i] = src[w, i]


@wp.kernel(enable_backward=False)
def _load_warm(src: wp.array2d(dtype=float), k: int, nv: int, dst: wp.array2d(dtype=float)):
    w, i = wp.tid()
    dst[w, i] = src[w, k * nv + i]


@wp.kernel(enable_backward=False)
def _accumulate(a: wp.array2d(dtype=float), out: wp.array2d(dtype=float)):
    w, i = wp.tid()
    out[w, i] += a[w, i]


@contextlib.contextmanager
def _no_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


class _Core:
    """Model, data and buffers of one batch size on one device; ``forward`` and ``backward`` act on the buffers."""

    def __init__(self, const: RobotConstants, nworld: int, device, capture: bool | None):
        pkg = adjoint_package()
        self.pkg, self.nworld, self.device = pkg, nworld, device
        mjm = const.mj_model
        self.nq, self.nv, self.nu = int(mjm.nq), int(mjm.nv), int(mjm.nu)
        mjm = copy.deepcopy(mjm)  # const.mj_model stays as the reference environment has it
        mjm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)  # sensor values are not exposed
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        with wp.ScopedDevice(device):
            self.m = pkg.put_model(mjm, batch_sizes={"geom_friction": nworld, "body_ipos": nworld})
            silent = int(pkg.OverflowType.ITERATIONS | pkg.OverflowType.LS_ITERATIONS)
            self.m.opt.warn_overflow = int(self.m.opt.warn_overflow) & ~silent
            size = dict(nworld=nworld, nconmax=const.nconmax, njmax=const.njmax)
            self.df = pkg.put_data(mjm, mjd, **size)
            self.D = [pkg.put_data(mjm, mjd, **size) for _ in range(SUBSTEPS + 1)]
            for array in (self.D[0].qpos, self.D[0].qvel, self.D[0].ctrl):
                array.requires_grad = True
            self.bc = pkg.create_backward_context(self.m, self.D[0])
            # the backward recomputes each physics step from the forward's converged acceleration with one solver
            # iteration (the adjoint is taken at the converged solution)
            self.m_ws = dataclasses.replace(self.m, opt=dataclasses.replace(self.m.opt, iterations=1))
            self.foot_geoms = wp.array(const.foot_geoms, dtype=int)
            self.com_body = const.com_body
            self.base_ipos = wp.vec3(*mjm.body_ipos[const.com_body].astype(np.float32))
            z = lambda *shape: wp.zeros(shape, dtype=float)  # noqa: E731
            nw, nq, nv, nu = nworld, self.nq, self.nv, self.nu
            self.in_qpos, self.in_qvel, self.in_warm, self.in_ctrl = z(nw, nq), z(nw, nv), z(nw, nv), z(nw, nu)
            self.in_friction, self.in_com, self.in_warm_seq = z(nw), z(nw, 3), z(nw, SUBSTEPS * nv)
            self.in_gq, self.in_gv = z(nw, nq), z(nw, nv)
            self.out_qpos, self.out_qvel, self.out_warm = z(nw, nq), z(nw, nv), z(nw, nv)
            self.out_warm_seq = z(nw, SUBSTEPS * nv)
            self.out_gq, self.out_gv, self.out_gu = z(nw, nq), z(nw, nv), z(nw, nu)
            self.in_friction.fill_(NOMINAL_FRICTION)
            wp.copy(self.in_qpos, self.df.qpos)  # the model's initial pose, a valid state for the first passes
            # run both passes once outside any capture: loads every kernel and allocates what is made on first use
            self._forward_ops()
            wp.copy(self.in_warm_seq, self.out_warm_seq)
            self._backward_ops()
            self.forward_graph = self.backward_graph = None
            if capture is None or capture:
                try:
                    with _no_gc():
                        with wp.ScopedCapture() as cap:
                            self._forward_ops()
                        self.forward_graph = cap.graph
                        with wp.ScopedCapture() as cap:
                            self._backward_ops()
                        self.backward_graph = cap.graph
                except Exception:
                    if capture:
                        raise
                    self.forward_graph = self.backward_graph = None
        self.torch = {
            name: wp.to_torch(getattr(self, name), requires_grad=False)
            for name in ("in_qpos", "in_qvel", "in_warm", "in_ctrl", "in_friction", "in_com", "in_warm_seq", "in_gq",
                         "in_gv", "out_qpos", "out_qvel", "out_warm", "out_warm_seq", "out_gq", "out_gv", "out_gu")
        }

    def _load(self, d) -> None:
        wp.launch(
            _set_randomization,
            dim=self.nworld,
            inputs=[self.in_friction, self.in_com, self.foot_geoms, self.com_body, self.base_ipos],
            outputs=[self.m.geom_friction, self.m.body_ipos],
        )
        wp.copy(d.qpos, self.in_qpos)
        wp.copy(d.qvel, self.in_qvel)
        wp.copy(d.qacc_warmstart, self.in_warm)
        wp.copy(d.ctrl, self.in_ctrl)

    def _forward_ops(self) -> None:
        d = self.df
        self._load(d)
        for k in range(SUBSTEPS):
            self.pkg.step(self.m, d)
            wp.launch(_store_warm, dim=(self.nworld, self.nv), inputs=[d.qacc_warmstart, k, self.nv],
                      outputs=[self.out_warm_seq])
        wp.copy(self.out_qpos, d.qpos)
        wp.copy(self.out_qvel, d.qvel)
        wp.copy(self.out_warm, d.qacc_warmstart)

    def _backward_ops(self) -> None:
        D = self.D
        self._load(D[0])
        tape = wp.Tape()
        with self.pkg.backward_context(self.bc):
            for k in range(SUBSTEPS):
                wp.launch(_load_warm, dim=(self.nworld, self.nv), inputs=[self.in_warm_seq, k, self.nv],
                          outputs=[D[k].qacc_warmstart])
                with tape:
                    self.pkg.step(self.m_ws, D[k], D[k + 1])
            tape.zero()
            wp.copy(D[-1].qpos.grad, self.in_gq)
            wp.copy(D[-1].qvel.grad, self.in_gv)
            tape.backward()
        wp.copy(self.out_gq, D[0].qpos.grad)
        wp.copy(self.out_gv, D[0].qvel.grad)
        self.out_gu.zero_()
        for k in range(SUBSTEPS):
            wp.launch(_accumulate, dim=self.out_gu.shape, inputs=[D[k].ctrl.grad], outputs=[self.out_gu])

    def forward(self) -> None:
        with wp.ScopedDevice(self.device):
            if self.forward_graph is not None:
                wp.capture_launch(self.forward_graph)
            else:
                self._forward_ops()

    def backward(self) -> None:
        with wp.ScopedDevice(self.device):
            if self.backward_graph is not None:
                wp.capture_launch(self.backward_graph)
            else:
                self._backward_ops()


class _Step(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sim, qpos, qvel, ctrl, warm, friction, com):
        core, t = sim._core, sim._core.torch
        t["in_qpos"].copy_(qpos)
        t["in_qvel"].copy_(qvel)
        t["in_ctrl"].copy_(ctrl)
        t["in_warm"].copy_(warm)
        t["in_friction"].copy_(friction)
        t["in_com"].copy_(com)
        core.forward()
        out = (t["out_qpos"].clone(), t["out_qvel"].clone(), t["out_warm"].clone())
        ctx.sim = sim
        ctx.inputs = tuple(x.detach().clone() for x in (qpos, qvel, ctrl, warm, friction, com))
        ctx.warm_seq = t["out_warm_seq"].clone()
        ctx.mark_non_differentiable(out[2])
        return out

    @staticmethod
    def backward(ctx, g_qpos, g_qvel, g_warm):
        core, t = ctx.sim._core, ctx.sim._core.torch
        qpos, qvel, ctrl, warm, friction, com = ctx.inputs
        t["in_qpos"].copy_(qpos)
        t["in_qvel"].copy_(qvel)
        t["in_ctrl"].copy_(ctrl)
        t["in_warm"].copy_(warm)
        t["in_friction"].copy_(friction)
        t["in_com"].copy_(com)
        t["in_warm_seq"].copy_(ctx.warm_seq)
        if g_qpos is None:
            t["in_gq"].zero_()
        else:
            t["in_gq"].copy_(g_qpos)
        if g_qvel is None:
            t["in_gv"].zero_()
        else:
            t["in_gv"].copy_(g_qvel)
        core.backward()
        return None, t["out_gq"].clone(), t["out_gv"].clone(), t["out_gu"].clone(), None, None, None


class DiffSim:
    """A batch of ``num_worlds`` copies of the task's robot with a differentiable control step.

    ``capture``: replay each pass as one captured device graph (None: when the device supports it).
    One instance serves forward-only stepping (under ``torch.no_grad()``) and differentiable stepping alike; every
    call takes and returns full batches of ``num_worlds`` rows.
    """

    def __init__(self, num_worlds: int, device: str = "cuda:0", *, capture: bool | None = None):
        self.const = robot_constants()
        self.num_worlds = int(num_worlds)
        self.device = torch.device(device)
        self._core = _Core(self.const, self.num_worlds, wp.get_device(str(device)), capture)
        c = self.const
        self.nq, self.nv, self.nu = c.nq, c.nv, c.nu
        dev = self.device
        self._actuator_joint = torch.as_tensor(c.actuator_joint, device=dev)
        self._joint_actuator = torch.argsort(self._actuator_joint)
        self._zero_com = torch.zeros(self.num_worlds, 3, device=dev)
        self._nominal_friction = torch.full((self.num_worlds,), NOMINAL_FRICTION, device=dev)
        self._zero_warm = torch.zeros(self.num_worlds, self.nv, device=dev)

    @property
    def captured(self) -> bool:
        return self._core.forward_graph is not None

    def step(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        setpoint: torch.Tensor,
        warm: torch.Tensor | None = None,
        *,
        friction: torch.Tensor | None = None,
        com_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One control step. ``friction`` [B]: tangential friction of the foot geoms (default: ``NOMINAL_FRICTION``;
        the reference environment draws it from ``const.friction_range`` per world); ``com_offset`` [B, 3]: offset of
        the torso's centre of mass (default: none; ``const.com_range``); both without gradient. Unlike the reference
        environment, which recomputes the model constants derived from the inertial frame once after its start-up
        randomization, a centre-of-mass offset here leaves them at their nominal values.
        Returns ``(qpos, qvel, warm)`` after the step."""
        n = self.num_worlds
        if qpos.shape != (n, self.nq) or qvel.shape != (n, self.nv) or setpoint.shape != (n, self.nu):
            raise ValueError(f"expected batches of {n} rows: qpos {tuple(qpos.shape)}, qvel {tuple(qvel.shape)}, "
                             f"setpoint {tuple(setpoint.shape)}")
        ctrl = setpoint[:, self._actuator_joint]
        warm = self._zero_warm if warm is None else warm.detach()
        friction = self._nominal_friction if friction is None else friction.detach()
        com = self._zero_com if com_offset is None else com_offset.detach()
        return _Step.apply(self, qpos, qvel, ctrl, warm, friction, com)

    def stats(self) -> dict[str, int]:
        """Contacts and constraint rows of the last forward call against the capacity (reads from the device)."""
        d = self._core.df
        return {
            "contacts": int(d.nacon.numpy()[0]),
            "contact_capacity": self.const.nconmax * self.num_worlds,
            "constraint_rows_max": int(d.nefc.numpy().max()),
            "constraint_row_capacity": self.const.njmax,
        }


# ---------------------------------------------------------------------------------------------------------
# Tracked bodies, reward and termination as differentiable functions of the state
# ---------------------------------------------------------------------------------------------------------
def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.linalg.cross(u, v, dim=-1)
    return v + w * t + torch.linalg.cross(u, t, dim=-1)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def yaw_quat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zero = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)], -1)


def quat_angle_sq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Squared rotation angle between unit quaternions, with a finite gradient at zero."""
    e = quat_multiply(a, quat_conjugate(b))
    vn = torch.sqrt(torch.sum(e[..., 1:] ** 2, -1) + 1e-12)
    return (2.0 * torch.atan2(vn, e[..., 0].abs())) ** 2


def projected_gravity(q: torch.Tensor) -> torch.Tensor:
    """The unit gravity direction (0, 0, -1) in the frame of the unit quaternion ``q``."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([2.0 * (w * y - x * z), -2.0 * (y * z + w * x), 2.0 * (x * x + y * y) - 1.0], -1)


@wp.func
def _qmul(a: wp.vec4, b: wp.vec4) -> wp.vec4:
    return wp.vec4(
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


@wp.func
def _qrot(q: wp.vec4, v: wp.vec3) -> wp.vec3:
    u = wp.vec3(q[1], q[2], q[3])
    t = 2.0 * wp.cross(u, v)
    return v + q[0] * t + wp.cross(u, t)


_MAX_PATH = 12  # steps on the longest path from the root to a tracked body that the kernel below unrolls


@wp.kernel(enable_backward=True)
def _body_kernel(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    col: wp.array2d(dtype=int),
    qpos0: wp.array2d(dtype=float),
    consts: wp.array3d(dtype=float),
    nj: int,
    out: wp.array3d(dtype=float),
):
    """The kinematics of ``mjlab.utils.forward_kinematics.ForwardKinematics`` for one world and one tracked body:
    the same constants and operations, the steps along the body's path unrolled (identity steps pad short paths)."""
    b, r = wp.tid()
    pos = wp.vec3(0.0, 0.0, 0.0)
    quat = wp.vec4(1.0, 0.0, 0.0, 0.0)
    lin = wp.vec3(0.0, 0.0, 0.0)
    ang = wp.vec3(0.0, 0.0, 0.0)
    for d in range(12):
        c = col[d, r]
        jp = float(0.0)
        jv = float(0.0)
        if c < nj:
            jp = qpos[b, 7 + c]
            jv = qvel[b, 6 + c]
        half = 0.5 * (jp - qpos0[d, r])
        anchor = pos + _qrot(quat, wp.vec3(consts[d, r, 0], consts[d, r, 1], consts[d, r, 2]))
        twist = jv * _qrot(quat, wp.vec3(consts[d, r, 3], consts[d, r, 4], consts[d, r, 5]))
        offset = wp.vec4(consts[d, r, 9], consts[d, r, 10], consts[d, r, 11], consts[d, r, 12])
        turned = wp.vec4(consts[d, r, 13], consts[d, r, 14], consts[d, r, 15], consts[d, r, 16])
        quat = _qmul(quat, wp.cos(half) * offset + wp.sin(half) * turned)
        pos = anchor - _qrot(quat, wp.vec3(consts[d, r, 6], consts[d, r, 7], consts[d, r, 8]))
        ang = ang + twist
        lin = lin + wp.cross(anchor, twist)
    rq = wp.vec4(qpos[b, 3], qpos[b, 4], qpos[b, 5], qpos[b, 6])
    root = rq / wp.length(rq)
    pos_w = _qrot(root, pos)
    ang_w = _qrot(root, wp.vec3(qvel[b, 3], qvel[b, 4], qvel[b, 5])) + _qrot(root, ang)
    lin_w = wp.vec3(qvel[b, 0], qvel[b, 1], qvel[b, 2]) + _qrot(root, lin) + wp.cross(ang_w, pos_w)
    pos_w = pos_w + wp.vec3(qpos[b, 0], qpos[b, 1], qpos[b, 2])
    quat_w = _qmul(root, quat)
    out[b, r, 0] = pos_w[0]
    out[b, r, 1] = pos_w[1]
    out[b, r, 2] = pos_w[2]
    out[b, r, 3] = quat_w[0]
    out[b, r, 4] = quat_w[1]
    out[b, r, 5] = quat_w[2]
    out[b, r, 6] = quat_w[3]
    out[b, r, 7] = lin_w[0]
    out[b, r, 8] = lin_w[1]
    out[b, r, 9] = lin_w[2]
    out[b, r, 10] = ang_w[0]
    out[b, r, 11] = ang_w[1]
    out[b, r, 12] = ang_w[2]


class _Bodies(torch.autograd.Function):
    @staticmethod
    def forward(ctx, terms, qpos, qvel):
        device = wp.device_from_torch(qpos.device)
        q, v = qpos.detach().contiguous(), qvel.detach().contiguous()
        out = wp.zeros((q.shape[0], terms.rows, 13), dtype=float, device=device)
        wp.launch(_body_kernel, dim=(q.shape[0], terms.rows), device=device, outputs=[out],
                  inputs=[wp.from_torch(q), wp.from_torch(v), terms.wp_col, terms.wp_qpos0, terms.wp_consts, terms.nj])
        ctx.terms, ctx.q, ctx.v = terms, q, v
        return wp.to_torch(out, requires_grad=False).clone()

    @staticmethod
    def backward(ctx, g):
        terms, q, v = ctx.terms, ctx.q, ctx.v
        device = wp.device_from_torch(q.device)
        zeros = lambda x: wp.zeros(tuple(x.shape), dtype=float, device=device)  # noqa: E731
        out, gq, gv = zeros(g), zeros(q), zeros(v)
        wp.launch(_body_kernel, dim=(q.shape[0], terms.rows), device=device, adjoint=True,
                  inputs=[wp.from_torch(q), wp.from_torch(v), terms.wp_col, terms.wp_qpos0, terms.wp_consts, terms.nj],
                  outputs=[out], adj_inputs=[gq, gv, None, None, None, 0],
                  adj_outputs=[wp.from_torch(g.contiguous().clone())])
        return None, wp.to_torch(gq, requires_grad=False).clone(), wp.to_torch(gv, requires_grad=False).clone()


class TrackingTerms:
    """The tracked bodies, the task's reward and its termination on torch tensors.

    ``body_state`` and ``reward`` are differentiable in the robot state; their values equal the reference
    environment's (``reference_env_cfg``: weights, widths, anchor, tracked bodies, soft joint limits).
    """

    def __init__(self, device: str = "cuda:0"):
        c = self.const = robot_constants()
        m, dev = c.mj_model, torch.device(device)
        self.device = dev
        robot = [b for b in range(m.nbody) if m.body(b).name.startswith("robot/")]
        names = [m.body(b).name.removeprefix("robot/") for b in robot]
        rows = torch.tensor([names.index(n) for n in c.tracked_bodies])
        self.fk = ForwardKinematics(m, torch.tensor(robot), torch.arange(7, 7 + c.nu), rows, device=str(dev))
        if tuple(self.fk.joint_names) != c.joint_names:
            raise RuntimeError("joint order of the kinematics differs from the model's")
        self.anchor = c.anchor_index
        self.soft_lo = torch.as_tensor(c.soft_joint_limits[:, 0], device=dev)
        self.soft_hi = torch.as_tensor(c.soft_joint_limits[:, 1], device=dev)
        self.dt = c.control_dt
        self.max_step_reward = self.dt * sum(w for w, _ in c.reward.values() if w > 0)
        # the same kinematics as one fused kernel per call (and one for its backward pass)
        depth = int(self.fk.consts.shape[0])
        if depth > _MAX_PATH:
            raise RuntimeError(f"a tracked body is {depth} steps from the root; the kernel unrolls {_MAX_PATH}")
        pad = _MAX_PATH - depth  # identity steps in front, as the kinematics class pads short paths
        col = np.full((_MAX_PATH, int(rows.numel())), c.nu, np.int32)
        col[pad:] = self.fk.col.cpu().numpy()
        qpos0 = np.zeros((_MAX_PATH, int(rows.numel())), np.float32)
        qpos0[pad:] = self.fk.qpos0.cpu().numpy()
        consts = np.zeros((_MAX_PATH, int(rows.numel()), 17), np.float32)
        consts[:, :, 9] = 1.0
        consts[pad:] = self.fk.consts.cpu().numpy()
        with wp.ScopedDevice(wp.get_device(str(dev))):
            self.rows, self.nj = int(rows.numel()), int(c.nu)
            self.wp_col, self.wp_qpos0 = wp.array(col, dtype=int), wp.array(qpos0, dtype=float)
            self.wp_consts = wp.array(consts, dtype=float)

    def body_state(self, qpos: torch.Tensor, qvel: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """World position [B, 14, 3], quaternion [B, 14, 4], linear and angular velocity [B, 14, 3] of the tracked
        bodies (body frame origins), from MuJoCo coordinates [B, 36] and [B, 35]; differentiable."""
        return _Bodies.apply(self, qpos, qvel).split((3, 4, 3, 3), dim=-1)

    def body_state_reference(self, qpos: torch.Tensor, qvel: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """``body_state`` through the reference environment's own kinematics class (many small tensor operations)."""
        quat = qpos[..., 3:7]
        ang_w = quat_rotate(quat / quat.norm(dim=-1, keepdim=True), qvel[..., 3:6])
        return self.fk(qpos[..., :3], quat, qpos[..., 7:], qvel[..., :3], ang_w, qvel[..., 6:])

    def reference_body_state(self, library: task.MotionLibrary, frames: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The tracked bodies of the reference motion at ``frames``."""
        return self.fk(
            library.root_pos_w[frames], library.root_quat_w[frames], library.joint_pos[frames],
            library.root_lin_vel_w[frames], library.root_ang_vel_w[frames], library.joint_vel[frames],
        )

    def reward(
        self,
        body: tuple[torch.Tensor, ...],
        reference: tuple[torch.Tensor, ...],
        joint_pos: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        anchor_body: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The reward of one control step [B] and its terms, for the robot's tracked bodies ``body`` after the step
        against the reference bodies of the frame the step ends in; ``action`` and ``previous_action`` are the
        policy outputs of this and of the preceding step (zeros after a reset).

        The body position and orientation terms compare the robot with the reference bodies moved to the robot's
        anchor in the horizontal plane and in yaw. ``anchor_body``: the body state whose anchor is used for that
        (default: ``body``). The reference environment uses the robot's anchor from before the step, and reads
        the robot's bodies one physics step before the end of the control step; evaluated on the state after the
        step, as here, the reward differs from the environment's by about 1% of a step's reward on average."""
        pos, quat, lin, ang = body
        r_pos, r_quat, r_lin, r_ang = reference
        k = self.anchor
        a_pos, a_quat, ra_pos, ra_quat = pos[:, k], quat[:, k], r_pos[:, k], r_quat[:, k]
        # the reference bodies moved to the robot anchor in the horizontal plane and in yaw
        m_pos, m_quat = (a_pos, a_quat) if anchor_body is None else (anchor_body[0][:, k], anchor_body[1][:, k])
        delta_pos = torch.cat([m_pos[:, :2], ra_pos[:, 2:]], -1)[:, None]
        delta_ori = yaw_quat(quat_multiply(m_quat, quat_conjugate(ra_quat)))[:, None]
        rel_pos = delta_pos + quat_rotate(delta_ori, r_pos - ra_pos[:, None])
        rel_quat = quat_multiply(delta_ori.expand_as(r_quat), r_quat)
        errors = {
            "motion_global_root_pos": torch.sum((ra_pos - a_pos) ** 2, -1),
            "motion_global_root_ori": quat_angle_sq(ra_quat, a_quat),
            "motion_body_pos": torch.sum((rel_pos - pos) ** 2, -1).mean(-1),
            "motion_body_ori": quat_angle_sq(rel_quat, quat).mean(-1),
            "motion_body_lin_vel": torch.sum((r_lin - lin) ** 2, -1).mean(-1),
            "motion_body_ang_vel": torch.sum((r_ang - ang) ** 2, -1).mean(-1),
        }
        table = self.const.reward
        terms = {name: self.dt * table[name][0] * torch.exp(-err / table[name][1] ** 2) for name, err in errors.items()}
        terms["action_rate_l2"] = self.dt * table["action_rate_l2"][0] * torch.sum((action - previous_action) ** 2, -1)
        out = (self.soft_lo - joint_pos).clamp(min=0.0) + (joint_pos - self.soft_hi).clamp(min=0.0)
        terms["joint_limit"] = self.dt * table["joint_limit"][0] * out.sum(-1)
        return sum(terms.values()), terms

    def termination_margins(self, body: tuple[torch.Tensor, ...], reference: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        """|height error of the anchor| and |difference of the anchor's projected gravity z| (the two quantities the
        task's termination compares with ``term_height`` and ``term_tilt``)."""
        k = self.anchor
        dz = (reference[0][:, k, 2] - body[0][:, k, 2]).abs()
        tilt = (projected_gravity(reference[1][:, k])[:, 2] - projected_gravity(body[1][:, k])[:, 2]).abs()
        return dz, tilt

    def terminated(self, body: tuple[torch.Tensor, ...], reference: tuple[torch.Tensor, ...]) -> torch.Tensor:
        dz, tilt = self.termination_margins(body, reference)
        return (dz > self.const.term_height) | (tilt > self.const.term_tilt)


def reference_state(library: task.MotionLibrary, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(qpos, qvel)`` of the reference motion at ``frames`` in MuJoCo coordinates."""
    quat = library.root_quat_w[frames]
    qpos = torch.cat([library.root_pos_w[frames], quat, library.joint_pos[frames]], -1)
    ang_b = quat_rotate(quat_conjugate(quat), library.root_ang_vel_w[frames])
    qvel = torch.cat([library.root_lin_vel_w[frames], ang_b, library.joint_vel[frames]], -1)
    return qpos, qvel


# ---------------------------------------------------------------------------------------------------------
# Warm-up: compile what the tool needs, without touching the calling process
# ---------------------------------------------------------------------------------------------------------
def _warm_up_here(device: str, options: dict) -> None:
    """One forward and one backward pass through everything a method normally uses, on the smallest batch."""
    GRADIENT_OPTIONS.update(options)
    sim = DiffSim(2, device)
    terms = TrackingTerms(device)
    c = sim.const
    dev = sim.device
    qpos = torch.as_tensor(c.mj_model.qpos0, dtype=torch.float32, device=dev).repeat(2, 1).requires_grad_(True)
    qvel = torch.zeros(2, c.nv, device=dev, requires_grad=True)
    setpoint = torch.as_tensor(c.default_joint_pos, device=dev).repeat(2, 1).requires_grad_(True)
    q2, v2, _ = sim.step(qpos, qvel, setpoint)
    body = terms.body_state(q2, v2)
    reference = tuple(x.detach() + 0.01 for x in body)
    zero = torch.zeros(2, c.nu, device=dev)
    reward, _ = terms.reward(body, reference, q2[:, 7:], zero, zero)
    dz, tilt = terms.termination_margins(body, reference)
    terms.terminated(body, reference)
    torch.autograd.grad(reward.sum() + dz.sum() + tilt.sum(), (qpos, qvel, setpoint))
    with torch.no_grad():
        sim.step(qpos, qvel, setpoint)
    sim.stats()


def warm_up(device: str = "cuda:0", timeout_s: float = 1800.0) -> dict:
    """Compile the tool's kernels for ``device`` ahead of use.

    A child process builds the smallest ``DiffSim`` (2 worlds) and ``TrackingTerms`` and runs one forward and one
    backward pass through the step, the tracked bodies, the reward and the termination, which compiles every kernel
    into the kernel cache on disk; a later ``DiffSim`` of any size in this process (or any other with the same
    cache) loads them from there. Nothing is imported, allocated or configured in the calling process, so it is
    safe to call whether or not the tool is used afterwards, and ``configure`` stays possible (kernels of other
    gradient options are compiled when first used). What remains at first use is loading the cached kernels,
    allocating the batch and capturing its two device graphs, which depend on the batch size.

    Never raises: returns ``{"ok": bool, "seconds": float, "detail": str}``.
    """
    started = time.monotonic()
    code = (
        "import importlib, json, sys\n"
        f"m = importlib.import_module({__name__!r})\n"
        f"m._warm_up_here({str(device)!r}, json.loads({json.dumps(GRADIENT_OPTIONS)!r}))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    ok, detail = False, ""
    try:
        proc = subprocess.run([sys.executable, "-c", code], env=env, cwd=os.getcwd(), stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=timeout_s, check=False)
        ok = proc.returncode == 0
        if not ok:
            detail = (proc.stderr or proc.stdout or "").strip()[-600:]
    except Exception as exc:  # noqa: BLE001 - a warm-up must not stop the caller
        detail = f"{type(exc).__name__}: {exc}"[:600]
    return {"ok": ok, "seconds": time.monotonic() - started, "detail": detail}

