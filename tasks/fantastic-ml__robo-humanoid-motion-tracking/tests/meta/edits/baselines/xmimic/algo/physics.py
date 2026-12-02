"""The task's reference simulation (mjlab's scene and MuJoCo Warp model of the robot), stepped from JAX.

The scene, the model, the MuJoCo options and the MuJoCo Warp settings are built by mjlab from the reference
environment's configuration, as the reference environment builds them. A JAX call (``Physics.step``) copies the
dynamic state of every world (qpos, qvel, solver warm start) and the controls into the simulation's MuJoCo Warp data,
runs the control step's physics substeps with the installed MuJoCo Warp, and returns the new state. Everything else in
the MuJoCo Warp data is recomputed from these inside each substep, so a call is a function of its inputs and of the
model; the model holds the per-world randomized fields (foot friction, torso centre of mass and the constants derived
from it), set once by ``randomize``.
"""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import Simulation
from mjlab.terrains import TerrainEntityCfg
from mujoco_warp import SetConstGroup

from tracklab import task

# Changing a body's inertial frame (body_ipos) changes constants MuJoCo derives from it. The reference environment
# recomputes them per world after its startup randomization; the same groups and per-world fields are used here.
COM_RECOMPUTE = SetConstGroup.KIN0 | SetConstGroup.INERT0
COM_DERIVED_FIELDS = (
    "tendon_length0", "eq_data", "cam_pos0", "cam_poscom0", "cam_mat0", "light_pos0", "light_poscom0", "light_dir0",
    "dof_invweight0", "body_invweight0", "tendon_invweight0", "actuator_acc0",
)  # fmt: skip


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


class Physics:
    """``num_envs`` worlds of the reference scene on ``device`` (a torch device string, e.g. "cuda:0" or "cpu")."""

    def __init__(self, meta: dict, num_envs: int, device: str, env_spacing: float = 0.0, graph_mode: str = "WARP_STAGED"):
        cfg = task.reference_env_cfg()
        self.N, self.device = num_envs, device
        self.decimation = int(cfg.decimation)
        scene_cfg = SceneCfg(num_envs=num_envs, env_spacing=env_spacing, terrain=TerrainEntityCfg(terrain_type="plane"),
                             entities={"robot": cfg.scene.entities["robot"]})  # fmt: skip
        self.scene = Scene(scene_cfg, device=device)
        self.sim = Simulation(num_envs=num_envs, cfg=cfg.sim, spec=self.scene.spec,
                              variant_info=self.scene.collect_variant_info(), device=device)  # fmt: skip
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        robot = self.robot = self.scene["robot"]
        assert list(robot.joint_names) == list(meta["joint_names"]), robot.joint_names
        idx = robot.indexing
        m = self.sim.mj_model
        self.nq, self.nv, self.nu = m.nq, m.nv, m.nu
        self.free_qpos_adr = int(_np(idx.free_joint_q_adr)[0])
        self.free_dof_adr = int(_np(idx.free_joint_v_adr)[0])
        assert np.array_equal(_np(idx.free_joint_q_adr), np.arange(7) + self.free_qpos_adr)
        assert np.array_equal(_np(idx.free_joint_v_adr), np.arange(6) + self.free_dof_adr)
        self.qpos_adr = _np(idx.joint_q_adr).astype(np.int32)
        self.dof_adr = _np(idx.joint_v_adr).astype(np.int32)
        # the control slot of every joint's position actuator, read from mjlab's own write of position targets
        J = len(meta["joint_names"])
        robot.data.joint_pos_target[:] = 100.0 + torch.arange(J, dtype=torch.float32, device=device)
        self.scene.write_data_to_sim()
        ctrl = _np(self.sim.data.ctrl[0])
        self.actuator_of_joint = np.asarray([int(np.flatnonzero(ctrl == 100.0 + j)[0]) for j in range(J)], np.int32)
        assert len(set(self.actuator_of_joint.tolist())) == J == self.nu
        robot.data.joint_pos_target.zero_()
        self.sim.data.ctrl.zero_()
        geom_names = robot.geom_names
        self.foot_geoms = _np(idx.geom_ids)[[i for i, n in enumerate(geom_names) if re.fullmatch(meta["friction_geoms"], n)]]
        assert len(self.foot_geoms) > 0
        self.com_body_id = int(_np(idx.body_ids)[robot.find_bodies(meta["com_body"])[0][0]])
        self.origins = _np(self.scene.env_origins).astype(np.float32)
        self.sim.expand_model_fields(tuple(sorted({"geom_friction", "body_ipos", *COM_DERIVED_FIELDS})))
        self.graph_mode = graph_mode  # CUDA graph mode of the JAX call (warp.JaxCallableGraphMode name); CPU: none
        self._call = None

    # ------------------------------------------------------------------ once per world
    def randomize(self, friction: np.ndarray, com: np.ndarray | None) -> None:
        """Foot friction (N,) and, unless None, the torso centre-of-mass offset (N, 3) of every world; then the derived
        constants of every world, as the reference environment's startup randomization."""
        sim, dev = self.sim, self.device
        fr = torch.as_tensor(np.asarray(friction, np.float32), device=dev).reshape(-1, 1)
        sim.model.geom_friction[:, self.foot_geoms, 0] = fr
        if com is not None:
            default_com = sim.get_default_field("body_ipos")[self.com_body_id]
            sim.model.body_ipos[:, self.com_body_id] = default_com + torch.as_tensor(np.asarray(com, np.float32), device=dev)
        sim.recompute_constants(COM_RECOMPUTE)

    def initial_state(self):
        """(qpos, qvel, qacc_warmstart) of the freshly built data, as JAX arrays."""
        d = self.sim.data
        return tuple(jnp.asarray(_np(x).astype(np.float32)) for x in (d.qpos, d.qvel, d.qacc_warmstart))

    # ------------------------------------------------------------------ the control step
    def _make_call(self, graph_mode: str):
        m, d, n_sub = self.sim.wp_model, self.sim.wp_data, self.decimation

        def physics_step(qpos_in: wp.array2d(dtype=wp.float32), qvel_in: wp.array2d(dtype=wp.float32), qacc_in: wp.array2d(dtype=wp.float32),
                         ctrl_in: wp.array2d(dtype=wp.float32), qpos_out: wp.array2d(dtype=wp.float32), qvel_out: wp.array2d(dtype=wp.float32),
                         qacc_out: wp.array2d(dtype=wp.float32)):  # fmt: skip
            wp.copy(d.qpos, qpos_in)
            wp.copy(d.qvel, qvel_in)
            wp.copy(d.qacc_warmstart, qacc_in)
            wp.copy(d.ctrl, ctrl_in)
            for _ in range(n_sub):
                mjwarp.step(m, d)
            wp.copy(qpos_out, d.qpos)
            wp.copy(qvel_out, d.qvel)
            wp.copy(qacc_out, d.qacc_warmstart)

        mode = getattr(wp.JaxCallableGraphMode, graph_mode)
        return wp.jax_callable(physics_step, num_outputs=3, graph_mode=mode, vmap_method=None)

    def step(self, qpos, qvel, qacc, ctrl):
        """One control step of every world: ``decimation`` physics substeps with the controls ``ctrl`` (N, nu)."""
        if self._call is None:
            self._call = self._make_call(self.graph_mode if jax.default_backend() == "gpu" else "NONE")
        dims = {"qpos_out": qpos.shape, "qvel_out": qvel.shape, "qacc_out": qacc.shape}
        return tuple(self._call(qpos, qvel, qacc, ctrl, output_dims=dims))
