"""A fused GPU physics engine with analytic step gradients: a training tool.

Evaluation always runs the reference simulation (``tracklab.task``), which never imports this module or the engine.
Training may step the engine instead: it simulates the task's robot with MuJoCo's contact dynamics in a few fused
kernels per control step and returns the gradient of a step with respect to state and controls. It is installed
outside the Python path (``ENGINE_DIR``); ``package()`` makes it importable for training code that asks for it.
Its source is also in the workspace, as a copy you may edit (``engines/nablaengine``): once that copy differs from
the installed one, ``package()`` and the two interfaces below use your copy (``tracklab/engines.py``).

    from tracklab import engine
    ffi = engine.torch_interface()                 # or engine.jax_interface()
    qpos2, qvel2, warm2 = ffi.step(qpos, qvel, warm, ctrl, friction, com)   # differentiable in qpos, qvel, ctrl

The engine generates CUDA source for the robot and compiles it at first use (about half a minute, then cached:
``$DK_CACHE_DIR``, else the user's cache directory); ``warm_up()`` does that ahead of time in a child process.

Conventions (as ``tracklab.diffsim``): ``qpos [B, 36]``, ``qvel [B, 35]``, the solver warm start ``warm [B, 35]``,
``ctrl [B, 29]`` joint position setpoints IN JOINT ORDER, per-world foot friction ``friction [B]`` and torso
centre-of-mass offset ``com [B, 3]``; one call is one control step (four physics steps).

The engine simulates ``robot_model()``: the reference environment's robot with the same bodies, joints, collision
geometry, actuator gains and force limits, contact parameters and solver options, rewritten for the class of models
the engine supports. What differs from the reference simulation:
  - the ankle coupling limits (limits of fixed tendons) are absent: the engine has no tendons;
  - contacts are explicit geom pairs with the reference simulation's mixing rules applied once; the per-world
    friction applies to the foot-floor pairs only (the reference simulation randomizes the foot geoms' friction);
  - each world holds at most 64 contacts and 192 constraint rows; a world beyond them drops the extra ones;
  - it is another implementation of the same dynamics in float32: results agree to rounding per step, not bitwise.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import tempfile
import time

import mujoco
import numpy as np

from tracklab import task

ENGINE_DIR = os.environ.get("TRACK_ENGINE_DIR", "/opt/tools/nablaengine")
COM_BODY = "torso_link"
_MODEL = None


def _cache_dir() -> None:
    """Without a writable cache directory of the user, the engine compiles into one under the temporary directory."""
    if os.environ.get("DK_CACHE_DIR"):
        return
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    try:
        os.makedirs(os.path.join(base, "nablaengine"), exist_ok=True)
        writable = os.access(os.path.join(base, "nablaengine"), os.W_OK)
    except OSError:
        writable = False
    if not writable:
        os.environ["DK_CACHE_DIR"] = os.path.join(tempfile.gettempdir(), f"engine_cache_{os.getuid()}")


def package():
    """The engine's Python package, made importable: your copy (``engines/nablaengine``) if you changed it, else
    the installed one."""
    _cache_dir()
    from tracklab import engines

    return engines.load("nablaengine")


def robot_model() -> tuple[mujoco.MjModel, np.ndarray, int]:
    """(model, indices of the foot-floor contact pairs, id of the body that takes the centre-of-mass offset).

    The reference environment's robot alone on a floor plane: actuators in joint order, every contact the reference
    scene allows as an explicit pair, no tendons and no sensors, the actuators' force limits as the joints'."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    cfg = task.reference_env_cfg()
    spec = cfg.scene.entities["robot"].build().spec
    for element in [*spec.tendons, *spec.sensors]:
        spec.delete(element)
    # actuators in joint order
    joints = [j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    keep = ("name", "target", "trntype", "gaintype", "biastype", "dyntype", "gainprm", "biasprm", "dynprm", "gear",
            "ctrllimited", "ctrlrange", "forcerange")
    by_joint = {a.target: {k: getattr(a, k) for k in keep} for a in spec.actuators}
    if sorted(by_joint) != sorted(joints):
        raise RuntimeError("expected one actuator per hinge joint")
    for a in list(spec.actuators):
        spec.delete(a)
    for name in joints:
        values = by_joint[name]
        actuator = spec.add_actuator()
        for k, v in values.items():
            setattr(actuator, k, v)
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE
        joint = spec.joint(name)
        joint.actfrclimited, joint.actfrcrange = mujoco.mjtLimited.mjLIMITED_TRUE, values["forcerange"]
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01], condim=3,
                            friction=[1.0, 0.005, 0.0001], contype=1, conaffinity=1)
    m0 = spec.compile()
    pairs = _contact_pairs(m0)
    for geom in spec.geoms:
        geom.contype, geom.conaffinity = 0, 0
    for exclude in list(spec.excludes):
        spec.delete(exclude)
    for name, n1, n2, condim, friction, solref, solimp, margin, gap in pairs:
        spec.add_pair(name=name, geomname1=n1, geomname2=n2, condim=condim, friction=friction, solref=solref,
                      solimp=solimp, margin=margin, gap=gap)
    model = spec.compile()
    cfg.sim.mujoco.apply(model)
    foot = np.asarray([i for i in range(model.npair) if _foot_floor(model.pair(i).name)], np.int32)
    _MODEL = (model, foot, int(model.body(COM_BODY).id))
    return _MODEL


def _foot_floor(name: str) -> bool:
    return "_foot" in name and name.endswith("_floor")


def _contact_pairs(m: mujoco.MjModel) -> list[tuple]:
    """Every geom pair the model's contact filters allow, with the contact parameters MuJoCo would mix for it."""
    collide = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    excluded = {(int(s) >> 16, int(s) & 0xFFFF) for s in m.exclude_signature}
    out = []
    for g1, g2 in itertools.combinations(collide, 2):
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if not ((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1])):
            continue
        w1, w2 = int(m.body_weldid[b1]), int(m.body_weldid[b2])
        parent_child = w1 != 0 and w2 != 0 and (m.body_weldid[m.body_parentid[w1]] == w2
                                                or m.body_weldid[m.body_parentid[w2]] == w1)
        if w1 == w2 or parent_child or (b1, b2) in excluded or (b2, b1) in excluded:
            continue
        p1, p2 = int(m.geom_priority[g1]), int(m.geom_priority[g2])
        if p1 != p2:
            g = g1 if p1 > p2 else g2
            condim, fr, solref, solimp = int(m.geom_condim[g]), m.geom_friction[g], m.geom_solref[g], m.geom_solimp[g]
        else:
            condim = int(max(m.geom_condim[g1], m.geom_condim[g2]))
            fr = np.maximum(m.geom_friction[g1], m.geom_friction[g2])
            mix = m.geom_solmix[g1] / (m.geom_solmix[g1] + m.geom_solmix[g2])
            solref = mix * m.geom_solref[g1] + (1 - mix) * m.geom_solref[g2]
            solimp = mix * m.geom_solimp[g1] + (1 - mix) * m.geom_solimp[g2]
        n1, n2 = m.geom(g1).name, m.geom(g2).name
        if "floor" in (n1, n2) and ("_foot" in n1 or "_foot" in n2):
            name = (n1 if "_foot" in n1 else n2).replace("_collision", "_floor")
        else:
            name = f"{n1}__{n2}"
        out.append((name, n1, n2, condim, [fr[0], fr[0], fr[1], fr[2], fr[2]], list(solref), list(solimp),
                    float(m.geom_margin[g1] + m.geom_margin[g2]), float(m.geom_gap[g1] + m.geom_gap[g2])))
    return out


def torch_interface():
    """The engine's PyTorch interface, initialized for ``robot_model()`` (compiles the library on first use)."""
    package()
    from nablaengine import torch_ffi

    model, foot, _ = robot_model()
    torch_ffi.init(model=model, foot_pairs=foot)
    return torch_ffi


def jax_interface():
    """The engine's JAX interface, initialized for ``robot_model()`` (compiles the library on first use)."""
    package()
    from nablaengine import jax_ffi

    model, foot, _ = robot_model()
    jax_ffi.init(model=model, foot_pairs=foot)
    return jax_ffi


def _warm_up_here(interfaces: tuple[str, ...]) -> None:
    for name in interfaces:
        if name == "torch":
            import torch

            ffi = torch_interface()
            model, _, _ = robot_model()
            qpos = torch.as_tensor(model.qpos0, dtype=torch.float32, device="cuda").repeat(2, 1)
            zero = lambda n: torch.zeros(2, n, device="cuda")  # noqa: E731
            ctrl = zero(model.nu).requires_grad_(True)
            _, qvel, _ = ffi.step(qpos, zero(model.nv), zero(model.nv), ctrl, torch.ones(2, device="cuda"), zero(3))
            qvel.sum().backward()
        else:
            jax_interface()


def warm_up(device: str = "cuda:0", interfaces: tuple[str, ...] = ("torch", "jax"), timeout_s: float = 900.0) -> dict:
    """Compile the engine's libraries ahead of use, in a child process: nothing is imported or initialized in the
    calling process, and a later ``torch_interface()`` / ``jax_interface()`` loads them from the engine's cache.
    The engine builds for the first visible GPU (``device`` is accepted for symmetry with the other tools).
    Never raises: returns ``{"ok": bool, "seconds": float, "detail": str}``."""
    started = time.monotonic()
    code = (f"import importlib\nm = importlib.import_module({__name__!r})\n"
            f"m._warm_up_here(tuple({json.dumps(list(interfaces))}))\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p and p != ENGINE_DIR)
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
