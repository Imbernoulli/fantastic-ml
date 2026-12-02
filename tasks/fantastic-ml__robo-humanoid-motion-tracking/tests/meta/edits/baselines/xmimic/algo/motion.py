"""Reference motion library (a port of blinkmimic/motion.py) built from the task's library.

The task's clips are stored at the 50 Hz control rate with root and joint velocities; they are used as stored (no
resampling, no finite differences). The tracked bodies come from forward kinematics. Clips are cut into 1-second reset
bins, and the policy's goal is a window of future reference frames. The library is a pytree of device arrays: it is
passed into jitted functions as an argument and never closed over as a constant.
"""

from __future__ import annotations

import dataclasses
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .rot import mat_to_6d, mm3, mv3, quat_to_mat, tr3, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50
GOAL_Q_OFFSET = 15  # index of q(f+1) in the goal vector (first future frame: dp 3, rot 6, v 3, w 3, then q)


@partial(jax.tree_util.register_dataclass,
         data_fields=["root_p", "root_R", "root_v", "root_w", "q", "qd", "body_p", "body_R", "body_v", "body_w", "root_v_local",
                      "root_w_local", "clip_id", "clip_start", "clip_end", "bin_clip", "bin_start", "frame_bin", "ref_contact"],
         meta_fields=["names", "num_frames", "num_bins", "num_joints"])  # fmt: skip
@dataclasses.dataclass
class Motion:
    """All clips concatenated along one frame axis. Per frame: root and joint state, tracked-body poses and velocities, the
    clip it belongs to and its reset bin, and the reference foot contacts."""

    root_p: jax.Array
    root_R: jax.Array
    root_v: jax.Array
    root_w: jax.Array
    q: jax.Array
    qd: jax.Array
    body_p: jax.Array
    body_R: jax.Array
    body_v: jax.Array
    body_w: jax.Array
    root_v_local: jax.Array
    root_w_local: jax.Array
    clip_id: jax.Array
    clip_start: jax.Array
    clip_end: jax.Array
    bin_clip: jax.Array
    bin_start: jax.Array
    frame_bin: jax.Array
    ref_contact: jax.Array
    names: tuple
    num_frames: int
    num_bins: int
    num_joints: int

    def goal_dim(self, K: int) -> int:
        return K * (3 + 6 + 3 + 3 + 2 * self.num_joints)

    def future_frames(self, f, K: int):
        """The K frames after f, held at the clip's last frame."""
        end = self.clip_end[self.clip_id[f]]
        fut = f[..., None] + jnp.arange(1, K + 1, dtype=f.dtype)
        return jnp.minimum(fut, end[..., None])

    def goal(self, f, K: int):
        """The policy's goal, from the reference only: K future frames relative to the current reference frame (..., K*(15+2J))."""
        fut = self.future_frames(f, K)
        Ht = tr3(yaw_mat(self.root_R[f]))[..., None, :, :]
        dp = mv3(Ht, self.root_p[fut] - self.root_p[f][..., None, :])
        rot = mat_to_6d(mm3(Ht, self.root_R[fut]))
        feats = jnp.concatenate((dp, rot, self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.qd[fut] * 0.1), -1)
        return feats.reshape(f.shape + (-1,))

    def ref_state(self, f):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


def load_motion(library, kin, feet: list[int], margin: float = 0.015, vmax: float = 0.5, quant: float = 0.05) -> Motion:
    """The task's motion library (``tracklab.task.MotionLibrary``: root position, root quaternion (wxyz), world root
    linear / angular velocity, joint positions and velocities per 50 Hz frame, clips concatenated), with forward
    kinematics of the tracked bodies, reset bins and the reference foot contacts (blinkmimic MotionLib plus
    set_ref_contact(feet))."""
    host = lambda t: t.detach().cpu().numpy().astype(np.float32)  # noqa: E731
    names = tuple(library.names)
    clip_start = library.clip_start.cpu().numpy().astype(np.int32)
    lens = (library.clip_end - library.clip_start).cpu().numpy().astype(np.int32)
    clip_end = (clip_start + lens - 1).astype(np.int32)  # last valid frame (inclusive)
    clip_id = library.clip_of_frame.cpu().numpy().astype(np.int32)
    root_p, root_v, root_w = (jnp.asarray(host(t)) for t in (library.root_pos_w, library.root_lin_vel_w, library.root_ang_vel_w))
    root_R = quat_to_mat(jnp.asarray(host(library.root_quat_w)))
    q, qd = jnp.asarray(host(library.joint_pos)), jnp.asarray(host(library.joint_vel))
    fk = jax.jit(kin.forward)
    out = [fk(root_p[s:s + 65536], root_R[s:s + 65536], root_v[s:s + 65536], root_w[s:s + 65536], q[s:s + 65536], qd[s:s + 65536])
           for s in range(0, len(clip_id), 65536)]  # fmt: skip
    body_p, body_R, body_v, body_w = (jnp.concatenate([o[i] for o in out]) for i in range(4))
    Rt = tr3(root_R)
    bin_clip, bin_start = [], []
    for c in range(len(lens)):
        for b in range(int(np.ceil(lens[c] / BIN_FRAMES))):
            bin_clip.append(c)
            bin_start.append(int(clip_start[c]) + b * BIN_FRAMES)
    frame_bin = np.zeros(len(clip_id), np.int32)
    for b, (c, s) in enumerate(zip(bin_clip, bin_start)):
        frame_bin[s : min(s + BIN_FRAMES, int(clip_end[c]) + 1)] = b
    # reference foot contact (BlinkMimic --ref_contact_fix): below the clip's own floor (quantile) + margin, slower than vmax
    z = np.asarray(body_p[:, feet, 2])
    vh = np.linalg.norm(np.asarray(body_v[:, feet, :2]), axis=-1)
    floor = np.zeros_like(z)
    for c in range(len(lens)):  # clips are contiguous: a slice per clip
        s = slice(int(clip_start[c]), int(clip_end[c]) + 1)
        floor[s] = np.quantile(z[s], quant, axis=0)
    ref_contact = ((z < floor + margin) & (vh < vmax)).astype(np.float32)
    return Motion(root_p=root_p, root_R=root_R, root_v=root_v, root_w=root_w, q=q, qd=qd, body_p=body_p, body_R=body_R,
                  body_v=body_v, body_w=body_w, root_v_local=mv3(Rt, root_v), root_w_local=mv3(Rt, root_w),
                  clip_id=jnp.asarray(clip_id), clip_start=jnp.asarray(clip_start), clip_end=jnp.asarray(clip_end),
                  bin_clip=jnp.asarray(bin_clip, jnp.int32), bin_start=jnp.asarray(bin_start, jnp.int32),
                  frame_bin=jnp.asarray(frame_bin), ref_contact=jnp.asarray(ref_contact), names=names,
                  num_frames=int(len(clip_id)), num_bins=len(bin_start), num_joints=int(q.shape[-1]))  # fmt: skip
