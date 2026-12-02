"""Reference motion library: the task's 50 Hz clips, with FK of tracked bodies."""

from __future__ import annotations

import numpy as np
import torch

from algo.kinematics import Kinematics
from algo.rotations import mat_to_6d, mm3, mv3, quat_to_mat, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling


GOAL_Q_OFFSET = 15  # index of the joint positions q(f+1) in the goal vector (first future frame: dp 3, rot 6, v 3, w 3, then q)


class MotionLib:
    def __init__(self, library, kin: Kinematics, device: str):
        """``library`` is the task's motion library (``tracklab.task.MotionLibrary``): root position, root
        quaternion (wxyz), world root linear / angular velocity, joint positions and velocities per 50 Hz frame, as
        stored, with the clips concatenated."""
        self.device = device
        self.names = list(library.names)
        lens = (library.clip_end - library.clip_start).tolist()
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = library.clip_start.to(device)
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = library.clip_of_frame.to(device)

        self.root_p, self.root_R = library.root_pos_w.to(device), quat_to_mat(library.root_quat_w.to(device))
        self.root_v, self.root_w = library.root_lin_vel_w.to(device), library.root_ang_vel_w.to(device)
        self.q, self.qd = library.joint_pos.to(device), library.joint_vel.to(device)
        with torch.no_grad():
            bp, bR, bv, bw = [], [], [], []
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e])
                bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
            self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        # 1 s bins (the tables are built on the host: thousands of bins)
        starts, ends = self.clip_start.tolist(), self.clip_end.tolist()
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            nb = int(np.ceil(lens[c] / BIN_FRAMES))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(starts[c] + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        frame_bin = np.zeros(self.num_frames, dtype=np.int64)
        for b in range(self.num_bins):
            c = bin_clip[b]
            s = bin_start[b]
            e = min(s + BIN_FRAMES, ends[c] + 1)
            frame_bin[s:e] = b
        self.frame_bin = torch.from_numpy(frame_bin).to(device)

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float = 0.5, q: float = 0.05) -> None:
        """Speed-branch reference foot contact (num_frames, len(feet)): height below the clip's own floor (the
        q-quantile of that foot's height in the clip) + margin, and horizontal speed below vmax. A fixed 4.5 cm
        threshold misses most stance frames of clips whose retargeted feet sit ~1 cm higher (one performer's
        clips: floor ~4.5 cm against ~3.5 cm for the others)."""
        z, vh = self.body_p[:, feet, 2], self.body_v[:, feet, :2].norm(dim=-1)
        floor = torch.zeros_like(z)
        for c in range(len(self.names)):
            s = self.clip_id == c
            floor[s] = z[s].quantile(q, dim=0)
        self.ref_contact = ((z < floor + margin) & (vh < vmax)).float()

    def goal_dim(self, K: int) -> int:
        return K * (3 + 6 + 3 + 3 + 2 * self.q.shape[-1])

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame."""
        fut = self.future_frames(f, K)  # (B,K)
        H = yaw_mat(self.root_R[f])  # (B,3,3)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = mv3(Ht, self.root_p[fut] - self.root_p[f].unsqueeze(1))
        rot = mat_to_6d(mm3(Ht, self.root_R[fut]))
        feats = torch.cat(
            (dp, rot, self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.qd[fut] * 0.1), -1
        )  # (B,K,15+2J)
        return feats.reshape(f.shape[0], -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]
