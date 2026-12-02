"""Reference motion library: the task's 50 Hz clips, stored compactly; tracked-body FK computed when indexed."""

from __future__ import annotations

import torch

from algo.kinematics import Kinematics
from algo.rotations import mat_to_6d, mm3, mv3, quat_to_mat, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling


GOAL_Q_OFFSET = 15  # index of the joint positions q(f+1) in the goal vector (first future frame: dp 3, rot 6, v 3, w 3, then q)


class _Lazy:
    """Per-frame quantity computed when indexed: ``x[f]`` calls ``fn(f)``."""

    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, f):
        return self.fn(f)


class MotionLib:
    """The task's motion library with only the stored per-frame fields kept (root position, root quaternion, root
    linear / angular velocity, joint positions and velocities: 71 floats per frame); root rotation matrices,
    root-frame velocities and the tracked bodies' poses and velocities are computed when indexed, so libraries of
    tens of millions of frames fit on the device next to training. Indexed as ``m.root_R[f]``, ``m.ref_bodies(f)``."""

    def __init__(self, library, kin: Kinematics, device: str):
        """``library`` is the task's motion library (``tracklab.task.MotionLibrary``): root position, root
        quaternion (wxyz), world root linear / angular velocity, joint positions and velocities per 50 Hz frame, as
        stored, with the clips concatenated."""
        self.device, self.kin = device, kin
        self.names = list(library.names)
        lens = (library.clip_end - library.clip_start).tolist()
        self._index(lens, device)
        assert torch.equal(self.clip_start.cpu(), library.clip_start.cpu())
        self.root_p = library.root_pos_w.to(device)
        self._quat = library.root_quat_w.to(device)
        self.root_v, self.root_w = library.root_lin_vel_w.to(device), library.root_ang_vel_w.to(device)
        self.q, self.qd = library.joint_pos.to(device), library.joint_vel.to(device)
        self.root_R = _Lazy(self._R)
        self.root_v_local = _Lazy(lambda f: self._local(f)[0])
        self.root_w_local = _Lazy(lambda f: self._local(f)[1])
        self.root_gz = _Lazy(lambda f: self._R(f)[..., 2, 2])
        self.body_p, self.body_R, self.body_v, self.body_w = (_Lazy(lambda f, k=k: self.ref_bodies(f)[k]) for k in range(4))

    def _R(self, f):
        return quat_to_mat(self._quat[f])

    def _local(self, f):
        Rt = self._R(f).transpose(-1, -2)
        return (Rt @ self.root_v[f].unsqueeze(-1)).squeeze(-1), (Rt @ self.root_w[f].unsqueeze(-1)).squeeze(-1)

    def _index(self, lens: list[int], device: str) -> None:
        """Clip ranges, per-frame clip id and the 1 s bins (vectorized)."""
        L = torch.tensor(lens, dtype=torch.long)
        self.clip_len = L.to(device)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), L[:-1])), 0).to(device)
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(L.sum())
        C = len(lens)
        self.clip_id = torch.repeat_interleave(torch.arange(C), L).to(device)
        nb = (L + BIN_FRAMES - 1) // BIN_FRAMES
        bin_off = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), nb[:-1])), 0)
        bin_clip = torch.repeat_interleave(torch.arange(C), nb)
        self.bin_clip = bin_clip.to(device)
        self.bin_start = (self.clip_start.cpu()[bin_clip] + (torch.arange(int(nb.sum())) - bin_off[bin_clip]) * BIN_FRAMES).to(device)
        self.num_bins = int(nb.sum())
        cid = self.clip_id.cpu()
        local = torch.arange(self.num_frames) - self.clip_start.cpu()[cid]
        self.frame_bin = (bin_off[cid] + local // BIN_FRAMES).to(device)
        self._set_bin_end()

    def _set_bin_end(self) -> None:
        """bin_end: exclusive end of each bin's episode starts (env.sample_frames draws in [bin_start, bin_end)); a
        clip's last bin ends one frame before the clip end (keep >= 1 step), the others after BIN_FRAMES starts."""
        last = torch.ones_like(self.bin_clip, dtype=torch.bool)
        last[:-1] = self.bin_clip[1:] != self.bin_clip[:-1]
        ce = self.clip_end[self.bin_clip]
        self.bin_end = torch.where(last, ce, torch.minimum(self.bin_start + BIN_FRAMES, ce))
        w = (self.bin_end - self.bin_start).clamp(min=0).float()  # episode starts per bin
        self.bin_w = w / w.sum()

    def merge_tail_bins(self, min_starts: int = BIN_FRAMES // 2) -> int:
        """A clip's last bin with fewer than ``min_starts`` episode starts is merged into the bin before it. Unmerged, a
        last bin can hold a single start (or none: the start is the clip's last frame), its episodes last 1-4 steps,
        the first step's action-rate penalty (a_prev = 0) extrapolated by the mean-reward bootstrap gives a very low
        G, and the return softmax sends a third of all resets there. Clips with a single bin are unchanged. Returns
        the number of merged bins."""
        dev = self.clip_len.device
        L = self.clip_len.cpu()
        nb = (L + BIN_FRAMES - 1) // BIN_FRAMES
        tail = (L - 1) - (nb - 1) * BIN_FRAMES  # starts in the last bin: local frames (nb-1)*BIN_FRAMES .. L-2
        merge = (nb > 1) & (tail < min_starts)
        nb = nb - merge.long()
        C = len(L)
        bin_off = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), nb[:-1])), 0)
        bin_clip = torch.repeat_interleave(torch.arange(C), nb)
        self.bin_clip = bin_clip.to(dev)
        self.bin_start = (self.clip_start.cpu()[bin_clip] + (torch.arange(int(nb.sum())) - bin_off[bin_clip]) * BIN_FRAMES).to(dev)
        self.num_bins = int(nb.sum())
        cid = self.clip_id.cpu()
        local = torch.arange(self.num_frames) - self.clip_start.cpu()[cid]
        self.frame_bin = (bin_off[cid] + torch.minimum(local // BIN_FRAMES, nb[cid] - 1)).to(dev)
        self._set_bin_end()
        return int(merge.sum())

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self._R(f), self.root_v[f], self.root_w[f], self.q[f], self.qd[f]

    def ref_bodies(self, f: torch.Tensor):
        """Tracked-body world positions, rotations, linear and angular velocities of reference frames f."""
        return self.kin.forward(*self.ref_state(f))

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float = 0.5, q: float = 0.05) -> None:
        """Speed-branch reference foot contact (num_frames, len(feet)): height below the clip's own floor (the
        q-quantile of that foot's height in the clip) + margin, and horizontal speed below vmax. A fixed 4.5 cm
        threshold misses most stance frames of clips whose retargeted feet sit ~1 cm higher."""
        zs, vs = [], []
        with torch.no_grad():
            for a in range(0, self.num_frames, 1 << 20):
                bp, _, bv, _ = self.ref_bodies(torch.arange(a, min(a + (1 << 20), self.num_frames), device=self.device))
                zs.append(bp[:, feet, 2]), vs.append(bv[:, feet, :2].norm(dim=-1))
        z, vh = torch.cat(zs), torch.cat(vs)
        # per-clip quantile, vectorized (clips are contiguous frame ranges); equal to torch.quantile on each clip:
        # sort every column, a stable sort by clip id keeps each clip's values ordered, then the linear interpolation
        start, lens = self.clip_start.to(z.device).long(), self.clip_len.to(z.device).long()
        cid = torch.repeat_interleave(torch.arange(len(lens), device=z.device), lens)
        v, i = z.sort(dim=0)
        _, j = cid[i].sort(dim=0, stable=True)
        v = v.gather(0, j)
        pos = q * (lens - 1).to(z.dtype)
        lo, hi = pos.floor().long(), pos.ceil().long()
        w = (pos - lo).unsqueeze(1).expand(-1, z.shape[1]).contiguous()
        floor = torch.lerp(v[start + lo], v[start + hi], w)[cid]
        self.ref_contact = ((z < floor + margin) & (vh < vmax)).float()

    def goal_dim(self, K: int) -> int:
        return K * (3 + 6 + 3 + 3 + 2 * self.q.shape[-1])

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame (every
        future-frame quantity computed once)."""
        fut = self.future_frames(f, K)  # (B,K)
        H = yaw_mat(self._R(f))
        Ht = H.transpose(-1, -2).unsqueeze(1)
        p_f, R_f, v_f, w_f, q_f, qd_f = self.ref_state(fut)
        Rt = R_f.transpose(-1, -2)
        dp = mv3(Ht, p_f - self.root_p[f].unsqueeze(1))
        rot = mat_to_6d(mm3(Ht, R_f))
        v_loc, w_loc = (Rt @ v_f.unsqueeze(-1)).squeeze(-1), (Rt @ w_f.unsqueeze(-1)).squeeze(-1)
        feats = torch.cat((dp, rot, v_loc, w_loc, q_f, qd_f * 0.1), -1)
        return feats.reshape(f.shape[0], -1)
