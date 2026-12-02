"""The policy in the task's deployment interface: a torch function of the eight policy inputs, built from the trainer's
JAX parameters at every hand-over.

The policy network (algo.nets.pi_apply) reads a history of observations (algo.mdp.MDP.obs: q - q0 - offset, qd, root
angular velocity, projected gravity, previous action, reference-relative root orientation) and a goal of the next K
reference frames (algo.motion.Motion.goal). Both are computed here from the eight inputs:

* the task's sensor frame holds the first five observation terms in another order;
* the reference window ``ref_*`` is centred on the command frame c at index ``REF_NOW``; the robot's current frame in
  the trainer's convention is f = c - 1, so history slot k (oldest first) belongs to reference frame c - 10 + k = window
  index k, and the K future frames f + 1 ... f + K are window indices ``REF_NOW`` ... ``REF_NOW + K - 1``. The window is
  clamped to the clip exactly as the motion library clamps its frames.

The networks run in single precision (the trainer's matmuls take bf16 inputs).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from tracklab import task


def _quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).reshape(q.shape[:-1] + (3, 3))  # fmt: skip


def _mm3(A, B):
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)


def _mv3(A, v):
    return (A * v.unsqueeze(-2)).sum(-1)


def _mat_to_6d(R):
    """First two columns, flattened row-major (algo.rot.mat_to_6d)."""
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))


def _yaw_mat(R):
    """Heading (yaw-only) rotation of R, from the projected x axis (algo.rot.yaw_mat)."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(R.shape[:-2] + (3, 3))


def _mlp(sizes) -> nn.Sequential:
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class DeployedPolicy(nn.Module):
    def __init__(self, obs_dim: int, goal_dim: int, num_joints: int, hist: int, goal_frames: int, enc_sizes, dec_sizes,
                 ref):  # fmt: skip
        """``enc_sizes`` / ``dec_sizes``: layer widths of the goal encoder and the decoder (inputs first); ``ref`` = (goal
        offset of q(f+1), q0, alpha) of the reference-pose action (algo.nets.pi_apply)."""
        super().__init__()
        assert hist == task.HISTORY and goal_frames <= task.REF_FUTURE + 1
        assert task.SENSOR_TERM_WIDTHS == (3, 3, num_joints, num_joints, num_joints)
        self.J, self.K, self.H = num_joints, goal_frames, hist
        self.enc, self.dec = _mlp(enc_sizes), _mlp(dec_sizes)
        off, q0, alpha = ref
        self.ref_off = int(off)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("goal_mean", torch.zeros(goal_dim))
        self.register_buffer("goal_var", torch.ones(goal_dim))
        self.register_buffer("ref_q0", torch.as_tensor(np.asarray(q0, np.float32)))
        self.register_buffer("ref_alpha", torch.as_tensor(np.asarray(alpha, np.float32)))

    @torch.no_grad()
    def load(self, avg) -> None:
        """Copy the averaged policy (params, normalizers) of the trainer (numpy leaves): weights are stored (in, out)."""
        params, bufs = avg
        for seq, layers in ((self.enc, params["enc"]), (self.dec, params["dec"])):
            lins = [m for m in seq if isinstance(m, nn.Linear)]
            assert len(lins) == len(layers)
            for lin, layer in zip(lins, layers):
                lin.weight.copy_(torch.as_tensor(np.asarray(layer["w"], np.float32).T))
                lin.bias.copy_(torch.as_tensor(np.asarray(layer["b"], np.float32)))
        self.obs_mean.copy_(torch.as_tensor(np.asarray(bufs["obs_norm"]["mean"], np.float32)))
        self.obs_var.copy_(torch.as_tensor(np.asarray(bufs["obs_norm"]["var"], np.float32)))
        self.goal_mean.copy_(torch.as_tensor(np.asarray(bufs["goal_norm"]["mean"], np.float32)))
        self.goal_var.copy_(torch.as_tensor(np.asarray(bufs["goal_norm"]["var"], np.float32)))

    def features(self, sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos, ref_root_quat,
                 ref_root_lin_vel, ref_root_ang_vel) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Observation history (B, 10, obs_dim) and goal (B, goal_dim) of the policy network."""
        J, K, H, now = self.J, self.K, self.H, task.REF_NOW
        g_b, ang_vel, q, qd, a_prev = sensor.split((3, 3, J, J, J), -1)
        Rt = _quat_to_mat(root_quat).transpose(-1, -2)
        rel = _mat_to_6d(_mm3(Rt, _quat_to_mat(ref_root_quat[:, now - H : now])))
        obs_hist = torch.cat((q, qd, ang_vel, g_b, a_prev, rel), -1)
        cur, fut = now - 1, slice(now, now + K)
        R_fut = _quat_to_mat(ref_root_quat[:, fut])
        Rt_fut = R_fut.transpose(-1, -2)
        Ht = _yaw_mat(_quat_to_mat(ref_root_quat[:, cur])).transpose(-1, -2).unsqueeze(1)
        dp = _mv3(Ht, ref_root_pos[:, fut] - ref_root_pos[:, cur : cur + 1])
        rot = _mat_to_6d(_mm3(Ht, R_fut))
        feats = torch.cat((dp, rot, _mv3(Rt_fut, ref_root_lin_vel[:, fut]), _mv3(Rt_fut, ref_root_ang_vel[:, fut]),
                           ref_joint_pos[:, fut], ref_joint_vel[:, fut] * 0.1), -1)  # fmt: skip
        return obs_hist, feats.flatten(1)

    def act(self, obs_hist, goal) -> torch.Tensor:
        """algo.nets.pi_apply in single precision."""
        o = ((obs_hist - self.obs_mean) / torch.sqrt(self.obs_var + 1e-4)).flatten(-2)
        z = torch.tanh(self.enc((goal - self.goal_mean) / torch.sqrt(self.goal_var + 1e-4)))
        a = self.dec(torch.cat((z, o), -1))
        return a + (goal[..., self.ref_off : self.ref_off + a.shape[-1]] - self.ref_q0) / self.ref_alpha

    def forward(self, sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos, ref_root_quat,
                ref_root_lin_vel, ref_root_ang_vel) -> torch.Tensor:  # fmt: skip
        obs_hist, goal = self.features(sensor, root_quat, ref_joint_pos, ref_joint_vel, ref_root_pos, ref_root_quat,
                                       ref_root_lin_vel, ref_root_ang_vel)  # fmt: skip
        return self.act(obs_hist, goal)
