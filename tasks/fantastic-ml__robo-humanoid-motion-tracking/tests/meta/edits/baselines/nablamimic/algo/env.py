"""Motion-tracking environment on the differentiable simulation.

The physics is one differentiable control step of the task's robot (``tracklab.diffsim.DiffSim``), the reward and
termination are the task's (``tracklab.diffsim.TrackingTerms``), evaluated on the state after the step. Everything
is batched over worlds; a state is a ``State`` of tensors.

Frames: a world at reference frame ``f`` holds the state reached for frame ``f``; a step is rewarded against frame
``min(f + 1, last frame of the clip)`` and then ``f`` advances to it.

- actions: joint setpoints ``base + action_scale * action`` with ``base`` the default pose, or with residual actions
  the joint angles of the reference frame the step moves to; the reward's action-rate term is on the commanded
  setpoints in both cases, so the reward is the task's reward of the same setpoints;
- policy input: a 10-frame history of 93-d proprioception with sensor noise, the next 10 reference frames (68-d
  each, reference-intrinsic) and the orientation of the reference anchor in the robot's anchor frame (6-d);
- per-episode randomization: foot friction, encoder offsets, torso centre-of-mass offset (the task's ranges);
- privileged critic input: clean proprioception, goal, root errors, anchor pose and the randomization context.
"""

from __future__ import annotations

import dataclasses

import torch

from tracklab import diffsim, task

HIST, FUTURE = 10, 10
PROPRIO_DIM, GOAL_FRAME_DIM, ANCHOR_DIM = 93, 68, 9
ANCHOR_ORI = slice(3, 9)  # the orientation part of the anchor-relative pose
SCALE_JOINT_VEL, SCALE_ANG_VEL = 1.0 / 5.0, 1.0 / 2.0
RESET_POS = (0.05, 0.05, 0.01)
RESET_RPY = (0.1, 0.1, 0.2)
RESET_VEL = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)
RESET_JOINT = 0.1
ANCHOR_NOISE = 0.05


@dataclasses.dataclass
class State:
    qpos: torch.Tensor  # [B, 36]
    qvel: torch.Tensor  # [B, 35]
    warm: torch.Tensor  # [B, 35] solver warm start
    frame: torch.Tensor  # [B] reference frame the robot is at
    ep: torch.Tensor  # [B] steps since reset
    hist: torch.Tensor  # [B, HIST, 93] noisy proprioception, newest last
    prev_a: torch.Tensor  # [B, 29] previous policy output
    friction: torch.Tensor  # [B]
    enc_bias: torch.Tensor  # [B, 29]
    com: torch.Tensor  # [B, 3]

    def fields(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, f.name) for f in dataclasses.fields(self))

    def detach(self) -> "State":
        return State(*(x.detach() for x in self.fields()))

    def index(self, idx: torch.Tensor) -> "State":
        return State(*(x[idx] for x in self.fields()))


def select(mask: torch.Tensor, a: State, b: State) -> State:
    """Rows of ``a`` where ``mask``, of ``b`` elsewhere."""
    return State(*(torch.where(mask.view(-1, *([1] * (x.dim() - 1))), x, y)
                   for x, y in zip(a.fields(), b.fields(), strict=True)))


def axis_angle_quat(rotvec: torch.Tensor) -> torch.Tensor:
    angle = rotvec.norm(dim=-1, keepdim=True)
    axis = rotvec / (angle + 1e-9)
    return torch.cat([torch.cos(angle / 2), axis * torch.sin(angle / 2)], -1)


def quat_to_columns(q: torch.Tensor) -> torch.Tensor:
    """The first two columns of the rotation matrix of ``q`` [..., 6]."""
    w, x, y, z = q.unbind(-1)
    c0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    c1 = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    return torch.cat([c0, c1], -1)


def goal_features(joint_pos, joint_vel, root_pos, root_quat, root_lin_vel_w, root_ang_vel_w, default_joint_pos):
    """Reference-intrinsic features of reference frames [..., 68]: joint positions relative to the default pose,
    scaled joint velocities, gravity and scaled angular velocity in the root frame, linear velocity in the heading
    frame, root height."""
    inv = diffsim.quat_conjugate(root_quat)
    gravity = diffsim.projected_gravity(root_quat)
    ang_b = diffsim.quat_rotate(inv, root_ang_vel_w)
    lin_h = diffsim.quat_rotate(diffsim.quat_conjugate(diffsim.yaw_quat(root_quat)), root_lin_vel_w)
    return torch.cat([joint_pos - default_joint_pos, joint_vel * SCALE_JOINT_VEL, gravity, ang_b * SCALE_ANG_VEL,
                      lin_h, root_pos[..., 2:3]], -1)


class TrackingEnv:
    def __init__(self, lib: task.MotionLibrary, sim: diffsim.DiffSim, terms: diffsim.TrackingTerms, *,
                 residual_action: bool, max_episode_steps: int, generator: torch.Generator,
                 randomize: bool = True, obs_noise: bool = True, reset_noise: bool = True):
        c = self.const = sim.const
        dev = self.device = sim.device
        self.sim, self.terms, self.gen = sim, terms, generator
        self.residual_action, self.max_episode_steps = residual_action, max_episode_steps
        self.randomize, self.obs_noise, self.reset_noise = randomize, obs_noise, reset_noise
        self.nu = c.nu
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
        self.q0, self.action_scale = t(c.default_joint_pos), t(c.action_scale)
        self.soft_lo, self.soft_hi = t(c.soft_joint_limits[:, 0]), t(c.soft_joint_limits[:, 1])
        self.term_height, self.term_tilt = c.term_height, c.term_tilt
        self.max_reward = terms.max_step_reward
        noise = task.SENSOR_NOISE_HALF_WIDTHS
        self.noise_lim = torch.cat([
            torch.full((self.nu,), noise["joint_pos"]), torch.full((self.nu,), noise["joint_vel"] * SCALE_JOINT_VEL),
            torch.full((3,), noise["base_ang_vel"] * SCALE_ANG_VEL), torch.full((3,), noise["projected_gravity"]),
            torch.zeros(self.nu)]).to(dev)
        self.com_lim = t([max(abs(lo), abs(hi)) for lo, hi in c.com_range])
        self.friction_range, self.bias_range = c.friction_range, c.encoder_bias_range

        self.goal_ref_dim = FUTURE * GOAL_FRAME_DIM
        self.anchor_dim = ANCHOR_ORI.stop - ANCHOR_ORI.start
        self.hist_dim = HIST * PROPRIO_DIM
        self.xi_dim = 1 + self.nu + 3
        self.critic_dim = PROPRIO_DIM + self.goal_ref_dim + self.anchor_dim + 1 + 3 + ANCHOR_DIM + self.xi_dim
        self._future = torch.arange(FUTURE, device=dev)
        self.set_library(lib)

    def set_library(self, lib: task.MotionLibrary) -> None:
        """(Re)build the per-frame reference tables from a motion library (a working set of a larger one)."""
        dev, terms = self.device, self.terms
        self.lib = lib
        self.ref_qpos = self.ref_qvel = self.goal_feat = self.ref_body = None  # free the previous tables first
        self.n_frames = lib.num_frames
        self.ref_qpos, self.ref_qvel = diffsim.reference_state(lib, torch.arange(self.n_frames, device=dev))
        self.ref_last = (lib.clip_end[lib.clip_of_frame] - 1).to(dev)
        self.valid = torch.arange(self.n_frames, device=dev) < self.ref_last  # at least one step left
        self.goal_feat = goal_features(lib.joint_pos, lib.joint_vel, lib.root_pos_w, lib.root_quat_w,
                                       lib.root_lin_vel_w, lib.root_ang_vel_w, self.q0)
        body = [[], [], [], []]
        with torch.no_grad():
            for start in range(0, self.n_frames, 262144):  # in pieces: the library may hold millions of frames
                piece = slice(start, min(start + 262144, self.n_frames))
                for out, x in zip(body, terms.body_state(self.ref_qpos[piece], self.ref_qvel[piece]), strict=True):
                    out.append(x)
        self.ref_body = tuple(torch.cat(x) for x in body)  # pos, quat, lin vel, ang vel of the tracked bodies

    # ---------------------------------------------------------------- random numbers
    def _uniform(self, shape, lo=-1.0, hi=1.0) -> torch.Tensor:
        return torch.rand(shape, generator=self.gen, device=self.device) * (hi - lo) + lo

    def _normal(self, shape) -> torch.Tensor:
        return torch.randn(shape, generator=self.gen, device=self.device)

    # ---------------------------------------------------------------- observations
    def proprio(self, qpos, qvel, enc_bias, prev_a) -> torch.Tensor:
        return torch.cat([
            qpos[:, 7:] - self.q0 + enc_bias, qvel[:, 6:] * SCALE_JOINT_VEL, qvel[:, 3:6] * SCALE_ANG_VEL,
            diffsim.projected_gravity(qpos[:, 3:7]), prev_a], -1)

    def _noise(self, n: int) -> torch.Tensor:
        return self._uniform((n, PROPRIO_DIM)) * self.noise_lim

    def anchor_rel(self, qpos, frame) -> torch.Tensor:
        """Reference anchor pose in the robot anchor frame: position (3) and the first two rotation columns (6)."""
        ra_p, ra_q = qpos[:, :3], qpos[:, 3:7]
        ma_p, ma_q = self.ref_qpos[frame, :3], self.ref_qpos[frame, 3:7]
        inv = diffsim.quat_conjugate(ra_q)
        pos = diffsim.quat_rotate(inv, ma_p - ra_p)
        return torch.cat([pos, quat_to_columns(diffsim.quat_multiply(inv, ma_q))], -1)

    def goal_ref(self, frame) -> torch.Tensor:
        """The goal's reference part (the next FUTURE frames' features): a function of the frame index alone."""
        idx = torch.minimum(frame[:, None] + self._future, self.ref_last[frame][:, None])
        return self.goal_feat[idx].reshape(frame.shape[0], -1)

    def policy_obs(self, state: State, noisy: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """(history [B, HIST * 93], anchor orientation [B, 6]) seen by the decoder beside the encoder's output."""
        a = self.anchor_rel(state.qpos, state.frame)[:, ANCHOR_ORI]
        if noisy and self.obs_noise:
            a = a + self._uniform(a.shape) * ANCHOR_NOISE
        return state.hist.reshape(state.hist.shape[0], -1), a

    def critic_obs(self, state: State) -> torch.Tensor:
        qpos, qvel = state.qpos, state.qvel
        rq = self.ref_qpos[state.frame]
        qy_inv = diffsim.quat_conjugate(diffsim.yaw_quat(qpos[:, 3:7]))
        root_err = torch.cat([qpos[:, 2:3] - rq[:, 2:3], diffsim.quat_rotate(qy_inv, qvel[:, :3])], -1)
        lo, hi = self.friction_range
        xi_n = torch.cat([((state.friction - 0.5 * (lo + hi)) / (0.5 * (hi - lo)))[:, None],
                          state.enc_bias / self.bias_range[1], state.com / 0.05], -1)
        anchor = self.anchor_rel(qpos, state.frame)
        return torch.cat([self.proprio(qpos, qvel, state.enc_bias, state.prev_a), self.goal_ref(state.frame),
                          anchor[:, ANCHOR_ORI], root_err, anchor, xi_n], -1)

    # ---------------------------------------------------------------- reset / step
    def reset(self, frame: torch.Tensor) -> State:
        """Episode starts at reference frames ``frame`` [B]."""
        n, dev = frame.shape[0], self.device
        qpos, qvel = self.ref_qpos[frame].clone(), self.ref_qvel[frame].clone()
        if self.reset_noise:
            lim = lambda v: torch.as_tensor(v, device=dev)  # noqa: E731
            qpos[:, :3] += self._uniform((n, 3)) * lim(RESET_POS)
            dq = axis_angle_quat(self._uniform((n, 3)) * lim(RESET_RPY))
            qpos[:, 3:7] = diffsim.quat_multiply(dq, qpos[:, 3:7])
            qvel[:, :6] += self._uniform((n, 6)) * lim(RESET_VEL)
            qpos[:, 7:] = torch.clamp(qpos[:, 7:] + self._uniform((n, self.nu)) * RESET_JOINT, self.soft_lo, self.soft_hi)
        if self.randomize:
            friction = self._uniform((n,), *self.friction_range)
            enc_bias = self._uniform((n, self.nu), *self.bias_range)
            com = self._uniform((n, 3)) * self.com_lim
        else:
            friction = torch.full((n,), diffsim.NOMINAL_FRICTION, device=dev)
            enc_bias, com = torch.zeros(n, self.nu, device=dev), torch.zeros(n, 3, device=dev)
        zero_a = torch.zeros(n, self.nu, device=dev)
        p0 = self.proprio(qpos, qvel, enc_bias, zero_a)
        if self.obs_noise:
            p0 = p0 + self._noise(n)
        hist = p0[:, None].repeat(1, HIST, 1)
        return State(qpos, qvel, torch.zeros(n, self.const.nv, device=dev), frame.clone(),
                     torch.zeros(n, dtype=torch.long, device=dev), hist, zero_a, friction, enc_bias, com)

    def action_base(self, frame: torch.Tensor) -> torch.Tensor:
        """The setpoint an action of 0 commands: the default pose, or with residual actions the joint angles of the
        reference frame the step moves to."""
        if self.residual_action:
            return self.ref_qpos[torch.minimum(frame + 1, self.ref_last[frame]), 7:]
        return self.q0.expand(frame.shape[0], -1)

    def action_change(self, action, prev: State) -> torch.Tensor:
        """The action-rate term's argument (per joint, action units): the change of the commanded setpoint over the
        action scale, with the default pose as the setpoint before a reset state."""
        if not self.residual_action:
            return action - prev.prev_a
        f = prev.frame
        base = self.action_base(f)
        fresh = (prev.ep == 0) | ((prev.prev_a == 0).all(-1) & (prev.hist == prev.hist[:, :1]).all(-1).all(-1))
        return torch.where(fresh[:, None], action + (base - self.q0) / self.action_scale,
                           action - prev.prev_a + (base - self.ref_qpos[f, 7:]) / self.action_scale)

    def step(self, state: State, action: torch.Tensor) -> State:
        """The next state (reference frame advanced)."""
        setpoint = self.action_base(state.frame) + self.action_scale * action - state.enc_bias
        qpos, qvel, warm = self.sim.step(state.qpos, state.qvel, setpoint, state.warm, friction=state.friction,
                                         com_offset=state.com)
        frame = torch.minimum(state.frame + 1, self.ref_last[state.frame])
        p = self.proprio(qpos, qvel, state.enc_bias, action)
        if self.obs_noise:
            p = p + self._noise(p.shape[0])
        hist = torch.cat([state.hist[:, 1:], p[:, None]], 1)
        return State(qpos, qvel, warm, frame, state.ep + 1, hist, action, state.friction, state.enc_bias, state.com)

    # ---------------------------------------------------------------- reward / termination
    def reward(self, state: State, action: torch.Tensor, prev: State):
        """The task's reward of the step that led to ``state`` (taken with ``action`` in ``prev``) and its terms."""
        body = self.terms.body_state(state.qpos, state.qvel)
        reference = tuple(x[state.frame] for x in self.ref_body)
        change = self.action_change(action, prev)
        return self.terms.reward(body, reference, state.qpos[:, 7:], change, torch.zeros_like(change))

    def margins(self, state: State) -> tuple[torch.Tensor, torch.Tensor]:
        """The two quantities of the task's termination for the root anchor: |height error| and |difference of the
        projected gravity's z component| against the reference frame."""
        rq = self.ref_qpos[state.frame]
        dz = (state.qpos[:, 2] - rq[:, 2]).abs()
        tilt = (diffsim.projected_gravity(state.qpos[:, 3:7])[:, 2] - diffsim.projected_gravity(rq[:, 3:7])[:, 2]).abs()
        return dz, tilt

    def terminated(self, state: State, dz: torch.Tensor, tilt: torch.Tensor) -> torch.Tensor:
        bad = ~torch.isfinite(state.qpos).all(-1) | ~torch.isfinite(state.qvel).all(-1)
        return (dz > self.term_height) | (tilt > self.term_tilt) | bad

    def clip_ended(self, state: State) -> torch.Tensor:
        return state.frame >= self.ref_last[state.frame]
