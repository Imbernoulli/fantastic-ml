"""Motion-tracking simulator on mjlab (MuJoCo-Warp).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`algo.mdp`, and resets episodes to
reference-motion states drawn by return-based bin sampling (SuperMimic paper Appendix D.1). The scene, the
simulation settings, domain randomization (:mod:`algo.dr`) and observation noise follow ``RobotSpec``: they are
those of the task's reference environment, so a transition here is a transition there.

Frames: a world at reference frame ``f`` holds the state reached for frame ``f``; a step is rewarded against frame
``f + 1`` (the reference environment's command frame) and then ``f`` advances.
"""

from __future__ import annotations

import torch
import mujoco_warp as mjwarp
import warp as wp
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from algo.dr import DomainRandomizer, XiLayout
from algo.mdp import MAX_STEP_REWARD, MDP, flatten_state
from algo.motion import CONTROL_DT, MotionLib
from algo.robot import RobotSpec
from algo.rotations import euler_xyz_to_mat, mat_to_quat, quat_to_mat


# A python scalar written through a tensor index (x[ids] = 0.0) is copied host-to-device from pageable memory, which
# synchronizes the stream: 13 of the 14 host syncs per training step came from the reset path.
# The same writes with a device-side 0-dim value do not synchronize and give identical values.
def _dev_scalar(t: torch.Tensor, v):
    return torch.full((), v, dtype=t.dtype, device=t.device)


def _clear_state(data, env_ids=None) -> None:  # mjlab EntityData.clear_state without host syncs
    if data.is_actuated:
        env_ids = data._resolve_env_ids(env_ids)
        for t in (data.joint_pos_target, data.joint_vel_target, data.joint_effort_target, data.tendon_len_target,
                  data.tendon_vel_target, data.tendon_effort_target, data.site_effort_target):  # fmt: skip
            t[env_ids] = _dev_scalar(t, 0.0)


def _entity_reset(entity, env_ids=None) -> None:  # mjlab Entity.reset without host syncs
    _clear_state(entity._data, env_ids)
    flags = entity._cleared_joint_pos_target
    flags[slice(None) if env_ids is None else env_ids] = _dev_scalar(flags, True)
    for act in entity._actuators:
        act.reset(env_ids)


def _scene_reset(scene, env_ids=None) -> None:  # mjlab Scene.reset over the entity reset above
    for entity in scene._entities.values():
        _entity_reset(entity, env_ids)
    for sensor in scene._sensors.values():
        sensor.reset(env_ids)


def _sim_reset(sim, env_ids=None) -> None:  # mjlab Simulation.reset without host syncs
    with wp.ScopedDevice(sim.wp_device):
        mask = sim._reset_mask
        if env_ids is None:
            mask.fill_(True)
        else:
            mask.fill_(False)
            mask[env_ids] = _dev_scalar(mask._tensor, True)
        if sim.use_cuda_graph and sim.reset_graph is not None:
            wp.capture_launch(sim.reset_graph)
        else:
            mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
    sim._notify_data_changed()


def make_scene_cfg(robot: RobotSpec, num_envs: int) -> SceneCfg:
    return SceneCfg(
        num_envs=num_envs,
        env_spacing=0.0,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": robot.robot_cfg()},
    )


def make_sim(robot: RobotSpec) -> SimulationCfg:
    return robot.sim_cfg()


def _bin_ema_w(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float) -> torch.Tensor:
    """_bin_ema over the samples with weight wt = 1 (the others weight 0): fixed size, no host-side selection."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x * wt)
    cnt = torch.zeros_like(stat).index_add_(0, bins, wt)
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


def _bin_ema(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, old: float) -> torch.Tensor:
    """EMA update of per-bin statistics with possibly repeated bin indices: the samples of a bin are averaged, then
    one EMA step is taken for every bin that received at least one sample (no host sync)."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x)
    cnt = torch.zeros_like(stat).index_add_(0, bins, torch.ones_like(x))
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


class TrackingSim:
    """Batched motion-tracking simulator for the robot of ``robot``."""

    def __init__(self, sim_cfg: SimulationCfg, num_envs: int, robot: RobotSpec, motion: MotionLib, mdp: MDP,
                 device: str, gamma: float = 0.99, eval_mode: bool = False, reset_noise: bool = True,
                 randomize: bool | None = None, fail_reset: float = 0.0, bin_fix: bool = False):  # fmt: skip
        """``randomize`` (default: not eval_mode) switches domain randomization and observation noise;
        ``eval_mode`` switches evaluation bookkeeping (no auto-reset, episode starts exactly on the reference)."""
        self.device = device
        self.scene = Scene(make_scene_cfg(robot, num_envs), device=device)
        self.sim = Simulation(num_envs=num_envs, cfg=sim_cfg, spec=self.scene.spec,
                              variant_info=self.scene.collect_variant_info(), device=device)  # fmt: skip
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == list(robot.joint_names), self.robot.joint_names
        self.N = num_envs
        self.J = robot.num_joints
        self.spec = robot
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.decimation, self.physics_dt = robot.decimation, CONTROL_DT / robot.decimation
        assert abs(self.sim.mj_model.opt.timestep - self.physics_dt) < 1e-12, self.sim.mj_model.opt.timestep
        self.eval_mode = eval_mode
        self.randomize = (not eval_mode) if randomize is None else randomize
        self.max_episode_steps = robot.max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        dev = self.device
        self.default_q = self.robot.data.default_joint_pos[0].clone()
        assert torch.allclose(self.default_q, mdp.default_q), "default pose of the entity and of the MDP heads differ"
        self.alpha = torch.tensor(robot.action_scale_list(), device=dev)

        # ---- sim context xi (layout in algo.dr: friction, joint offsets, com offset) ----
        self.layout = XiLayout(robot, dev)
        assert self.layout.dim == mdp.xi_dim, (self.layout.dim, mdp.xi_dim)
        self.xi = torch.zeros(self.N, self.layout.dim, device=dev)
        self.randomizer = DomainRandomizer(robot, self.layout, self, eval_mode=not self.randomize)
        self.randomizer.startup(self.xi)

        # ---- sensing ----
        self._obs = self._obs_R = None

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, self.J, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        # share of resets sent one bin before recent failure points (per-bin termination rate)
        self.fail_reset = fail_reset
        self.track_fail = fail_reset > 0
        # index_put_ with duplicate bin indices keeps one arbitrary episode per bin and step (undefined
        # behaviour); bin_fix averages the episodes of a bin first (as supermimic_vibed's update_bin_returns)
        self.bin_fix = bin_fix
        # externally set reset distribution (train.py: the frontier regions of failing clips), mixed in with share
        # focus_share
        self.focus_q, self.focus_share = None, 0.0
        self.focus_static, self.focus_share_t = False, None  # use_static_focus()
        # a reset in the middle of a clip records the previous action as the one that holds the reset pose,
        # (q - q0) / alpha, which is the actuator target the reset writes; starts on a clip's first frame keep a_prev = 0,
        # as the evaluation. Default off (a_prev = 0 for every reset)
        self.aprev_ref = False
        self.aprev_gate = None  # 0-dim bool tensor that switches aprev_ref on / off in place (train.py's schedule)
        self.exam = None  # set_exam: mask of the exam worlds
        self.bin_fail = torch.zeros(motion.num_bins, device=dev)
        prev = torch.arange(motion.num_bins, device=dev) - 1
        self.bin_prev = torch.where((prev >= 0) & (motion.bin_clip[prev.clamp(min=0)] == motion.bin_clip), prev, prev + 1)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    @property
    def num_envs(self) -> int:
        return self.N

    def set_exam(self, n_ex: int, clips: torch.Tensor):
        """Worlds N - n_ex .. N - 1 run exam episodes, as the evaluation runs a clip (from its first frame to its end,
        no episode cap) but in training conditions (randomization, reset and observation noise); train.py collects them
        with the Polyak policy plus noise. Each episode takes a clip drawn uniformly from ``clips`` unless a sampler is
        set. Their episode ends do not enter the reset statistics (bin_G, bin_fail): only their data are used."""
        assert not self.eval_mode
        dev = self.device
        self.exam = torch.arange(self.N, device=dev) >= self.N - n_ex
        self.exam_clips = clips
        self.exam_sampler = None  # n -> clip ids (default: uniform over clips)
        # (mask of the n_ex exam worlds being reset) -> a clip id for every exam world (capturable)
        self.exam_sampler_masked, self.n_ex = None, n_ex
        self.max_ep_base = self.max_episode_steps
        self.max_episode_steps = torch.where(self.exam, 10**9, self.max_episode_steps)
        ids = self.exam.nonzero(as_tuple=False).squeeze(-1)
        self.reset(ids, self.exam_frames(len(ids)))

    def set_exam_active(self, n_act: int) -> torch.Tensor:
        """Of the n_ex exam slots (the last n_ex worlds) the last n_act run exam episodes; the others run practice
        episodes. self.exam and the episode cap change in place (captured graphs follow them). Returns the mask of the
        worlds whose role changed (the caller resets them)."""
        assert 0 <= n_act <= self.n_ex
        new = torch.arange(self.N, device=self.device) >= self.N - n_act
        changed = new != self.exam
        self.exam.copy_(new)
        self.max_episode_steps.copy_(torch.where(self.exam, 10**9, self.max_ep_base))
        return changed

    def exam_frames(self, n: int) -> torch.Tensor:
        if self.exam_sampler is not None:
            return self.motion.clip_start[self.exam_sampler(n)]
        c = self.exam_clips[torch.randint(0, len(self.exam_clips), (n,), device=self.device)]
        return self.motion.clip_start[c]

    # ------------------------------------------------------------------ state
    def state(self):
        # root state from the free joint (qpos/qvel are current after a step; derived xpos lag a substep)
        idx = self.robot.indexing
        root_q = self.sim.data.qpos[:, idx.free_joint_q_adr]
        root_v = self.sim.data.qvel[:, idx.free_joint_v_adr]
        p = root_q[:, :3] - self.scene.env_origins
        R = quat_to_mat(root_q[:, 3:7])  # MuJoCo uses wxyz
        # free joint velocity: world-frame linear velocity of the root origin, angular velocity in the root frame
        w = (R @ root_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
        d = self.robot.data
        return (p, R, root_v[:, :3].clone(), w, d.joint_pos.clone(), d.joint_vel.clone())

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int, gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``gate`` (reset_masked): a 0-dim bool; the running average bin_w_avg only advances where it is true (the
        eager reset samples only when an episode ended)."""
        m = self.motion
        soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        if gate is None:
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        else:
            self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
        probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:
            fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail)
            fail = fail / fail.sum().clamp(min=1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fail.sum() > 0, fail, probs)
        if self.focus_static:  # reset_masked: device-side focus (share 0 leaves probs bitwise unchanged)
            probs = (1 - self.focus_share_t) * probs + self.focus_share_t * self.focus_q
        elif self.focus_q is not None and self.focus_share > 0:
            probs = (1 - self.focus_share) * probs + self.focus_share * self.focus_q
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        end = m.bin_end[bins]  # = min(start + 50, clip end); a clip's short last bin is merged (MotionLib.merge_tail_bins)
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return f, bins

    def _reset_state(self, frames: torch.Tensor):
        """The reference state at ``frames`` with the reference environment's reset perturbation: uniform offsets
        of the root pose (orientation as roll, pitch, yaw about the world axes), the root twist and the joint
        positions, the joints then clipped to their soft limits."""
        n, dev, c = len(frames), self.device, self.spec.dr
        p, R, v, w, q, qd = (x.clone() for x in self.motion.ref_state(frames))
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(n, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = euler_xyz_to_mat(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        q = torch.clamp(q, self.mdp.soft_lo, self.mdp.soft_hi)
        return p, R, v, w, q, qd

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.motion.frame_bin[frames]
        p, R, v, w, q, qd = self._reset_state(frames)
        # mjlab's reset clears solver warm-start data and actuator targets, so it runs before the writes
        _sim_reset(self.sim, env_ids)
        _scene_reset(self.scene, env_ids)
        pose = torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim(q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(qd, env_ids=env_ids)
        self.robot.data.joint_pos_target[env_ids] = q  # see step_core
        self.f[env_ids] = frames
        self.ep_step.index_fill_(0, env_ids, 0)  # index_fill_: no host sync (see _dev_scalar)
        self.a_prev.index_fill_(0, env_ids, 0.0)
        if self.aprev_ref and not self.eval_mode:
            first = frames == self.motion.clip_start[self.motion.clip_id[frames]]
            if self.aprev_gate is not None:
                first = first | ~self.aprev_gate
            self.a_prev[env_ids] = torch.where(first.unsqueeze(-1), 0.0, (q - self.default_q) / self.alpha)
        self.start_bin[env_ids] = bins
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0)
        self.ep_ret.index_fill_(0, env_ids, 0.0)
        self.randomizer.reset(self.xi, env_ids)  # after scene.reset, which would restore actuator defaults

    def use_static_focus(self):
        """Keep the focus distribution and share in fixed device tensors (updated in place by set_focus), so a captured
        reset_masked follows them."""
        self.focus_static = True
        self.focus_q = torch.full((self.motion.num_bins,), 1.0 / self.motion.num_bins, device=self.device)
        self.focus_share_t = torch.zeros((), device=self.device)

    def set_focus(self, q: torch.Tensor, share: float):
        if self.focus_static:
            self.focus_q.copy_(q), self.focus_share_t.fill_(share)
        else:
            self.focus_q, self.focus_share = q, share

    def reset_masked(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        """reset() of the worlds where ``mask`` is true, as fixed-size masked updates of all worlds (no host-side ids, so
        it can be captured in a CUDA graph). Worlds outside the mask are left bitwise unchanged; the reset worlds get the
        same values as reset() would give them for the same frames and random draws (random draws are made for all
        worlds, so the random stream differs from reset()). Only the configuration used here is supported: no actuator
        delays, no sensors with state."""
        assert not self.eval_mode
        N, m = self.N, self.motion
        d = mask
        d1 = d.unsqueeze(-1)
        if frames is None:
            frames, bins = self.sample_frames(N, gate=d.any())
            if self.exam is not None:  # exam episodes start on a clip's first frame (the last n_ex worlds)
                n = self.n_ex
                ex = self.exam[N - n :]  # active exam slots (all of them unless train.py's schedule lowers the share)
                if self.exam_sampler_masked is not None:
                    ec = self.exam_sampler_masked(d[N - n :] & ex)
                else:
                    ec = self.exam_clips[(torch.rand(n, device=self.device) * len(self.exam_clips)).long().clamp(max=len(self.exam_clips) - 1)]
                ef = m.clip_start[ec]
                ef, eb = torch.where(ex, ef, frames[N - n :]), torch.where(ex, m.frame_bin[ef], bins[N - n :])
                frames, bins = torch.cat((frames[: N - n], ef)), torch.cat((bins[: N - n], eb))
        else:
            bins = m.frame_bin[frames]
        p, R, v, w, q, qd = self._reset_state(frames)
        # Simulation.reset (solver warm start, controls, ...) of the masked worlds, before the writes
        sim = self.sim
        sim._reset_mask.copy_(d)
        with wp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and sim.reset_graph is not None:
                wp.capture_launch(sim.reset_graph)
            else:
                mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        sim._notify_data_changed()
        # Scene.reset: the robot's actuator targets (no actuator delays; the terrain has no state)
        ed = self.robot.data
        for t in (ed.joint_pos_target, ed.joint_vel_target, ed.joint_effort_target, ed.tendon_len_target,
                  ed.tendon_vel_target, ed.tendon_effort_target, ed.site_effort_target):  # fmt: skip
            t.masked_fill_(d.view(-1, *([1] * (t.dim() - 1))), 0.0)
        # the writes of reset(): root pose, root velocity (angular in the new root frame), joints, position targets
        idx = self.robot.indexing
        qa, va = idx.free_joint_q_adr, idx.free_joint_v_adr
        qpos, qvel = sim.data.qpos, sim.data.qvel
        pose = torch.cat((p + self.scene.env_origins, mat_to_quat(R)), -1)
        qpos[:, qa] = torch.where(d1, pose, qpos[:, qa])
        qvel[:, va] = torch.where(d1, torch.cat((v, quat_apply_inverse(pose[:, 3:7], w)), -1), qvel[:, va])
        qpos[:, idx.joint_q_adr] = torch.where(d1, q, qpos[:, idx.joint_q_adr])
        qvel[:, idx.joint_v_adr] = torch.where(d1, qd, qvel[:, idx.joint_v_adr])
        ed.joint_pos_target.copy_(torch.where(d1, q, ed.joint_pos_target))
        self.f.copy_(torch.where(d, frames, self.f))
        self.ep_step.masked_fill_(d, 0)
        self.a_prev.masked_fill_(d1, 0.0)
        if self.aprev_ref and not self.eval_mode:
            mid = d & (frames != self.motion.clip_start[self.motion.clip_id[frames]])
            if self.aprev_gate is not None:
                mid = mid & self.aprev_gate
            self.a_prev.copy_(torch.where(mid.unsqueeze(-1), (q - self.default_q) / self.alpha, self.a_prev))
        self.start_bin.copy_(torch.where(d, bins, self.start_bin))
        self.ep_disc_ret.masked_fill_(d, 0.0)
        self.ep_ret.masked_fill_(d, 0.0)
        self.randomizer.reset_masked(self.xi, d)

    def step_tail_masked(self, out: dict) -> dict:
        """step_tail() without host-side ids (capturable): bin statistics of the ended episodes and reset_masked. Instead
        of per-episode tensors, out gets n_done and the sums ep_len_sum / ep_ret_norm_sum over the ended episodes."""
        assert self.bin_fix, "reset_masked needs --bin_fix (the index_put_ update keeps an arbitrary episode per bin)"
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.float()
        T = self.ep_step.float()
        boot = torch.where(term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma))
        G = self.ep_disc_ret + boot
        fb = self.motion.frame_bin[f.clamp(max=self.motion.num_frames - 1)]
        if self.exam is not None:  # exam episodes: outside the statistics (as step_tail)
            dw = (done & ~self.exam).float()
        self.bin_G.copy_(_bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        if self.track_fail:
            bf = torch.where(dw.sum() > 0, self.bin_fail * 0.999, self.bin_fail)
            self.bin_fail.copy_(_bin_ema_w(bf, fb, term.float(), dw, 0.9))
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * MAX_STEP_REWARD) * dw).sum()
        self.reset_masked(done)
        return out

    def refresh(self):
        """Recompute derived quantities (body poses) so the robot's mjlab data match ``state()`` after a reset."""
        self.sim.forward()

    # ------------------------------------------------------------------ observation
    def observe(self) -> torch.Tensor:
        """Policy observation of the current state (training: noisy; eval: noise-free)."""
        S = self.state()
        o = self.mdp.obs(S, self.a_prev, self.xi, self.f)
        self._obs = self.mdp.add_noise(o) if self.randomize else o
        self._obs_R = S[1]
        return self._obs

    def fresh_history(self, hist: int) -> torch.Tensor:
        """The observation history of a world that has just been reset, from the last observe()
        (:meth:`algo.mdp.MDP.fresh_history`)."""
        return self.mdp.fresh_history(self._obs, self._obs_R, self.f, hist)

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor) -> dict:
        out = self.step_core(a)
        if self.eval_mode:
            self.failed_eval |= out["term"] & ~self.done_eval
            self.done_eval |= out["done"]
            return out
        return self.step_tail(out)

    def step_core(self, a: torch.Tensor) -> dict:
        """The step up to the episode ends: no host synchronization, so it can be captured in a CUDA
        graph (train.py --collect_graph). The simulator wrapper rebinds f, ep_step and a_prev."""
        self._obs = None
        S = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        # the reference environment's setpoint: default pose + scaled action, then the encoder offset (same order of
        # operations, so the controls are bitwise the same)
        target = self.default_q + self.alpha * a + xi[:, 1 : 1 + self.J]
        # written into the entity's target tensor directly: Entity.set_joint_position_target also clears a flag with a
        # host scalar, which synchronizes the stream and cannot be captured (the flag is only read by
        # write_data_to_sim(env_ids), which this wrapper does not use)
        self.robot.data.joint_pos_target.copy_(target)
        for _ in range(self.decimation):
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(self.physics_dt)
        S1 = self.state()
        f1 = f + 1
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True)
        term = self.mdp.termination(S1, f1)
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        out = {
            "s": flatten_state(S), "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms, "cut": done,
        }  # fmt: skip
        # bookkeeping
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        return out

    def step_tail(self, out: dict) -> dict:
        """Episode ends of a training step: bin statistics and resets of the ended episodes (host-side ids)."""
        done, term, f = out["done"], out["term"], out["f"]
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        ids_ex = None
        if self.exam is not None and len(ids) > 0:  # exam episodes restart on a clip's first frame, outside the statistics
            ex = self.exam[ids]
            ids_ex, ids = ids[ex], ids[~ex]
        if len(ids) > 0:
            # bin return estimate; truncated episodes bootstrap with their mean reward
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            if self.bin_fix:
                self.bin_G.copy_(_bin_ema(self.bin_G, b, G, 0.8))
            else:
                self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            if self.fail_reset > 0:
                # termination rate of the bin where each episode ended (decays toward 0 as bins are mastered)
                fb = self.motion.frame_bin[f[ids].clamp(max=self.motion.num_frames - 1)]
                self.bin_fail.mul_(0.999)  # bins no episode ends in any more fade out
                if self.bin_fix:
                    self.bin_fail.copy_(_bin_ema(self.bin_fail, fb, term[ids].float(), 0.9))
                else:
                    self.bin_fail.index_put_((fb,), 0.9 * self.bin_fail[fb] + 0.1 * term[ids].float())
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * MAX_STEP_REWARD)
            self.reset(ids)
        if ids_ex is not None and len(ids_ex) > 0:
            self.reset(ids_ex, self.exam_frames(len(ids_ex)))
        return out
