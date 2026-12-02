"""First-order policy learning through the differentiable simulation, with per-sample gradient clipping and
gradient-derived action targets.

Every update:
  - a data collector (COLLECT_ENVS worlds running the policy with Gaussian action noise and return-weighted reset
    sampling over 1 s bins) takes 1 / UTD steps on average and writes its states into a FIFO replay;
  - NUM_ENVS windows of HORIZON steps start from states drawn uniformly from the filled replay and run through the
    differentiable simulation with Gaussian action noise; the objective is the discounted return over the window,
    bootstrapped with the critic at the window end and at time-outs / clip ends (not at terminations), with a smooth
    termination penalty in the reward and nothing counted after an episode end inside the window; in the backward
    pass each step's action cotangent is clipped per sample to ACT_COT_CLIP x the batch median;
  - action targets a_t + eta dJ/da_t (each sample's gradient clipped again to the median, eta set so that the RMS
    joint-setpoint step is a fixed number of radians, annealed with the learning rate) and a few regression steps of
    the actor onto them;
  - critic: TD(lambda) targets on the same windows, fit on the state each transition starts from.
The policy outputs offsets to the joint angles of the next reference frame (residual actions).
"""

from __future__ import annotations

import copy
import math
import time

import torch

from algo import nets, physics
from algo.deploy import DeployedPolicy
from algo.env import ANCHOR_ORI, FUTURE, GOAL_FRAME_DIM, HIST, PROPRIO_DIM, State, TrackingEnv, select
from algo.library import WorkingSets
from tracklab import diffsim

NUM_ENVS = 4096  # windows per update
HORIZON = 64
GAMMA, LAM = 0.99, 0.95
MAX_EPISODE_STEPS = 500
RESIDUAL_ACTION = True
REPLAY_STEPS, COLLECT_ENVS, COLLECT_NOISE, UTD = 1000, 4096, 0.1, 0.4
TERM_PENALTY = (2.0, 0.08, 0.10)  # weight, height error and tilt error from which the penalty grows
ACT_NOISE, ACT_COT_CLIP = 0.05, 3.0
TARGET_STEPS, TARGET_WINDOWS, TARGET_DELTA = 8, 1, 0.03  # regression steps per update, windows kept, RMS step [rad]
TARGET_LR, TARGET_DELTA_FLOOR = 6e-4, 0.3
TARGET_BATCH, TARGET_EPS = 16384, 1e-8
LR, LR_DECAY_TO = 2e-4, 0.1
# The simulation the training steps, for both settings: "engine" = the fused engine (tracklab/engine.py: several
# times cheaper per step, no ankle coupling limits), "diffsim" = the differentiable build of the reference
# simulation (tracklab/diffsim.py). The evaluation always runs the reference simulation.
PHYSICS = "engine"
# The recipe per simulation and setting.
#   lr_decay_steps / lr_warmup_steps: updates over which the learning rates and the action-target step decay / warm up
#   mask_after_done: nothing is counted after an episode end inside a window
#   actor_ema: decay of a running average of the actor, which is then the policy handed over (0: the live actor)
#   v_bound: the critic's bootstrap values are clipped to the largest possible return
#   clip_end_pre: an episode end at a clip end bootstraps with the value of the transition's start state
# The recipes for the large library are for many short clips (shorter than an episode on average), where unbounded
# bootstrap values run away.
RECIPES = {
    ("engine", "small"): {"lr_decay_steps": 16000, "lr_warmup_steps": 100, "mask_after_done": False,
                          "actor_ema": 0.999, "v_bound": False, "clip_end_pre": False},
    ("engine", "large"): {"lr_decay_steps": 52000, "lr_warmup_steps": 500, "mask_after_done": True,
                          "actor_ema": 0.0, "v_bound": True, "clip_end_pre": True},
    ("diffsim", "small"): {"lr_decay_steps": 16000, "lr_warmup_steps": 500, "mask_after_done": True,
                           "actor_ema": 0.0, "v_bound": False, "clip_end_pre": False},
    ("diffsim", "large"): {"lr_decay_steps": 52000, "lr_warmup_steps": 500, "mask_after_done": True,
                           "actor_ema": 0.0, "v_bound": True, "clip_end_pre": True},
}
WS_SWAP = 2000  # updates between working sets of a library that is larger than one working set
CRITIC_EPOCHS, CRITIC_MINIBATCHES = 5, 4
BIN = 50  # reset-sampling bins of 1 s
LOG_EVERY = 10
TIME_SAFETY = 1.5  # an update is assumed to take up to this multiple of the slowest recent update


# ------------------------------------------------------------------------------------------------ reset sampling
class ResetSampler:
    """Reset frames over 1 s bins: 50% uniform over bins, 40% softmax(-25 G_b / G_max) of a running mean of the
    discounted return G_b from bin b, 10% the bins' slow-moving past softmax weight."""

    def __init__(self, env: TrackingEnv, g_max: float):
        dev = env.device
        self.env, self.g_max = env, g_max
        self.bins = torch.arange(env.n_frames, device=dev) // BIN
        self.n_bins = int(self.bins.max()) + 1
        self.valid = env.valid.float()
        self.bin_count = torch.zeros(self.n_bins, device=dev).index_add_(0, self.bins, self.valid)
        has = (self.bin_count > 0).float()
        self.stat = torch.ones(self.n_bins, device=dev)  # normalized return per bin
        self.past = has / has.sum().clamp(min=1)  # slow-moving past weight
        # the valid frames in order, and where each bin's valid frames start among them
        self.valid_frames = torch.nonzero(env.valid).squeeze(-1)
        self.bin_first = torch.cumsum(self.bin_count, 0).long() - self.bin_count.long()
        self.probs = self.bin_probs()

    def bin_weights(self, stat: torch.Tensor) -> torch.Tensor:
        has = self.bin_count > 0
        w = torch.where(has, torch.softmax(torch.where(has, -25.0 * stat, torch.full_like(stat, -1e9)), 0),
                        torch.zeros_like(stat))
        return w / w.sum()

    def bin_probs(self) -> torch.Tensor:
        """Probability of each bin; within a bin every frame with a step left is equally likely."""
        has = (self.bin_count > 0).float()
        uniform = has / has.sum()
        return 0.5 * uniform + 0.4 * self.bin_weights(self.stat) + 0.1 * self.past / self.past.sum()

    def sample_frames(self, n: int) -> torch.Tensor:
        gen, dev = self.env.gen, self.env.device
        b = torch.multinomial(self.probs, n, replacement=True, generator=gen)
        k = (torch.rand(n, generator=gen, device=dev) * self.bin_count[b]).long().clamp(max=self.bin_count[b].long() - 1)
        return self.valid_frames[self.bin_first[b] + k]

    def sample(self, n: int) -> State:
        return self.env.reset(self.sample_frames(n))

    def update(self, frames: torch.Tensor, targets: torch.Tensor) -> None:
        """Running mean per bin of the normalized lambda-return from each visited state."""
        b = self.bins[frames.reshape(-1)]
        q = (targets / self.g_max).reshape(-1)
        s = torch.zeros(self.n_bins, device=q.device).index_add_(0, b, q)
        c = torch.zeros(self.n_bins, device=q.device).index_add_(0, b, torch.ones_like(q))
        self.stat = torch.where(c > 0, 0.9 * self.stat + 0.1 * s / c.clamp(min=1), self.stat)
        self.past = 0.995 * self.past + 0.005 * self.bin_weights(self.stat)
        self.probs = self.bin_probs()


# ------------------------------------------------------------------------------------------------ replay
class Replay:
    """FIFO replay of environment states."""

    def __init__(self, first: State, rows: int):
        n = first.frame.shape[0]
        self.rows = rows
        self.data = State(*(torch.zeros((rows, *x.shape[1:]), dtype=x.dtype, device=x.device) for x in first.fields()))
        self.ptr, self.filled = 0, 0
        self.add(first)
        assert self.filled == n

    def add(self, state: State) -> None:
        n = state.frame.shape[0]
        pos = (self.ptr + torch.arange(n, device=state.frame.device)) % self.rows
        for dst, src in zip(self.data.fields(), state.fields(), strict=True):
            dst[pos] = src
        self.ptr = (self.ptr + n) % self.rows
        self.filled = min(self.filled + n, self.rows)

    def restart(self, first: State) -> None:
        self.ptr, self.filled = 0, 0
        self.add(first)

    def draw(self, n: int, generator: torch.Generator) -> State:
        pick = torch.randint(0, self.filled, (n,), generator=generator, device=self.data.frame.device)
        return self.data.index(pick)


# ------------------------------------------------------------------------------------------------ window
def termination_penalty(env: TrackingEnv, dz: torch.Tensor, tilt: torch.Tensor) -> torch.Tensor:
    """-W dt [(relu(dz - DZ0) / (h - DZ0))^2 + (relu(dtilt - DT0) / (t - DT0))^2] (training objective only)."""
    w, dz0, dt0 = TERM_PENALTY
    h, t = env.term_height, env.term_tilt
    return -w * env.terms.dt * ((torch.relu(dz - dz0) / (h - dz0)) ** 2 + (torch.relu(tilt - dt0) / (t - dt0)) ** 2)


def window(env: TrackingEnv, actor: nets.Actor, critic: torch.nn.Module, cnorm, start: State, reset_state: State,
           clip_stats: list, v_bound: float | None = None, clip_end_pre: bool = False,
           mask_after_done: bool = True):
    """The window objective over HORIZON steps from ``start``; an episode that ends restarts at ``reset_state``.

    ``v_bound``: the critic's values are clipped to [-v_bound, v_bound] where they bootstrap (and so in the critic's
    targets). ``clip_end_pre``: an episode end at a clip end bootstraps with the value of the transition's start
    state (a fitted critic input) instead of the value of the clip's last frame.
    Returns -J (mean over worlds), the zero action offsets whose gradients are dJ/da_t, and the per-step records."""
    n, dev = start.frame.shape[0], env.device
    state = start
    acc, gam = torch.zeros(n, device=dev), torch.ones(n, device=dev)
    total, surv = torch.zeros(n, device=dev), torch.ones(n, device=dev)
    with torch.no_grad():
        cobs_reset = env.critic_obs(reset_state)
    cobs_pre = env.critic_obs(state)  # critic input of the state each step starts from
    deltas, rec = [], {k: [] for k in ("cobs", "cobs_pre", "r", "term", "done", "v2", "frame", "hist", "anchor",
                                        "frame_pre", "a_pi")}
    for _ in range(HORIZON):
        hist, anchor = env.policy_obs(state)
        with torch.no_grad():
            z = actor.encode(env.goal_ref(state.frame))  # a function of the frame alone
        a_pi = actor.decode(z, hist, anchor)
        a = a_pi + ACT_NOISE * env._normal(a_pi.shape)
        a = nets.clip_rows_to_median(a, ACT_COT_CLIP, clip_stats)
        d = torch.zeros_like(a, requires_grad=True)  # zero offset whose gradient is dJ/da_t (unclipped)
        a = a + d
        s2 = env.step(state, a)
        r, _ = env.reward(s2, a, state)
        dz, tilt = env.margins(s2)
        r = r + termination_penalty(env, dz, tilt)
        term = env.terminated(s2, dz, tilt)
        clip_end = env.clip_ended(s2)
        done = term | clip_end | (s2.ep >= MAX_EPISODE_STEPS)
        cob = env.critic_obs(s2)
        v2 = critic(nets.normalize(cnorm, cob))[:, 0]
        if clip_end_pre:
            v2 = torch.where(clip_end, critic(nets.normalize(cnorm, cobs_pre))[:, 0], v2)
        r = torch.where(torch.isfinite(r), r, 0.0)
        v2 = torch.where(torch.isfinite(v2), v2, 0.0)
        if v_bound is not None:
            v2 = v2.clamp(-v_bound, v_bound)
        acc = acc + gam * surv * r  # surv: the alive mask
        gam = gam * GAMMA
        total = total + torch.where(done, acc + gam * surv * v2 * (~term).float(), 0.0)
        if mask_after_done:
            surv = torch.where(done, 0.0, surv)
        acc = torch.where(done, 0.0, acc)
        gam = torch.where(done, 1.0, gam)
        deltas.append(d)
        for key, value in (("cobs", cob), ("cobs_pre", cobs_pre), ("r", r), ("term", term), ("done", done), ("v2", v2),
                           ("frame", s2.frame), ("hist", hist.to(torch.float16)), ("anchor", anchor.to(torch.float16)),
                           ("frame_pre", state.frame), ("a_pi", a_pi)):
            rec[key].append(value.detach())
        state = select(done, reset_state, s2)
        cobs_pre = torch.where(done[:, None], cobs_reset, cob)  # critic input of the next step's start state
    v_h = critic(nets.normalize(cnorm, env.critic_obs(state)))[:, 0]
    v_h = torch.where(torch.isfinite(v_h), v_h, 0.0)
    if v_bound is not None:
        v_h = v_h.clamp(-v_bound, v_bound)
    total = total + acc + gam * surv * v_h
    return -total.mean(), deltas, {k: torch.stack(v) for k, v in rec.items()}


# ------------------------------------------------------------------------------------------------ updates
class ActionTargets:
    """Targets from the window's action gradients and regression steps of the actor onto them."""

    def __init__(self, env: TrackingEnv, actor: nets.Actor, lr_decay_steps: int, lr_warmup_steps: int):
        self.env, self.actor, self.lr_decay_steps = env, actor, lr_decay_steps
        schedule = nets.Schedule(TARGET_LR, lr_warmup_steps * TARGET_STEPS, lr_decay_steps * TARGET_STEPS, LR_DECAY_TO)
        self.opt = nets.ClippedAdam(actor.parameters(), schedule, betas=(0.9, 0.95), eps=TARGET_EPS, max_abs=0.1)
        self.buffer: list[dict] = []
        self.updates = 0

    def update(self, gd: torch.Tensor, rec: dict) -> dict:
        env = self.env
        frac = min(self.updates / self.lr_decay_steps, 1.0)  # the step follows the learning-rate cosine
        delta = TARGET_DELTA * (TARGET_DELTA_FLOOR + (1.0 - TARGET_DELTA_FLOOR) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        g = -gd  # ascent direction per step and world [H, n, nu]; rows masked out of the objective are exactly zero
        nonfinite = (~torch.isfinite(g)).any(-1)
        g = torch.where(torch.isfinite(g), g, 0.0)
        nrm = g.norm(dim=-1)
        live = nrm > 0
        scale = torch.ones_like(nrm)
        if bool(live.any()):
            threshold = ACT_COT_CLIP * torch.quantile(nrm[live], 0.5)
            if bool(torch.isfinite(threshold)):
                scale = torch.clamp(threshold / (nrm + 1e-30), max=1.0)
                g = g * scale[..., None]
        n_live = live.sum().clamp(min=1)
        # the step is measured in joint-setpoint radians
        ss = torch.where(live[..., None], g**2 * env.action_scale**2, 0.0).sum()
        eta = delta / torch.sqrt(ss / (n_live * env.nu) + 1e-30)
        entry = {"hist": rec["hist"], "anchor": rec["anchor"], "frame": rec["frame_pre"],
                 "target": rec["a_pi"] + eta * g, "weight": live.to(g.dtype)}
        if len(self.buffer) < TARGET_WINDOWS:
            self.buffer.append(entry)
        else:
            self.buffer[self.updates % TARGET_WINDOWS] = entry
        self.updates += 1
        horizon, n = live.shape
        losses = []
        for _ in range(TARGET_STEPS):
            si = int(torch.randint(0, len(self.buffer), (1,), generator=env.gen, device=env.device))
            ti = torch.randint(0, horizon, (TARGET_BATCH,), generator=env.gen, device=env.device)
            ei = torch.randint(0, n, (TARGET_BATCH,), generator=env.gen, device=env.device)
            b = self.buffer[si]
            hist, anchor = b["hist"][ti, ei].float(), b["anchor"][ti, ei].float()
            goal, y, w = env.goal_ref(b["frame"][ti, ei]), b["target"][ti, ei], b["weight"][ti, ei]
            err = (self.actor(hist, goal, anchor) - y) * env.action_scale  # regression error in setpoint radians
            loss = (w * (err**2).mean(-1)).sum() / w.sum().clamp(min=1.0)
            self.opt.step(torch.autograd.grad(loss, self.opt.params))
            losses.append(loss.detach())
        return {"target_loss": torch.stack(losses).mean(), "clipped": (live & (scale < 1.0)).sum() / n_live,
                "nonfinite_rows": nonfinite.sum(), "eta": eta, "grad_median": torch.quantile(nrm[live], 0.5)
                if bool(live.any()) else torch.zeros(())}


class CriticFit:
    def __init__(self, env: TrackingEnv, critic: torch.nn.Module, lr_decay_steps: int, lr_warmup_steps: int):
        self.env, self.critic = env, critic
        per_update = CRITIC_EPOCHS * CRITIC_MINIBATCHES
        schedule = nets.Schedule(LR, lr_warmup_steps * per_update, lr_decay_steps * per_update, LR_DECAY_TO)
        self.opt = nets.ClippedAdam(critic.parameters(), schedule, betas=(0.9, 0.999))

    def update(self, cnorm, rec: dict) -> tuple[torch.Tensor, torch.Tensor]:
        env = self.env
        targets = nets.td_lambda(rec["r"], rec["term"], rec["done"], rec["v2"], GAMMA, LAM)
        x = nets.normalize(cnorm, rec["cobs_pre"].reshape(-1, env.critic_dim))
        y = targets.reshape(-1)
        m = x.shape[0]
        mb = m // CRITIC_MINIBATCHES
        losses = []
        for _ in range(CRITIC_EPOCHS):
            perm = torch.randperm(m, generator=env.gen, device=env.device)
            for i in range(CRITIC_MINIBATCHES):
                idx = perm[i * mb:(i + 1) * mb]
                loss = ((self.critic(x[idx])[:, 0] - y[idx]) ** 2).mean()
                self.opt.step(torch.autograd.grad(loss, self.opt.params))
                losses.append(loss.detach())
        return targets, torch.stack(losses).mean()


def update_normalizer(cnorm, x: torch.Tensor):
    mean, sq = x.mean(0), (x**2).mean(0)
    m0, v0 = cnorm
    return 0.99 * m0 + 0.01 * mean, 0.99 * v0 + 0.01 * torch.clamp(sq - mean**2, min=1e-6)


# ------------------------------------------------------------------------------------------------ entry
def train(ctx):
    device = ctx.device
    recipe = RECIPES[PHYSICS, "large" if ctx.setting == "large" else "small"]
    gen = torch.Generator(device=device).manual_seed(ctx.seed)
    const = diffsim.robot_constants()
    q0 = torch.as_tensor(const.default_joint_pos, device=device)
    action_scale = torch.as_tensor(const.action_scale, device=device)
    actor = nets.Actor(FUTURE * GOAL_FRAME_DIM, HIST * PROPRIO_DIM, ANCHOR_ORI.stop - ANCHOR_ORI.start, const.nu).to(device)

    average = copy.deepcopy(actor) if recipe["actor_ema"] > 0 else None  # running average of the actor
    averaged = 0

    def policy():
        return DeployedPolicy(actor if average is None else average, q0, action_scale, RESIDUAL_ACTION)

    ctx.submit(policy())  # the untrained policy, before the simulation is set up

    sets = WorkingSets(ctx.load_library(), ctx.seed)
    lib = sets.get(0)
    sim = physics.make(PHYSICS, max(NUM_ENVS, COLLECT_ENVS), device)
    assert NUM_ENVS == COLLECT_ENVS == sim.num_worlds
    terms = diffsim.TrackingTerms(device)
    env = TrackingEnv(lib, sim, terms, residual_action=RESIDUAL_ACTION, max_episode_steps=MAX_EPISODE_STEPS,
                      generator=gen)
    assert terms.anchor == 0 and terms.const.tracked_bodies[0] == "pelvis"  # the anchor is the robot's root
    assert (env.goal_ref_dim, env.hist_dim, env.anchor_dim) == (actor.enc[0].in_features, HIST * PROPRIO_DIM, 6)

    critic = nets.mlp([env.critic_dim, *nets.CRITIC_HIDDEN, 1]).to(device)
    cnorm = (torch.zeros(env.critic_dim, device=device), torch.ones(env.critic_dim, device=device))
    targets_fit = ActionTargets(env, actor, recipe["lr_decay_steps"], recipe["lr_warmup_steps"])
    critic_fit = CriticFit(env, critic, recipe["lr_decay_steps"], recipe["lr_warmup_steps"])
    g_max = env.max_reward * (1 - GAMMA**MAX_EPISODE_STEPS) / (1 - GAMMA)  # the largest possible discounted return
    v_bound = g_max if recipe["v_bound"] else None
    sampler = ResetSampler(env, g_max)

    # collector worlds with random episode ages, so time-outs do not all land together
    cstate = sampler.sample(COLLECT_ENVS)
    cstate.ep = torch.randint(0, MAX_EPISODE_STEPS, (COLLECT_ENVS,), generator=gen, device=device)
    replay = Replay(cstate, REPLAY_STEPS * COLLECT_ENVS)
    ctx.log(setup_s=ctx.elapsed(), engine=int(PHYSICS == "engine"), frames=env.n_frames, clips=lib.num_clips,
            working_sets=len(sets), lr_decay_steps=recipe["lr_decay_steps"], v_bound=int(recipe["v_bound"]),
            clip_end_pre=int(recipe["clip_end_pre"]),
            policy_values=sum(p.numel() for p in actor.parameters()))

    def collect(state: State) -> tuple[State, torch.Tensor]:
        """One step of the data collector: noisy policy, reset sampling, states into the replay."""
        with torch.no_grad():
            hist, anchor = env.policy_obs(state)
            a = actor(hist, env.goal_ref(state.frame), anchor) + COLLECT_NOISE * env._normal((COLLECT_ENVS, env.nu))
            s2 = env.step(state, a)
            term = env.terminated(s2, *env.margins(s2))
            done = term | env.clip_ended(s2) | (s2.ep >= MAX_EPISODE_STEPS)
            nxt = select(done, sampler.sample(COLLECT_ENVS), s2)
            replay.add(nxt)
        return nxt, term.float().mean()

    mark_done: set[float] = set()
    recent: list[float] = []
    collect_credit, update = 0.0, 0
    params = [*actor.parameters(), *critic.parameters()]
    while True:
        mark = ctx.next_mark()
        if mark is None:
            break
        step_s = TIME_SAFETY * max(recent[-20:]) if recent else 0.0
        if mark not in mark_done and mark - ctx.elapsed() < step_s + 2.0 * ctx.last_submit_s + 1.0:
            ctx.submit(policy())
            mark_done.add(mark)
            if mark == ctx.marks[-1]:
                break
            continue
        t0 = time.monotonic()
        if not sets.single and update > 0 and update % WS_SWAP == 0:
            # the next working set: reference tables, reset statistics, collector and replay restart with it
            env.set_library(sets.get(update // WS_SWAP))
            sampler = ResetSampler(env, g_max)
            cstate = sampler.sample(COLLECT_ENVS)
            cstate.ep = torch.randint(0, MAX_EPISODE_STEPS, (COLLECT_ENVS,), generator=gen, device=device)
            replay.restart(cstate)
            targets_fit.buffer.clear()
            ctx.log(working_set=update // WS_SWAP, clips=env.lib.num_clips, frames=env.n_frames,
                    swap_s=time.monotonic() - t0)
        collect_credit += 1.0 / UTD
        term_rates = []
        for _ in range(int(collect_credit)):
            cstate, term_rate = collect(cstate)
            term_rates.append(term_rate)
        collect_credit -= int(collect_credit)

        reset_state = sampler.sample(NUM_ENVS)
        start = replay.draw(NUM_ENVS, gen)
        clip_stats: list = []
        for p in params:
            p.requires_grad_(False)
        loss, deltas, rec = window(env, actor, critic, cnorm, start, reset_state, clip_stats, v_bound,
                                   recipe["clip_end_pre"], recipe["mask_after_done"])
        gd = torch.stack(torch.autograd.grad(loss, deltas))
        for p in params:
            p.requires_grad_(True)
        info = targets_fit.update(gd, rec)
        if average is not None:  # a short average early, growing to the full decay
            decay = min(recipe["actor_ema"], (1.0 + averaged) / (10.0 + averaged))
            with torch.no_grad():
                for avg, live in zip(average.parameters(), actor.parameters(), strict=True):
                    avg.mul_(decay).add_(live, alpha=1.0 - decay)
            averaged += 1
        targets, critic_loss = critic_fit.update(cnorm, rec)
        cnorm = update_normalizer(cnorm, rec["cobs"].reshape(-1, env.critic_dim))
        sampler.update(rec["frame"], targets)
        update += 1
        loss_value = float(loss.detach())  # waits for the device: the update's wall time is the measured one
        recent.append(time.monotonic() - t0)
        if update % LOG_EVERY == 0 or update <= 3:
            ctx.log(update=update, update_s=recent[-1], actor_loss=loss_value, critic_loss=float(critic_loss),
                    target_loss=float(info["target_loss"]), rew_mean=float(rec["r"].mean() / env.max_reward),
                    term_rate=float(rec["term"].float().mean()), done_rate=float(rec["done"].float().mean()),
                    collector_term_rate=float(torch.stack(term_rates).mean()) if term_rates else 0.0,
                    clipped=float(info["clipped"]), step_clipped=float(torch.stack(clip_stats)[:, 0].mean()),
                    grad_median=float(info["grad_median"]), nonfinite_rows=int(info["nonfinite_rows"]),
                    eta=float(info["eta"]), replay=replay.filled)
        if not (math.isfinite(loss_value) and bool(torch.isfinite(critic_loss))):
            ctx.log(diverged=update)
            break
    return None
