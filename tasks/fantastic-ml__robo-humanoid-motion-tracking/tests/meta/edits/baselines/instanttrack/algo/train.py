"""One policy for the whole motion library, trained by backpropagation through imagined rollouts of a learned world
model (SuperMimic, Liao et al., arXiv:2610.28480, Algorithm A.1): collect -> fit world model -> BPTT policy + critic
update. InstantTrack's code base (v1.4), in which every change to that loop is a flag.

``PRESETS`` holds the recipes as flag strings; ``PRESET`` selects the one this file runs:

* ``supermimic``: the defaults of the flags.
* ``instanttrack`` (InstantTrack v1.4, its main configuration):
  - v1.2 base: a policy EMA (the policy that is handed over), learning rate 4e-4, 5 world-model batches, a 3 x 1024
    world model, resets before recent failure points, a contact reward in imagination, no host synchronization in
    the update loop, fused Adam and rotations, compiled step functions, CUDA-graph updates;
  - from BlinkMimic: a semi-implicit world model with left-right mirror augmentation, Muon on the hidden weight
    matrices of the policy and the world model, a reference-pose action, evaluation-guided resets (the deployed policy
    is swept over the clips under evaluation conditions and a share of the resets goes to the seconds before its
    failures), policy batch 2048 with a 4x policy learning rate that decays once the training return is high, CUDA
    graphs for the collection step and the sweep;
  - v1.3: static-shape compilation, collection and world-model updates overlapped with the policy update on side
    CUDA streams, a cosine anneal of the policy learning rate once the target return is reached;
  - v1.4: the goals of all imagined steps encoded in one batch, critic updates on a side CUDA stream, and an
    evaluation sweep of 372 worlds per sweep that visits recently failing tiles first.

The iteration-indexed schedules are those of the recipe; the run length is the wall-clock budget of ``ctx``: the
policy is handed over every ``--ckpt_every`` iterations (``--ckpt_minutes`` minutes) and right before each mark.

Without CUDA the same steps run eagerly and in order (no graph capture, no compilation, no autocast; the side-stream
work runs on the one stream, with the same snapshots and the same one-iteration delays): for functional checks only.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import math
import time

import torch
import torch.nn as nn

import algo.networks as networks
import algo.rotations as rotations
from algo.buffer import ReplayBuffer
from algo.deploy import DeployedPolicy
from algo.dr import XiLayout
from algo.env import TrackingSim, make_sim
from algo.g1 import reference_spec
from algo.kinematics import Kinematics
from algo.mdp import MDP, flatten_state, inv_dim, unflatten_state
from algo.mirror import Mirror
from algo.motion import CONTROL_DT, MotionLib
from algo.networks import Critic, Policy, WorldModel, policy_ref_skip
from algo.objective import actor_objective
from algo.optim import MuonAdam

PRESETS = {
    # SuperMimic (paper hyperparameters): the defaults of the flags
    "supermimic": "",
    # SuperMimic + Polyak-averaged policy (EMA 0.995)
    "supermimic_ema": "--pi_ema 0.995",
    # InstantTrack v1.4 (main configuration)
    "instanttrack": "--pi_ema 0.995 --no_sync --fused_adam --fused_rot --compile_more --lr 4e-4 --wm_batches 5 "
                    "--wm_hidden 1024,1024,1024 --fail_reset 0.3 --contact_reward 0.25 --wm_structured --wm_mirror 0.5 "
                    "--pi_opt muon --wm_opt muon --pi_ref_skip --wm_only_iters 0 --bin_fix --ref_contact_fix --cuda_graph "
                    "--eprobe_share 0.15 --graph_early --collect_graph --reset_masked --pi_batch 2048 --pi_lr_mult 4 "
                    "--lr_decay_ret 0.75 --lr_decay_len 300 --eprobe_graph --eprobe_async 10 --eprobe_start 1000 "
                    "--eprobe_every 125 --eprobe_decay 0.7 --lr_decay_by 1400 --static_compile --overlap_collect "
                    "--overlap_wm --pi_anneal_len 3000 --batch_goal_enc --overlap_critic --eprobe_active 372",  # fmt: skip
}
PRESET = "instanttrack"

SUBMIT_LEAD_S = 2.0  # the hand-over for a mark is made about this long before it
APPROACH_S = 6.0  # before that, this many seconds of iterations that wait for the device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--buffer_steps", type=int, default=1000)
    parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--goal_frames", type=int, default=10)
    parser.add_argument("--eprobe_active", type=int, default=0,
                        help="(algorithm) probe worlds per sweep (0: one per tile, every tile every sweep); fewer: recently failing tiles first, then the least recently probed")
    parser.add_argument("--batch_goal_enc", action="store_true",
                        help="(systems) encode the goals of all imagined steps in one batch before the rollout (they depend only on the reference)")
    parser.add_argument("--hist", type=int, default=10)
    parser.add_argument("--wm_window", type=int, default=8)
    parser.add_argument("--wm_batches", type=int, default=10)
    parser.add_argument("--wm_batch", type=int, default=2048)
    parser.add_argument("--pi_batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--action_noise", type=float, default=0.1)
    parser.add_argument("--critic_epochs", type=int, default=5)
    parser.add_argument("--critic_minibatches", type=int, default=4)
    # ---- InstantTrack options (defaults reproduce SuperMimic) ----
    parser.add_argument("--wm_hidden", type=str, default="2048,2048,2048", help="world-model MLP widths")
    parser.add_argument("--enc_hidden", type=str, default="2048,1024,512,256", help="motion-encoder MLP widths")
    parser.add_argument("--dec_hidden", type=str, default="2048,1024,512,256", help="shared-decoder MLP widths")
    parser.add_argument("--no_sync", action="store_true", help="remove host-device synchronizations from the update loop")
    parser.add_argument("--fail_reset", type=float, default=0.0,
                        help="share of resets sampled one bin before recent termination points (anti-forgetting of hard clips)")
    parser.add_argument("--fused_adam", action="store_true", help="fused Adam kernels and a compiled critic update")
    parser.add_argument("--pi_beta1", type=float, default=0.9, help="Adam beta1 of the policy (SHAC uses 0.7)")
    parser.add_argument("--pi_clip_value", type=float, default=0.1, help="element-wise policy gradient clip after the norm clip (<= 0: off)")
    parser.add_argument("--fused_rot", action="store_true", help="elementwise 3x3 products (fused by torch.compile) instead of cuBLAS bmm")
    parser.add_argument("--compile_more", action="store_true",
                        help="also compile the per-sim-step MDP heads (reward, termination, obs, goal), the WM normalizer inputs, and the critic bootstrap")  # fmt: skip
    parser.add_argument("--pi_ema", type=float, default=0.0,
                        help="Polyak average of the policy weights (decay per update); the average is the policy that is handed over")  # fmt: skip
    parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
    parser.add_argument("--contact_reward", type=float, default=0.0,
                        help="weight of the contact-matching / anti-slip reward term in imagination (evaluation reward unchanged)")
    # ---- BlinkMimic method changes (defaults = SuperMimic baseline) ----
    parser.add_argument("--wm_structured", action="store_true",
                        help="semi-implicit world model: velocity increments + position corrections on top of the trapezoidal drift")
    parser.add_argument("--wm_mirror", type=float, default=0.0,
                        help="share of each world-model batch replaced by its left-right mirror image (physical symmetry; 0 = off)")
    parser.add_argument("--pi_opt", type=str, default="adam", choices=["adam", "muon"],
                        help="policy optimizer: adam, or muon = Muon (Jordan et al. 2024) on the hidden weight matrices of the encoder and "
                             "decoder at Adam's update RMS (same lr), Adam on the first / last layers and vectors")
    parser.add_argument("--wm_opt", type=str, default="adam", choices=["adam", "muon"],
                        help="world-model optimizer: adam, or muon = Muon on the hidden weight matrices of the world-model MLP (same "
                             "scheme as --pi_opt muon), Adam elsewhere")
    parser.add_argument("--wm_only_iters", type=int, default=500, help="world-model-only iterations at the start")
    parser.add_argument("--bin_fix", action="store_true",
                        help="correct per-bin reset statistics when several episodes of one step share a bin (env.py _bin_ema)")
    parser.add_argument("--pi_lr_mult", type=float, default=1.0,
                        help="policy learning rate = --lr x this (world model and critic keep --lr)")
    parser.add_argument("--lr_decay_ret", type=float, default=0.0,
                        help="progress-triggered decay of --pi_lr_mult (0 = off): once the logged training return (ep_ret_norm) "
                             "reaches this, the policy LR multiplier ramps linearly to 1 over --lr_decay_len iterations")
    parser.add_argument("--lr_decay_len", type=int, default=300)
    parser.add_argument("--pi_anneal_len", type=int, default=0,
                        help="once the --lr_decay_ret ramp has ended (the policy has reached the target return), anneal the policy "
                             "learning rate by a cosine from x1 to x --pi_anneal_min over this many iterations, then hold it, so the "
                             "deployed policy stops drifting across borderline clips (0 = off)")
    parser.add_argument("--pi_anneal_min", type=float, default=0.1)
    parser.add_argument("--lr_decay_by", type=int, default=0,
                        help="with --lr_decay_ret: start the decay at this iteration at the latest, also if the training return "
                             "has not reached --lr_decay_ret (0 = no deadline)")
    parser.add_argument("--ref_contact_fix", action="store_true",
                        help="reference foot contact of the training contact reward from a per-clip calibrated floor "
                             "(height < 5th-percentile + 1.5 cm and horizontal speed < 0.5 m/s) instead of a fixed 4.5 cm")
    parser.add_argument("--pi_ref_skip", action="store_true",
                        help="reference-action skip connection, a = (q_ref(f+1) - q0) / alpha + network output")
    parser.add_argument("--eprobe_share", type=float, default=0.0,
                        help="evaluation-guided allocation (0 = off): this share of the resets goes to the --eprobe_win bins before "
                             "places where the deployed policy (EMA, deterministic, no randomization or noise) fails in a sweep over "
                             "all clips run every --eprobe_every iterations in a separate evaluation-mode simulator: one world per "
                             "--eprobe_tile frames of each clip, started a random lead in [--eprobe_lead_min, --eprobe_lead_max] "
                             "frames earlier on the reference")
    parser.add_argument("--eprobe_tile", type=int, default=300)
    parser.add_argument("--eprobe_lead_min", type=int, default=200)
    parser.add_argument("--eprobe_lead_max", type=int, default=450)
    parser.add_argument("--eprobe_every", type=int, default=250)
    parser.add_argument("--eprobe_start", type=int, default=1250, help="first sweep (before it, nearly every probe fails and the focus is ~uniform)")
    parser.add_argument("--eprobe_win", type=int, default=10, help="bins (1 s each) before a failure that receive the focus resets")
    parser.add_argument("--eprobe_decay", type=float, default=0.5, help="per-sweep decay of the failure counts")
    parser.add_argument("--eprobe_graph", action="store_true",
                        help="engineering: one sweep step (observation, policy, simulator step incl. MuJoCo Warp's solver loop, "
                             "bookkeeping) is replayed as a CUDA graph, without the per-step host check for all probes done "
                             "(the sweep always runs lead + tile steps, which every probe needs at most). Same computation; the "
                             "simulator is not bitwise reproducible either way")
    parser.add_argument("--eprobe_async", type=int, default=0,
                        help="with --eprobe_graph: run each sweep on a side CUDA stream alongside training, this many sweep steps "
                             "launched per iteration, with a snapshot of the EMA policy taken when the sweep starts; its failures "
                             "update the focus distribution once the last step has run (ceil(steps / this) + 1 iterations later "
                             "instead of at once). 0 = off")
    # ---- systems (wall-clock only; the same updates up to floating-point rounding) ----
    parser.add_argument("--collect_graph", action="store_true",
                        help="engineering, with --graph_early: one collection step up to the episode ends (observation, policy "
                             "and action noise, simulator step incl. MuJoCo Warp's solver loop, reward, buffer write, normalizer "
                             "updates) is replayed as a CUDA graph; bin statistics and resets of ended episodes stay eager. Same "
                             "computation, different random stream")
    parser.add_argument("--reset_masked", action="store_true",
                        help="engineering, with --collect_graph: the episode ends too (bin statistics, resets) as fixed-size masked "
                             "updates inside the collection graph, so a collection step has no host sync; the reset worlds get "
                             "the same values as with ids, random draws are made for all worlds")
    parser.add_argument("--graph_early", action="store_true",
                        help="engineering, with --cuda_graph: the replay buffer keeps its fill level on the device and the updates "
                             "are captured at once instead of after the buffer is full (~375 iterations at --utd 0.4). Sampling "
                             "draws uniform floats scaled by the fill level instead of randint: same distribution, different "
                             "random stream")
    parser.add_argument("--cuda_graph", action="store_true",
                        help="systems: capture one world-model update and one policy + critic update (forward, backward, optimizer, "
                             "EMA) as CUDA graphs once the replay buffer is full, then replay them (needs --no_sync --fused_adam)")
    parser.add_argument("--static_compile", action="store_true",
                        help="systems: torch.compile with dynamic=False (one static graph per input shape instead of a dynamic-shape "
                             "recompile when a second shape appears)")
    parser.add_argument("--overlap_collect", action="store_true",
                        help="systems, with --collect_graph --reset_masked: the collection step runs on a side CUDA stream with a "
                             "snapshot of the policy, overlapping the world-model and policy updates; its transitions and normalizer "
                             "updates enter the buffer at the start of the next iteration (the acting policy is the one of the "
                             "iteration start; the updates see a step's data one iteration later)")
    parser.add_argument("--overlap_critic", action="store_true",
                        help="systems, with --overlap_wm: the critic trains on a side CUDA stream concurrently with the next policy update, "
                             "which bootstraps with a copy of the critic one update round older")
    parser.add_argument("--overlap_wm", action="store_true",
                        help="systems, with --cuda_graph: the world-model updates run on a side CUDA stream concurrently with the "
                             "policy update; imagination uses a copy of the world model taken at the start of the iteration (one "
                             "update round older)")
    parser.add_argument("--lr_decay_iters", type=int, default=250_000)
    parser.add_argument("--ckpt_every", type=int, default=2000, help="hand the policy over every n iterations")
    parser.add_argument("--ckpt_minutes", type=float, default=3.0, help="also hand the policy over every n minutes of training wall-clock")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
    return parser


def train(ctx):
    args = build_parser().parse_args(PRESETS[PRESET].split())
    dev = ctx.device
    CUDA = torch.device(dev).type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(ctx.seed)
    networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" and CUDA else None
    compile_ = torch.compile if CUDA else (lambda fn: fn)
    if args.static_compile and CUDA:  # every compile below specializes on static shapes
        compile_ = functools.partial(torch.compile, dynamic=False)
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)

    # side CUDA streams; without CUDA the work they would carry runs in order on the one stream
    def new_stream():
        return torch.cuda.Stream() if CUDA else None

    def on_stream(stream):
        return torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()

    def wait_for(stream):
        """The current stream waits for the work queued on ``stream``."""
        if stream is not None:
            torch.cuda.current_stream().wait_stream(stream)

    def let_wait(stream):
        """``stream`` waits for the work queued on the current stream."""
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream())

    robot = reference_spec()
    J = robot.num_joints
    kin = Kinematics(robot, dev)
    motion = MotionLib(ctx.load_library(), kin, dev)
    layout = XiLayout(robot, dev)
    normalize_xi = layout.normalize
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing)
    K, Hh, HZ = args.goal_frames, args.hist, args.horizon
    GOAL_DIM = motion.goal_dim(K)
    CRITIC_IN = inv_dim(J) + mdp.critic_extra + GOAL_DIM

    widths = lambda s: tuple(int(x) for x in s.split(","))  # noqa: E731
    networks.RunningNorm.no_sync = args.no_sync
    rotations.ELEMENTWISE = args.fused_rot

    wm = WorldModel(J, layout.dim, use_prev_action=robot.has_action_delay, hidden=widths(args.wm_hidden),
                    structured=args.wm_structured, dt=CONTROL_DT).to(dev)  # fmt: skip
    pi = Policy(mdp.obs_dim, GOAL_DIM, J, hist=Hh, enc_hidden=widths(args.enc_hidden), dec_hidden=widths(args.dec_hidden),
                ref_skip=policy_ref_skip(vars(args), robot)).to(dev)  # fmt: skip
    critic = Critic(CRITIC_IN).to(dev)
    GRAPH = args.cuda_graph
    if GRAPH:
        assert args.no_sync and args.fused_adam, "--cuda_graph needs --no_sync --fused_adam"
    assert not args.eprobe_async or args.eprobe_share > 0, "--eprobe_async needs --eprobe_share"
    assert not args.lr_decay_by or args.lr_decay_ret > 0, "--lr_decay_by needs --lr_decay_ret"
    fused = {"fused": True} if args.fused_adam else {}
    # --cuda_graph: the learning rate is a device tensor (filled every iteration) and Adam keeps its step on the GPU, so the
    # captured optimizer steps follow the schedule
    adam_kw = lambda: {"fused": True, "capturable": True, "lr": torch.tensor(args.lr, device=dev)} if GRAPH else {"lr": args.lr, **fused}  # noqa: E731
    if args.wm_opt == "muon":
        opt_wm = MuonAdam(wm, [wm.net], lr=args.lr, betas=(0.9, 0.999), fused=args.fused_adam, capturable=GRAPH)
    else:
        opt_wm = torch.optim.Adam(wm.parameters(), **adam_kw())
    if args.pi_opt == "muon":
        opt_pi = MuonAdam(pi, [pi.enc, pi.dec], lr=args.lr, betas=(args.pi_beta1, 0.95), fused=args.fused_adam, capturable=GRAPH)
    else:
        opt_pi = torch.optim.Adam(pi.parameters(), betas=(args.pi_beta1, 0.95), **adam_kw())
    NONFINITE = torch.zeros((), dtype=torch.long, device=dev)  # --no_sync: skipped non-finite policy updates
    pi_avg = torch.optim.swa_utils.AveragedModel(pi, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.pi_ema),
                                                 use_buffers=True) if args.pi_ema > 0 else None  # fmt: skip
    opt_v = torch.optim.Adam(critic.parameters(), **adam_kw())
    # what is handed over: the Polyak average with --pi_ema, on the task's eight inputs
    deployed = DeployedPolicy(pi_avg.module if pi_avg is not None else pi, J, K)
    ctx.submit(deployed)  # the initial policy, so that every mark holds one even if compilation outlasts it

    sim_steps = 0

    # per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
    ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                           torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(dev)  # fmt: skip

    def _wm_rollout(s, a, a_prev, xi):
        S = unflatten_state(s[:, 0])
        preds = []
        for j in range(args.wm_window):
            S = wm.step(S, a[:, j], a_prev[:, j], normalize_xi(xi[:, j]))
            preds.append(S)
        return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))  # (B, k, ...)

    FEET = [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")] if robot.name == "g1" else []
    mdp.feet = FEET
    assert args.contact_reward == 0 or FEET, "--contact_reward needs foot bodies (g1)"
    if args.ref_contact_fix:
        motion.set_ref_contact(FEET)

    def _wm_err(S_hat, s1, mask):
        std = torch.maximum(wm.inc_norm.std(), ERR_FLOOR)
        S1 = unflatten_state(s1)
        e = (wm.state_error(S_hat, S1) / std) ** 2  # (B, k, D)
        e = e.mean(-1)
        return (e * mask).sum() / s1.shape[0], e[:, -1]

    def _imag_step(S, o_hist, a_prev, f, xi, xi_n, g, z=None):
        a = pi(o_hist, g, z)
        S1 = wm_imag.step(S, a, a_prev, xi_n)
        f1 = f + 1
        o1 = mdp.add_noise(mdp.obs(S1, a, xi, f1))
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        return S1, a, o_hist, f1, motion.goal(f1, K)

    def _reward_term(S, f, a, a_prev):
        return mdp.reward(S, f, a, a_prev, w_contact=args.contact_reward), mdp.soft_termination(S, f)

    def _gae_targets(V, rews, dones):
        """GAE(lambda) returns over the imagined transitions; V is (H+1, B), bootstrapped from V[-1]."""
        R = V[-1]
        targets = []
        for t in range(HZ - 1, -1, -1):
            R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
            targets.append(R)
        return torch.stack(targets[::-1])

    def _critic_loss(X, Y):
        return ((critic(X) - Y) ** 2).mean()

    def _wm_norm_data(S0, S1, a, a_prev, xi):
        return wm.inputs(S0, a, a_prev, normalize_xi(xi)), wm.targets(S0, S1), WorldModel.increments(S0, S1)

    def _critic_input(S, f, xi_n, g):
        return torch.cat((mdp.critic_features(S, f, xi_n), g), -1)

    if args.overlap_wm:
        assert args.cuda_graph, "--overlap_wm needs --cuda_graph"
        wm_imag = copy.deepcopy(wm)  # the world model imagination reads (synchronized from wm at each iteration start)
        for _p in wm_imag.parameters():
            _p.requires_grad_(False)
        WM_SYNC = (list(wm_imag.parameters()) + list(wm_imag.buffers()), [t.detach() for t in list(wm.parameters()) + list(wm.buffers())])
        WM_SIDE = new_stream()
    else:
        wm_imag = wm
    OCRIT = args.overlap_critic
    if OCRIT:
        assert args.overlap_wm, "--overlap_critic needs --overlap_wm"
        critic_imag = copy.deepcopy(critic)  # the critic the policy update bootstraps with (synchronized before each critic update)
        for _p in critic_imag.parameters():
            _p.requires_grad_(False)
        CRIT_SYNC = (list(critic_imag.parameters()) + list(critic_imag.buffers()), [t.detach() for t in list(critic.parameters()) + list(critic.buffers())])
        CRIT_SIDE = new_stream()
        # the policy update writes its critic data to CB; it is snapshotted to CD before each critic update reads it
        CB = {"X": torch.zeros(HZ + 1, args.pi_batch, CRITIC_IN, device=dev), "r": torch.zeros(HZ, args.pi_batch, device=dev),
              "d": torch.zeros(HZ, args.pi_batch, device=dev)}  # fmt: skip
        CD = {k: torch.zeros_like(v) for k, v in CB.items()}
    else:
        critic_imag = critic
    wm_rollout = compile_(_wm_rollout)
    wm_err = compile_(_wm_err)
    imag_step = compile_(_imag_step)
    reward_term = compile_(_reward_term)
    critic_input_c = compile_(_critic_input)
    wm_norm_data_c = compile_(_wm_norm_data)
    gae_targets_c = compile_(_gae_targets)
    critic_loss_c = compile_(_critic_loss)

    def lr_at(it: int) -> float:
        if it >= args.lr_decay_iters:
            return args.lr * 0.03
        return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))

    def set_requires_grad(m: nn.Module, flag: bool):
        for p in m.parameters():
            p.requires_grad_(flag)

    # ------------------------------------------------------------------------------------------------
    mirror = Mirror(robot, layout.slices, dev) if args.wm_mirror > 0 else None

    def _mirror_windows(w: dict, n: int) -> dict:
        """Replace the first n windows by their mirror images (states, actions, sim context)."""
        out = dict(w)
        ms = lambda x: flatten_state(mirror.state(unflatten_state(x)))  # noqa: E731
        for k, fn in (("s", ms), ("s1", ms), ("a", mirror.joints), ("a_prev", mirror.joints), ("xi", mirror.xi)):
            out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
        return out

    def wm_update():
        w = buffer.sample_windows(args.wm_batch, args.wm_window)
        if mirror is not None:
            w = _mirror_windows(w, int(args.wm_batch * args.wm_mirror))
        S_hat = wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
        loss, e_last = wm_err(S_hat, w["s1"], w["mask"])
        opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt_wm.step()
        m = w["mask"][:, -1]
        return loss.detach() / args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)

    def sample_valid_starts(B: int):
        if args.no_sync:
            # fixed-size selection without reading the valid count on the host: stable-sort the valid
            # candidates first (only starts within H frames of a clip end are invalid, < 1%)
            s, h = buffer.sample_starts(2 * B, Hh)
            f = s["f"]
            ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
            idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
            return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}
        starts, hists, n = [], [], 0
        while n < B:
            s, h = buffer.sample_starts(2 * B, Hh)
            f = s["f"]
            ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
            idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
            starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
            n += len(idx)
        cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
        return cat(starts), cat(hists)

    @torch.no_grad()
    def ema_update():
        """The EMA step of ``AveragedModel.update_parameters`` (same lerp) without its host-side first-call test; the
        host-side counter n_averaged is advanced by the training loop."""
        avg = list(pi_avg.module.parameters()) + list(pi_avg.module.buffers())
        live = [t.detach() for t in list(pi.parameters()) + list(pi.buffers())]
        assert all(t.is_floating_point() for t in avg)
        torch._foreach_lerp_(avg, live, 1 - args.pi_ema)

    class Graphed:
        """Run ``fn`` eagerly until ``ready()``; then eagerly on a side stream for ``warmup`` calls, capture it as a CUDA
        graph on the next call and replay it from then on. Each call is one update; outputs are cloned out of the graph
        pool. Without CUDA every call is eager."""

        def __init__(self, fn, ready, warmup: int = 3, own_stream: bool = False):
            self.fn, self.ready, self.warmup, self.calls, self.graph, self.out = fn, ready, warmup, 0, None, None
            # own_stream: capture on a dedicated stream. Graphs captured on the shared default capture stream share its
            # cuBLAS workspace, so they must never replay concurrently (--overlap_wm replays two at once)
            self.cap_stream = new_stream() if own_stream else None

        def __call__(self):
            if not CUDA or (self.graph is None and not self.ready()):
                return self.fn()
            self.calls += 1
            if self.calls <= self.warmup:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    out = self.fn()
                torch.cuda.current_stream().wait_stream(side)
                return out
            if self.graph is None:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()  # return the eager phase's cached blocks before the graph takes its own pool
                t0 = time.time()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.cap_stream):
                    self.out = self.fn()
                torch.cuda.synchronize()
                print(f"cuda_graph: captured {self.fn.__name__} in {time.time() - t0:.1f} s, "
                      f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved", flush=True)  # fmt: skip
            self.graph.replay()
            return tuple(x.clone() for x in self.out)

    def policy_update():
        s, h = sample_valid_starts(args.pi_batch)
        S = unflatten_state(s["s"])
        xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
        xi_n = normalize_xi(xi)
        # the history as the deployed policy sees it: the stored states of the last Hh steps (the episode's first one
        # repeated before the episode start), each against its slot's reference frame
        with torch.no_grad():
            o_hist = mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], mdp.history_frames(f, Hh))
        o_hist = mdp.add_noise(o_hist)
        if not args.overlap_wm:  # with --overlap_wm, wm_imag never needs gradients and wm trains concurrently
            set_requires_grad(wm, False)
        set_requires_grad(critic, False)
        B = args.pi_batch
        g0 = motion.goal(f, K)
        g = g0
        S0 = S
        Z = None
        if args.batch_goal_enc:  # the goals depend only on the reference: encode all H x B of them at once, off the serial chain
            F = f.unsqueeze(0) + torch.arange(HZ, device=f.device, dtype=f.dtype).unsqueeze(1)
            G_all = motion.goal(F.flatten(), K).view(HZ, B, -1)
            Z = pi.encode(G_all)
        Ss, As, Aps, Fs, Gs = [], [], [], [], []
        for t in range(HZ):
            Aps.append(a_prev)
            S, a_prev, o_hist, f, g = imag_step(S, o_hist, a_prev, f, xi, xi_n, g, None if Z is None else Z[t])
            Ss.append(S), As.append(a_prev), Fs.append(f), Gs.append(g)
        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        f_all = flat(Fs)
        r, d = reward_term(S_all, f_all, flat(As), flat(Aps))
        r, d = r.view(HZ, B), d.view(HZ, B)
        v_boot = critic_imag((critic_input_c if args.compile_more else _critic_input)(S, f, xi_n, g))
        # --cuda_graph: survival products as a loop (cumprod's backward reads the host)
        J, c_t, c = actor_objective(r, d, v_boot, args.gamma, loop_cumprod=GRAPH)
        r_sum = (c_t * r).detach().sum(0)
        rews, dones = r.detach(), d.detach()
        loss = -J.mean()
        opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
        if args.pi_clip_value > 0:
            nn.utils.clip_grad_value_(pi.parameters(), args.pi_clip_value)
        if args.no_sync:
            # skip a non-finite update without a host read: zero the gradients on the GPU and gate the optimizer step (parameters
            # and all optimizer state unchanged; the plain Adam path without --fused_adam only zeroes the gradients, so its
            # momenta still move the parameters); counted in the log column nonfinite
            finite = torch.isfinite(gn)
            NONFINITE.add_((~finite).long())
            for p in pi.parameters():
                if p.grad is not None:
                    p.grad.copy_(torch.where(finite, p.grad, 0.0))
            if isinstance(opt_pi, torch.optim.Optimizer) and not opt_pi.defaults.get("fused"):
                opt_pi.step()
            elif isinstance(opt_pi, torch.optim.Optimizer):
                opt_pi.found_inf = (~finite).float()  # the fused kernel skips the step and undoes the step count
                try:
                    opt_pi.step()
                finally:
                    opt_pi.found_inf = None
            else:
                opt_pi.step(ok=finite)
        elif torch.isfinite(gn):
            opt_pi.step()
        if pi_avg is not None:
            if GRAPH and int(pi_avg.n_averaged) > 0:
                ema_update()
            else:
                pi_avg.update_parameters(pi)
        if not args.overlap_wm:
            set_requires_grad(wm, True)
        set_requires_grad(critic, True)
        # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------
        v_loss = torch.zeros(())
        with torch.no_grad():
            S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
            f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
            g_c = torch.cat((g0.unsqueeze(0), torch.stack(Gs)), 0).flatten(0, 1)
            xi_c = xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
            X = critic_input_c(S_c, f_c, xi_c, g_c).view(HZ + 1, B, -1)
        if OCRIT:  # the critic trains in critic_update, on a side stream (main loop)
            CB["X"].copy_(X), CB["r"].copy_(rews), CB["d"].copy_(dones)
            return loss.detach(), v_loss.detach(), (r_sum / HZ / 0.1).mean(), gn.detach(), c.mean().detach()
        v_loss = critic_fit(X, rews, dones)
        return loss.detach(), v_loss.detach(), (r_sum / HZ / 0.1).mean(), gn.detach(), c.mean().detach()

    def critic_update():
        return (critic_fit(CD["X"], CD["r"], CD["d"]).detach(),)

    def critic_fit(X, rews, dones):
        critic.norm.update(X)
        with torch.no_grad():
            targets = (gae_targets_c if args.fused_adam else _gae_targets)(critic(X), rews, dones)  # (H, B)
        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // args.critic_minibatches
        for _ in range(args.critic_epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(args.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = (critic_loss_c if args.fused_adam else _critic_loss)(Xf[idx], Yf[idx])
                opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_v.step()
        return v_loss

    # ------------------------------------------------------------------------------------------------
    sim_cfg = make_sim(robot)
    if args.compile_more:
        # the simulator wrapper calls these once per control step in eager mode otherwise (FK + rotations: thousands of kernels)
        mdp.reward, mdp.termination, mdp.obs = compile_(mdp.reward), compile_(mdp.termination), compile_(mdp.obs)
        motion.goal = compile_(motion.goal)
    env = TrackingSim(sim_cfg, args.num_envs, robot, motion, mdp, dev, gamma=args.gamma, fail_reset=args.fail_reset, bin_fix=args.bin_fix)
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, J, layout.dim)
    obs_hist = torch.zeros(args.num_envs, Hh, mdp.obs_dim, device=dev)

    CG = {"calls": 0}  # --collect_graph: static tensors and the graph

    @torch.no_grad()
    def _collect_core():
        """One collection step up to the episode ends, on the static tensors of CG (the --collect_graph body)."""
        o = env.observe()
        fresh = env.ep_step == 0
        oh = CG["obs_hist"]
        oh_new = torch.where(fresh[:, None, None], env.fresh_history(Hh), torch.cat((oh[:, 1:], o.unsqueeze(1)), 1))
        g = motion.goal(env.f, K)
        if OVL:  # --overlap_collect: act with the snapshot; buffer and normalizer updates run in ovl_ingest
            a = pi_act(oh_new, g)
        else:
            pi.obs_norm.update(o)
            pi.goal_norm.update(g)
            a = pi(oh_new, g)
        a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
        out = env.step_core(a)
        if OVL:
            stash = {k: out[k].clone() for k in OVL_KEYS}
            stash["o"], stash["g"] = o.clone(), g.clone()
        else:
            buffer.add_device(out)
            S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
            wm_in, wm_out, wm_inc = (wm_norm_data_c if args.compile_more else _wm_norm_data)(S0, S1, out["a"], out["a_prev"], out["xi"])
            wm.in_norm.update(wm_in)
            wm.out_norm.update(wm_out)
            wm.inc_norm.update(wm_inc)
        oh.copy_(oh_new)
        # the simulator wrapper rebinds these per step: copy them back into the static tensors the graph reads
        CG["f"].copy_(env.f), CG["ep_step"].copy_(env.ep_step), CG["a_prev"].copy_(env.a_prev)
        env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
        core = {"done": out["done"], "term": out["term"], "f": out["f"], "r_mean": out["r"].mean() / 0.1}
        if args.reset_masked:  # the episode ends in the graph too (reset_masked writes f, ep_step, a_prev in place)
            out = env.step_tail_masked(out)
            n = out["n_done"]
            nan = torch.full((), float("nan"), device=dev)
            core.update(ep_len=torch.where(n > 0, out["ep_len_sum"] / n.clamp(min=1), nan),
                        ep_ret=torch.where(n > 0, out["ep_ret_norm_sum"] / n.clamp(min=1), nan),
                        term_sum=out["term"].float().sum(), done_sum=n)  # fmt: skip
        if OVL:
            core["stash"] = stash
        return core

    @torch.no_grad()
    def collect_graphed_step():
        import warp as wp
        from mjlab.sim.sim_data import TorchArray

        nonlocal obs_hist
        if CG["calls"] == 0:
            CG.update(obs_hist=obs_hist.clone(), f=env.f.clone(), ep_step=env.ep_step.clone(), a_prev=env.a_prev.clone())
            env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
        CG["calls"] += 1
        if CG["calls"] <= 3 or not CUDA:  # warmup on the default stream (Warp's own stream orders with it implicitly)
            out = _collect_core()
        elif "graph" not in CG:
            torch.cuda.synchronize()
            t0 = time.time()
            CG["graph"] = torch.cuda.CUDAGraph()
            setitem, env.sim.use_cuda_graph = TorchArray.__setitem__, False  # as eprobe_graph_setup
            TorchArray.__setitem__ = lambda self, idx, value: self._tensor.__setitem__(idx, value)
            try:
                with torch.cuda.graph(CG["graph"], capture_error_mode="thread_local"):
                    ws = wp.stream_from_torch(torch.cuda.current_stream())
                    with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                        wp.capture_begin(stream=ws, external=True)
                        try:
                            CG["out"] = _collect_core()
                        finally:
                            CG["wp_graph"] = wp.capture_end(stream=ws)  # keep: it holds the captured kernels' modules
            finally:
                TorchArray.__setitem__, env.sim.use_cuda_graph = setitem, True
            torch.cuda.synchronize()
            print(f"--collect_graph: captured one collection step in {time.time() - t0:.1f} s", flush=True)
            CG["graph"].replay()  # the capture itself does not run the step
            out = CG["out"]
        else:
            CG["graph"].replay()
            out = CG["out"]
        buffer.advance_host()
        obs_hist = CG["obs_hist"]
        return out

    OVL = args.overlap_collect
    if OVL:
        assert args.collect_graph and args.reset_masked and args.no_sync, "--overlap_collect needs --collect_graph --reset_masked --no_sync"
        pi_act = copy.deepcopy(pi).requires_grad_(False)  # the acting snapshot (parameters and normalizers, copied each iteration)
        OVL_SYNC = (list(pi_act.parameters()) + list(pi_act.buffers()), [t.detach() for t in list(pi.parameters()) + list(pi.buffers())])
        OVL_KEYS = sorted(set(buffer.fields) | {"s", "s1", "a", "a_prev", "xi"})
        OVL_SIDE, OVL_PEND = new_stream(), []
        OVL_STATS = (("ep_len", "ep_len"), ("ep_ret", "ep_ret"), ("term", "term_sum"), ("done", "done_sum"))

    @torch.no_grad()
    def ovl_ingest(stats: dict):
        """--overlap_collect: wait for the side-stream collection, then write its transitions and normalizer updates."""
        wait_for(OVL_SIDE)
        for st in OVL_PEND:
            if CUDA:
                for v in st.values():
                    v.record_stream(torch.cuda.current_stream())
            pi.obs_norm.update(st["o"])
            pi.goal_norm.update(st["g"])
            buffer.add_device(st)
            S0, S1 = unflatten_state(st["s"]), unflatten_state(st["s1"])
            wm_in, wm_out, wm_inc = (wm_norm_data_c if args.compile_more else _wm_norm_data)(S0, S1, st["a"], st["a_prev"], st["xi"])
            wm.in_norm.update(wm_in)
            wm.out_norm.update(wm_out)
            wm.inc_norm.update(wm_inc)
            stats["r"].append(st["r_mean"])
            for k_s, k_c in OVL_STATS:
                stats[k_s].append(st[k_c])
        OVL_PEND.clear()

    @torch.no_grad()
    def collect(n_steps: int, stats: dict):
        nonlocal obs_hist, sim_steps
        if OVL:
            for _ in range(n_steps):
                core = collect_graphed_step()
                sim_steps += args.num_envs
                st = {k: v.clone() for k, v in core["stash"].items()}
                st["r_mean"] = core["r_mean"].clone()
                for _k, k_c in OVL_STATS:
                    st[k_c] = core[k_c].clone()
                OVL_PEND.append(st)
            return
        if args.collect_graph:
            for _ in range(n_steps):
                core = collect_graphed_step()
                sim_steps += args.num_envs
                stats["r"].append(core["r_mean"].clone())
                if args.reset_masked:  # every step appends; steps without an ended episode carry NaN means (skipped in the log)
                    for k_s, k_c in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"), ("term", "term_sum"), ("done", "done_sum")):
                        stats[k_s].append(core[k_c].clone())
                    continue
                out = env.step_tail({"done": core["done"], "term": core["term"], "f": core["f"]})
                if "ep_len" in out:
                    stats["ep_len"].append(out["ep_len"].mean())
                    stats["ep_ret"].append(out["ep_ret_norm"].mean())
                    stats["term"].append(core["term"].float().sum())
                    stats["done"].append(core["done"].float().sum())
            return
        for _ in range(n_steps):
            o = env.observe()
            fresh = env.ep_step == 0
            obs_hist = torch.where(fresh[:, None, None], env.fresh_history(Hh), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
            g = motion.goal(env.f, K)
            pi.obs_norm.update(o)
            pi.goal_norm.update(g)
            a = pi(obs_hist, g)
            a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
            out = env.step(a)
            buffer.add(out)
            S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
            wm_in, wm_out, wm_inc = (wm_norm_data_c if args.compile_more else _wm_norm_data)(S0, S1, out["a"], out["a_prev"], out["xi"])
            wm.in_norm.update(wm_in)
            wm.out_norm.update(wm_out)
            wm.inc_norm.update(wm_inc)
            sim_steps += args.num_envs
            stats["r"].append(out["r"].mean() / 0.1)
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append(out["term"].float().sum())
                stats["done"].append(out["done"].float().sum())

    if GRAPH:
        assert not args.reset_masked or args.collect_graph, "--reset_masked needs --collect_graph"
        if args.reset_masked:
            env.use_static_focus()
        assert not args.collect_graph or args.graph_early, "--collect_graph needs --graph_early"
        buffer.use_device_ptr(device_size=args.graph_early)
        # captured sampling has static bounds (buffer.size): capture once the buffer is full (--graph_early: device-side
        # bounds, capture at once)
        full = (lambda: True) if args.graph_early else (lambda: buffer.size == buffer.T)
        wm_update_g = Graphed(wm_update, full, own_stream=args.overlap_wm)
        policy_update_g = Graphed(policy_update, lambda: full() and int(pi_avg.n_averaged if pi_avg is not None else 1) > 0)
        critic_update_g = Graphed(critic_update, lambda: full() and int(pi_avg.n_averaged if pi_avg is not None else 1) > 0, own_stream=True)
    else:
        assert not (args.collect_graph or args.reset_masked), "--collect_graph / --reset_masked need --cuda_graph"
        wm_update_g, policy_update_g, critic_update_g = wm_update, policy_update, critic_update

    EPROBE = args.eprobe_share > 0  # --eprobe_share; off: code path and random stream unchanged
    if EPROBE:
        EP_TILE = torch.cat([torch.arange(int(motion.clip_start[c]), int(motion.clip_end[c]) - 1, args.eprobe_tile)
                             for c in range(len(motion.names))]).to(dev)  # fmt: skip
        N_TILE = len(EP_TILE)
        # --eprobe_active N (algorithm): each sweep probes N of the tiles: those with recent failures first (up to half), the
        # rest the tiles probed longest ago, so every tile is still covered every few sweeps
        P_EP = min(args.eprobe_active, N_TILE) if args.eprobe_active > 0 else N_TILE
        TILE_SCORE = torch.zeros(N_TILE, device=dev)  # decayed failures per tile
        TILE_AGE = torch.full((N_TILE,), 1 << 20, dtype=torch.long, device=dev) + torch.randperm(N_TILE, device=dev)  # sweeps since probed
        EP_SEL = [torch.arange(P_EP, device=dev)]
        assert pi_avg is not None, "--eprobe_share sweeps the EMA policy: needs --pi_ema"
        assert not args.eprobe_async or args.eprobe_graph, "--eprobe_async needs --eprobe_graph"
        EP_PI = copy.deepcopy(pi_avg.module) if args.eprobe_async else pi_avg.module  # sweep policy (async: a snapshot)
        EP_SIDE, EP_ASYNC, ITER_NOW = (torch.cuda.Stream() if args.eprobe_async and CUDA else None), {}, [0]
        penv = TrackingSim(make_sim(robot), P_EP, robot, motion, mdp, dev, eval_mode=True, randomize=False, reset_noise=False)
        EP_FAIL = torch.zeros(motion.num_bins, device=dev)  # decayed counts of first failures per bin
        # bin b -> the next bin of the same clip (or itself at the clip end): walking it --eprobe_win times spreads a failure
        # weight back over the window before it
        _nxt = torch.arange(motion.num_bins, device=dev) + 1
        EP_NEXT = torch.where((_nxt < motion.num_bins) & (motion.bin_clip[_nxt.clamp(max=motion.num_bins - 1)] == motion.bin_clip), _nxt, _nxt - 1)
        print(f"--eprobe: {P_EP} probe worlds of {N_TILE} tiles of {args.eprobe_tile} frames", flush=True)

    def eprobe_select():
        """Tile index of each probe world for the next sweep."""
        if P_EP == N_TILE:
            return torch.arange(N_TILE, device=dev)
        nf = min(int((TILE_SCORE > 0).sum()), P_EP // 2)
        hot = torch.argsort(TILE_SCORE, descending=True)[:nf]
        age = TILE_AGE.clone()
        age[hot] = -1
        rest = torch.argsort(age, descending=True)[: P_EP - nf]
        return torch.cat((hot, rest))

    @torch.no_grad()
    def eprobe_sweep_eager(n_steps, stop, fcap):
        hist = None
        fail_f = torch.full((P_EP,), -1, dtype=torch.long, device=dev)
        for _ in range(n_steps):
            o = penv.observe()
            hist = penv.fresh_history(Hh) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            a = pi_avg.module(hist, motion.goal(penv.f, K))
            alive = ~penv.done_eval.clone()
            f_now = penv.f.clone()
            out = penv.step(a)
            fail_f = torch.where(alive & (out["term"] | ~torch.isfinite(a).all(-1)), f_now, fail_f)  # a non-finite world counts as failed
            penv.done_eval |= penv.f >= stop
            penv.f = torch.minimum(penv.f, fcap)
            if bool(penv.done_eval.all()):
                break
        return fail_f

    EPG = {}  # --eprobe_graph: static tensors and the graph

    def _eprobe_step():
        o = penv.observe()
        h = torch.cat((EPG["hist"][:, 1:], o.unsqueeze(1)), 1)
        a = EP_PI(h, motion.goal(penv.f, K))
        alive = ~penv.done_eval.clone()
        f_now = penv.f.clone()
        out = penv.step(a)
        ff = torch.where(alive & (out["term"] | ~torch.isfinite(a).all(-1)), f_now, EPG["fail_f"])  # non-finite world: failed
        penv.done_eval |= penv.f >= EPG["stop"]
        f1 = torch.minimum(penv.f, EPG["fcap"])
        # the simulator wrapper rebinds these per step: copy them back into the static tensors the graph reads
        EPG["hist"].copy_(h), EPG["fail_f"].copy_(ff), EPG["f"].copy_(f1)
        EPG["ep_step"].copy_(penv.ep_step), EPG["a_prev"].copy_(penv.a_prev)
        penv.f, penv.ep_step, penv.a_prev = EPG["f"], EPG["ep_step"], EPG["a_prev"]

    def eprobe_replay(k: int, stream=None):
        """k sweep steps: replays of the captured step (on ``stream`` if given), eager steps without CUDA."""
        if not CUDA:
            for _ in range(k):
                _eprobe_step()
        elif stream is None:
            for _ in range(k):
                EPG["graph"].replay()
        else:
            with torch.cuda.stream(stream):
                for _ in range(k):
                    EPG["graph"].replay()

    @torch.no_grad()
    def eprobe_sweep_graphed(n_steps, stop, fcap):
        eprobe_replay(eprobe_graph_setup(n_steps, stop, fcap))
        return EPG["fail_f"].clone()

    @torch.no_grad()
    def eprobe_graph_setup(n_steps, stop, fcap):
        """eprobe_sweep_eager as replays of one captured step. The first history is set eagerly, moved one slot towards
        the future; the first step shifts it back and appends o_0 again (the state has not moved), so the histories
        match the eager loop."""
        import warp as wp
        from mjlab.sim.sim_data import TorchArray

        if not EPG:
            EPG.update(hist=torch.zeros(P_EP, Hh, mdp.obs_dim, device=dev), fail_f=torch.zeros(P_EP, dtype=torch.long, device=dev),
                       stop=torch.zeros(P_EP, dtype=torch.long, device=dev), fcap=torch.zeros(P_EP, dtype=torch.long, device=dev),
                       f=penv.f.clone(), ep_step=penv.ep_step.clone(),
                       a_prev=penv.a_prev.clone())  # fmt: skip
        EPG["stop"].copy_(stop), EPG["fcap"].copy_(fcap), EPG["fail_f"].fill_(-1)
        EPG["f"].copy_(penv.f), EPG["ep_step"].copy_(penv.ep_step), EPG["a_prev"].copy_(penv.a_prev)
        penv.f, penv.ep_step, penv.a_prev = EPG["f"], EPG["ep_step"], EPG["a_prev"]
        penv.observe()
        EPG["hist"][:, 1:].copy_(penv.fresh_history(Hh)[:, :-1])
        penv._obs = None
        if CUDA and "graph" not in EPG:
            for _ in range(3):  # warmup on the default stream (Warp's own stream orders with it implicitly)
                _eprobe_step()
            n_steps -= 3  # the warmup steps are sweep steps; the capture below records its step without running it
            torch.cuda.synchronize()
            t0 = time.time()
            EPG["graph"] = torch.cuda.CUDAGraph()
            # mjlab writes simulator arrays on Warp's stream and launches Warp's own step graph, neither of which may enter a
            # torch capture: write on the capture stream, launch the step's kernels (Warp's capture_while solver loop becomes a
            # conditional node of this graph)
            setitem, penv.sim.use_cuda_graph = TorchArray.__setitem__, False
            TorchArray.__setitem__ = lambda self, idx, value: self._tensor.__setitem__(idx, value)
            try:
                # own capture stream: cuBLAS workspaces are keyed by stream, and graphs captured on torch's shared default capture
                # stream would share one workspace with the training graphs that this graph runs concurrently with (--eprobe_async)
                with torch.cuda.graph(EPG["graph"], stream=torch.cuda.Stream(), capture_error_mode="thread_local"):
                    ws = wp.stream_from_torch(torch.cuda.current_stream())
                    with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                        wp.capture_begin(stream=ws, external=True)
                        try:
                            _eprobe_step()
                        finally:
                            EPG["wp_graph"] = wp.capture_end(stream=ws)  # keep: it holds the captured kernels' modules
            finally:
                TorchArray.__setitem__, penv.sim.use_cuda_graph = setitem, True
            torch.cuda.synchronize()
            print(f"--eprobe_graph: captured one sweep step in {time.time() - t0:.1f} s", flush=True)
        return n_steps  # steps left to replay

    @torch.no_grad()
    def eprobe_burst(it):
        """--eprobe_share: one sweep of deployed-policy rollouts (evaluation conditions, EMA policy) over all clips; first
        failures update EP_FAIL; the focus reset distribution of the training simulator becomes the failure weights spread over
        the --eprobe_win bins before each failure."""
        m, P = motion, P_EP
        t0 = time.time()
        EP_SEL[0] = eprobe_select()
        tiles = EP_TILE[EP_SEL[0]]
        cid = m.clip_id[tiles]
        lead = int(torch.randint(args.eprobe_lead_min, args.eprobe_lead_max + 1, (1,)))
        f0 = torch.maximum(tiles - lead, m.clip_start[cid])
        # a probe is done at its tile end or at the clip's last frame (the full evaluation also checks the last transition);
        # finished probes keep stepping with the frame capped so that f + 1 stays in the clip
        stop = torch.minimum(tiles + args.eprobe_tile, m.clip_end[cid])
        fcap = torch.minimum(stop, m.clip_end[cid] - 1)
        ids = torch.arange(P, device=dev)
        penv.done_eval[:] = False
        penv.failed_eval[:] = False
        penv.reset(ids, f0)
        if args.eprobe_async:
            avg = list(pi_avg.module.parameters()) + list(pi_avg.module.buffers())
            torch._foreach_copy_(list(EP_PI.parameters()) + list(EP_PI.buffers()), avg)
            EP_ASYNC.update(it=it, lead=lead, t0=t0, left=eprobe_graph_setup(lead + args.eprobe_tile, stop, fcap), first=True)
            return
        if args.eprobe_graph:
            fail_f = eprobe_sweep_graphed(lead + args.eprobe_tile, stop, fcap)
        else:
            fail_f = eprobe_sweep_eager(lead + args.eprobe_tile, stop, fcap)
        eprobe_finish(it, lead, t0, fail_f)

    @torch.no_grad()
    def eprobe_async_tick(launch):
        """--eprobe_async, per iteration: launch=False: if the running sweep's last steps were launched in an earlier iteration,
        wait for them and apply its failures; launch=True: launch the next steps of the running sweep on the side stream."""
        if not EP_ASYNC:
            return
        if not launch:
            if EP_ASYNC["left"] == 0:
                if CUDA:
                    torch.cuda.current_stream().wait_event(EP_ASYNC["done"])
                eprobe_finish(EP_ASYNC["it"], EP_ASYNC["lead"], EP_ASYNC["t0"], EPG["fail_f"].clone())
                EP_ASYNC.clear()
            return
        if EP_ASYNC["left"] == 0:
            return
        if EP_ASYNC.pop("first", False) and CUDA:
            EP_SIDE.wait_stream(torch.cuda.current_stream())  # the reset, static inputs and policy snapshot
        k = min(args.eprobe_async, EP_ASYNC["left"])
        eprobe_replay(k, EP_SIDE)
        EP_ASYNC["left"] -= k
        if EP_ASYNC["left"] == 0 and CUDA:
            EP_ASYNC["done"] = torch.cuda.Event()
            EP_ASYNC["done"].record(EP_SIDE)

    def eprobe_finish(it, lead, t0, fail_f):
        m, P = motion, P_EP
        TILE_SCORE.mul_(args.eprobe_decay)
        TILE_SCORE.index_add_(0, EP_SEL[0], (fail_f >= 0).float())
        TILE_AGE.add_(1)
        TILE_AGE[EP_SEL[0]] = 0
        EP_FAIL.mul_(args.eprobe_decay)
        fb = m.frame_bin[fail_f[fail_f >= 0]]
        EP_FAIL.index_add_(0, fb, torch.ones_like(fb, dtype=EP_FAIL.dtype))
        if EP_FAIL.sum() > 0:
            w, q = EP_FAIL.clone(), EP_FAIL.clone()
            for _ in range(args.eprobe_win):  # q[b] = sum of w over b .. b + win (same clip): the window before each failure
                w = w[EP_NEXT] * (EP_NEXT != torch.arange(m.num_bins, device=dev)).float()
                q += w
            env.set_focus(q / q.sum(), args.eprobe_share)
        nf = int((fail_f >= 0).sum())
        fl = sorted({(m.names[int(m.clip_id[f])].replace("_subject", "_s"), int(f - m.clip_start[m.clip_id[f]])) for f in fail_f[fail_f >= 0].tolist()})
        lag = f" | applied at it {ITER_NOW[0]}" if args.eprobe_async else ""
        print(f"--eprobe it {it}: lead {lead} | {nf}/{P} failures {fl[:8]} | {time.time() - t0:.1f} s{lag}", flush=True)

    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    collect(args.warmup_steps, stats)

    t_log = time.time()
    step_acc = 0.0
    agg = {"wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": []}
    # first iteration with a policy update (after --wm_only_iters)
    POLICY_START = args.wm_only_iters if args.wm_only_iters == 0 else None
    DECAY_AT = [None]  # --lr_decay_ret: iteration of the trigger

    # Wall clock. The updates are queued on the device without waiting for it, so the host can be ahead of the work it
    # has launched by up to the iterations since the last read (--log_every). During the last APPROACH_S + SUBMIT_LEAD_S
    # seconds before a mark the loop waits for the device after every iteration. On entering that window the policy is
    # handed over once (it stands if a long iteration, such as a probe sweep's set-up, then runs into the mark); the
    # hand-over for the mark is made when one more typical iteration would end later than SUBMIT_LEAD_S before it.
    next_ckpt_s = args.ckpt_minutes * 60
    it_s, t_iter = 1.0, None  # seconds per iteration (logging); end of the previous iteration inside the window
    approach = handed = None  # the mark being approached / already served
    window: list[float] = []  # iteration times measured inside the current window
    it = 0
    while True:
        lr = lr_at(it)
        pi_mult = args.pi_lr_mult  # --lr_decay_ret: ramps to 1 after the trigger
        if DECAY_AT[0] is not None:
            pi_mult = args.pi_lr_mult + (1.0 - args.pi_lr_mult) * min(1.0, (it - DECAY_AT[0]) / max(args.lr_decay_len, 1))
            if args.pi_anneal_len > 0 and it >= DECAY_AT[0] + args.lr_decay_len:
                u = min(1.0, (it - DECAY_AT[0] - args.lr_decay_len) / args.pi_anneal_len)
                pi_mult = args.pi_anneal_min + (1.0 - args.pi_anneal_min) * 0.5 * (1 + math.cos(math.pi * u))
        for o in (opt_wm, opt_pi, opt_v):
            for gparam in o.param_groups:
                if torch.is_tensor(gparam["lr"]):
                    gparam["lr"].fill_(lr * (pi_mult if o is opt_pi else 1.0))
                else:
                    gparam["lr"] = lr * (pi_mult if o is opt_pi else 1.0)
        step_acc += 1.0 / args.utd
        n = int(step_acc)
        step_acc -= n
        if OVL and OVL_PEND:  # the previous iteration's side-stream collection (before anything here touches env)
            ovl_ingest(stats)
        if args.eprobe_async:
            ITER_NOW[0] = it
            eprobe_async_tick(launch=False)
            assert not (EP_ASYNC and it >= args.eprobe_start and it % args.eprobe_every == 0), "--eprobe_async too small"
        if EPROBE and it >= args.eprobe_start and it % args.eprobe_every == 0:
            eprobe_burst(it)
        if args.eprobe_async:
            eprobe_async_tick(launch=True)
        if OVL:
            torch._foreach_copy_(*OVL_SYNC)
            if "graph" in CG or not CUDA:  # captured: replay on the side stream, overlapping the updates below
                let_wait(OVL_SIDE)
                with on_stream(OVL_SIDE):
                    collect(n, stats)
            else:  # warmup and capture on the default stream
                collect(n, stats)
                ovl_ingest(stats)
        else:
            collect(n, stats)
        if args.overlap_wm:
            torch._foreach_copy_(*WM_SYNC)  # imagination uses the world model of the iteration start
            let_wait(WM_SIDE)
            with on_stream(WM_SIDE):
                for _ in range(args.wm_batches):
                    l, e8 = wm_update_g()
        else:
            for _ in range(args.wm_batches):
                l, e8 = wm_update_g()
        agg["wm"].append(l), agg["wm8"].append(e8)
        if POLICY_START is None and it + 1 >= args.wm_only_iters:
            POLICY_START = args.wm_only_iters
            print(f"policy updates start at iteration {POLICY_START}", flush=True)
        if POLICY_START is not None and it >= POLICY_START:
            n_avg0 = int(pi_avg.n_averaged) if pi_avg is not None else 0
            pl, vl, ir, gn, surv = policy_update_g()
            if GRAPH and pi_avg is not None and int(pi_avg.n_averaged) == n_avg0:
                pi_avg.n_averaged += 1  # ema_update (and a graph replay) does not advance the host-side counter
            if OCRIT:  # previous critic update done -> snapshot it for the next policy update, then train on this one's data
                wait_for(CRIT_SIDE)
                torch._foreach_copy_(*CRIT_SYNC)
                for _k in CD:
                    CD[_k].copy_(CB[_k])
                let_wait(CRIT_SIDE)
                with on_stream(CRIT_SIDE):
                    (vl,) = critic_update_g()
            agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
        if args.overlap_wm:
            wait_for(WM_SIDE)
        if OCRIT and (it + 1) % args.log_every == 0:
            wait_for(CRIT_SIDE)  # its loss is read below
        if (it + 1) % args.log_every == 0:
            agg_had_pi = len(agg["pi"]) > 0
            mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
            mean_nn = lambda x: mean([v for v in (float(v) for v in x) if v == v])  # noqa: E731  (--reset_masked: NaN = no end)
            term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
            row = {"iteration": it + 1, "sim_steps": sim_steps, "wm": mean(agg["wm"]), "wm_e8": mean(agg["wm8"]),
                   "pi": mean(agg["pi"]), "v": mean(agg["v"]), "imag_rew": mean(agg["ir"]), "pi_gradnorm": mean(agg["gn"]),
                   "imag_survival": mean(agg["surv"]), "sim_rew": mean(stats["r"]), "ep_len": mean_nn(stats["ep_len"]),
                   "ep_ret_norm": mean_nn(stats["ep_ret"]), "term_frac": term_frac}  # fmt: skip
            it_s = (time.time() - t_log) / args.log_every  # the reads above waited for the device
            t_log = time.time()
            ctx.log(**row, it_per_s=1.0 / it_s, pi_mult=float(pi_mult), nonfinite=int(NONFINITE))
            deadline = args.lr_decay_by > 0 and it + 1 >= args.lr_decay_by
            if args.lr_decay_ret > 0 and DECAY_AT[0] is None and (row["ep_ret_norm"] >= args.lr_decay_ret or deadline):
                DECAY_AT[0] = it + 1
                why = (f"training return {row['ep_ret_norm']:.3f} >= {args.lr_decay_ret}" if row["ep_ret_norm"] >= args.lr_decay_ret
                       else f"deadline --lr_decay_by {args.lr_decay_by}")  # fmt: skip
                print(f"--lr_decay_ret: {why} at it {it + 1}: policy LR x{args.pi_lr_mult} -> x1 over {args.lr_decay_len} its", flush=True)
            stats = {k: [] for k in stats}
            agg = {k: [] for k in agg}
            if not (math.isfinite(row["wm"]) and (not agg_had_pi or math.isfinite(row["pi"]))):  # fail fast: a NaN run is lost
                print(f"NONFINITE_ABORT at it {it + 1}: wm {row['wm']} pi {row['pi']}", flush=True)
                raise RuntimeError(f"non-finite loss at iteration {it + 1}")

        # ---- hand-over: every --ckpt_every iterations / --ckpt_minutes, and right before each mark ----
        mark = ctx.next_mark()
        if mark is None:  # the last mark has passed
            break
        now = ctx.elapsed()
        timed = args.ckpt_minutes > 0 and now >= next_ckpt_s
        if timed:
            next_ckpt_s += args.ckpt_minutes * 60
        if (it + 1) % args.ckpt_every == 0 or timed:
            ctx.submit(deployed)
        if handed != mark and mark - now < SUBMIT_LEAD_S + APPROACH_S:
            if CUDA:
                torch.cuda.synchronize()
            if approach != mark:  # entering the window
                approach, window = mark, []
                ctx.submit(deployed)
            elif t_iter is not None:
                window.append(time.time() - t_iter)
            t_iter = time.time()
            typical = sorted(window)[len(window) // 2] if window else None  # the median: a sweep's set-up is an outlier
            if typical is not None and mark - ctx.elapsed() < SUBMIT_LEAD_S + 1.5 * typical:
                ctx.submit(deployed)
                handed, t_iter = mark, None
                if mark >= ctx.marks[-1]:
                    break
        it += 1
    return deployed
