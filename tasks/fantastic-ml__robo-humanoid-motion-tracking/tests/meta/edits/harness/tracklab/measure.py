"""Measure an exported tracking policy in the reference simulation.

    python -m tracklab.measure --policy OUT/policy_mark1.pt --motion-dir DIR --protocol full

The policy is a TorchScript archive with the eight inputs of ``POLICY_INPUTS`` in the task definition; nothing of
the training code is imported. Three protocols:

  full      every clip of the motion directory once, from its first frame to its last frame.
  segments  fixed-length segments from evenly spaced start frames of every clip.
  random    ``--replicas`` episodes per clip, each from a start frame drawn uniformly with ``--seed`` (leaving at
            least ``--segment-s`` of motion) to the clip's last frame.

An episode ends early when the task's termination fires (root height or tilt error over the threshold).
Normalized return = undiscounted reward sum of the episode / the largest value that sum can take over the whole
episode, so an early end scores low. The reported value is the mean over clips of the clip's mean over its
episodes.

  --perturbed 0   nominal simulation: foot friction 1.0, no domain randomization, no sensor noise, no pushes.
  --perturbed 1   training-range domain randomization, sensor noise, random root-velocity pushes every 1-3 s.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

try:  # inside the task package
    from tracklab import task
except ImportError:  # standing alone next to a copy of the task definition
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import task_def as task  # noqa: E402


def build_env(motion_dir: str, num_envs: int, device: str, perturbed: bool, seed: int, push_scale: float):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

    cfg = task.reference_env_cfg()
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = 1.0e9  # episodes end at the clip end / segment end or on termination only
    command = cfg.commands["motion"]
    command.motion_file = motion_dir
    command.pose_range = {}
    command.velocity_range = {}
    command.joint_position_range = (0.0, 0.0)
    command.sampling_mode = "uniform"  # the draw is replaced by fixed start frames (see evaluate)
    command.debug_vis = False
    if perturbed:
        push = make_tracking_env_cfg().events["push_robot"]
        if push_scale != 1.0:
            push.params["velocity_range"] = {
                key: (lo * push_scale, hi * push_scale) for key, (lo, hi) in push.params["velocity_range"].items()
            }
        if push_scale > 0.0:
            cfg.events["push_robot"] = push
    else:
        cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
        cfg.events["base_com"].params["ranges"] = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
        cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def episode_table(motion_dir: str, protocol: str, segment_s: float, stride_s: float, replicas: int, seed: int = 0,
                  clips=None):
    """The episodes of a protocol: clip names, start frames, the clip of every episode and its length in steps.
    ``clips`` (indices into the library) restricts the table to those clips; ``None`` takes every clip."""
    ends = np.load(os.path.join(motion_dir, "motion_ends.npy")).astype(np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    names_path = os.path.join(motion_dir, "motion_names.json")
    names = json.load(open(names_path)) if os.path.exists(names_path) else [f"clip_{i}" for i in range(len(ends))]
    chosen = np.arange(len(ends)) if clips is None else np.asarray(sorted(int(c) for c in clips), dtype=np.int64)
    # An episode reset onto frame f is rewarded against frames f+1 ... (clip end - 1): at most end - f - 1 steps.
    if protocol == "full":
        start_frames, clip_of = starts[chosen], chosen
        horizon = (ends - starts - 1)[chosen]
    elif protocol == "random":
        rng = np.random.default_rng(seed)
        seg = int(round(segment_s / task.CONTROL_DT))
        sf, co = [], []
        for c in chosen:
            s, e = starts[c], ends[c]
            latest = max(int(s), int(e) - 1 - seg)  # the last start frame that leaves a whole segment
            for f in rng.integers(int(s), latest + 1, size=replicas):
                sf.append(int(f))
                co.append(c)
        start_frames, clip_of = np.asarray(sf, dtype=np.int64), np.asarray(co, dtype=np.int64)
        return names, start_frames, clip_of, ends[clip_of] - start_frames - 1
    else:
        seg = int(round(segment_s / task.CONTROL_DT))
        stride = int(round(stride_s / task.CONTROL_DT))
        sf, co = [], []
        for c in chosen:
            s, e = starts[c], ends[c]
            for f in range(int(s), max(int(s) + 1, int(e) - 1 - seg), stride):
                sf.append(f)
                co.append(c)
        start_frames, clip_of = np.asarray(sf, dtype=np.int64), np.asarray(co, dtype=np.int64)
        horizon = np.minimum(seg, ends[clip_of] - start_frames - 1)
    if replicas > 1:
        start_frames, clip_of, horizon = (np.tile(x, replicas) for x in (start_frames, clip_of, horizon))
    return names, start_frames, clip_of, horizon


@torch.inference_mode()
def evaluate_many(policies, motion_dir: str, device: str, protocol: str, perturbed: bool, seed: int,
                  segment_s: float, stride_s: float, replicas: int, push_scale: float, clips=None) -> list[dict]:
    """Evaluate several policies in one simulation: every policy gets its own copy of the episode set.

    The result of a policy in the nominal simulation does not depend on which other policies run beside it. Under
    perturbation every copy draws its own randomization, noise and pushes.
    """
    from mjlab.rl import RslRlVecEnvWrapper

    names, start_frames, clip_of, horizon = episode_table(motion_dir, protocol, segment_s, stride_s, replicas, seed,
                                                          clips)
    m, groups = len(start_frames), len(policies)
    n = m * groups
    torch.manual_seed(seed)
    base = build_env(motion_dir, n, device, perturbed, seed, push_scale)
    command = base.command_manager.get_term("motion")
    start_t = torch.as_tensor(np.tile(start_frames, groups), device=device)
    command._uniform_sampling = lambda env_ids: start_t[env_ids]  # fixed starts, also after an automatic reset
    env = RslRlVecEnvWrapper(base)
    env.reset()
    # After a reset onto frame f the command frame is f + 1: the frame the first step is rewarded against.
    if not torch.equal(command.time_steps, start_t + 1):
        raise RuntimeError("the environments are not at their start frames")

    step_max = task.max_step_reward(base.cfg)
    generator = torch.Generator(device=device).manual_seed(seed)
    inputs = task.PolicyInputs(env, noisy=perturbed, generator=generator)
    args = inputs.reset(env.get_observations())
    horizon_t = torch.as_tensor(np.tile(horizon, groups), device=device)
    ret = torch.zeros(n, device=device)
    steps = torch.zeros(n, dtype=torch.long, device=device)
    mpkpe = torch.zeros(n, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    success = torch.zeros(n, dtype=torch.bool, device=device)
    nonfinite = torch.zeros(n, dtype=torch.bool, device=device)
    t0 = time.time()
    for _ in range(int(horizon.max())):
        action = torch.cat(
            [policy(*[a[g * m:(g + 1) * m] for a in args]) for g, policy in enumerate(policies)], dim=0)
        bad = ~torch.isfinite(action).all(dim=-1)
        nonfinite |= bad & ~done
        action = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0).clamp(-100.0, 100.0)
        ref_pos = command.body_pos_w.clone()
        obs, rew, dones, _ = env.step(action)
        active = ~done
        ret += torch.where(active, rew, 0.0)
        steps += active
        scored = active & ~dones.bool()  # rows that reset in this step already hold the next episode's state
        mpkpe += torch.where(scored, torch.norm(ref_pos - command.robot_body_pos_w, dim=-1).mean(-1), 0.0)
        terminated = base.termination_manager.terminated
        newly = active & (dones.bool() | (steps >= horizon_t))
        success |= newly & ~terminated
        done |= newly
        args = inputs.step(obs, dones)
        if bool(done.all()):
            break
    wall = time.time() - t0
    env.close()

    # A non-finite action ends the episode's credit: such an episode counts as failed with zero return.
    ret = torch.where(nonfinite, 0.0, ret)
    success &= ~nonfinite
    norm_ret_all = (ret / (step_max * horizon_t)).cpu().numpy()
    survival_all = (steps.float() / horizon_t).cpu().numpy()
    succ_all = success.cpu().numpy()
    err_all = (mpkpe / steps.clamp(min=1).float()).cpu().numpy()
    nonfinite_all = nonfinite.cpu().numpy()
    results = []
    for g in range(groups):
        part = slice(g * m, (g + 1) * m)
        norm_ret, survival, succ, err = norm_ret_all[part], survival_all[part], succ_all[part], err_all[part]
        per_clip = {}
        order = np.argsort(clip_of, kind="stable")  # the episodes of one clip next to each other
        bounds = np.flatnonzero(np.diff(clip_of[order])) + 1
        for rows in np.split(order, bounds):
            per_clip[names[int(clip_of[rows[0]])]] = {
                "normalized_return": float(norm_ret[rows].mean()), "success": float(succ[rows].mean()),
                "survival": float(survival[rows].mean()), "mpkpe_m": float(err[rows].mean()),
                "episodes": int(len(rows)),
            }
        clips = list(per_clip.values())
        results.append({
            "protocol": protocol, "perturbed": bool(perturbed), "episodes": int(m), "clips": len(clips),
            "normalized_return": float(np.mean([v["normalized_return"] for v in clips])),
            "success_rate": float(np.mean([v["success"] for v in clips])),
            "survival": float(np.mean([v["survival"] for v in clips])),
            "mpkpe_m": float(np.mean([v["mpkpe_m"] for v in clips])),
            "failed_episodes": int((~succ).sum()), "nonfinite_episodes": int(nonfinite_all[part].sum()),
            "eval_wall_s": round(wall, 1), "per_clip": per_clip,
        })
    return results


def evaluate(policy, motion_dir: str, device: str, protocol: str, perturbed: bool, seed: int,
             segment_s: float, stride_s: float, replicas: int, push_scale: float, clips=None) -> dict:
    """Evaluate one policy (see ``evaluate_many``)."""
    return evaluate_many([policy], motion_dir, device, protocol, perturbed, seed, segment_s, stride_s, replicas,
                         push_scale, clips)[0]


def load_policy(path: str, device: str):
    """The archive and the number of floating-point values it holds (parameters and buffers, shared ones once)."""
    archive = torch.jit.load(path, map_location=device).eval()
    floats = 0
    seen: set[tuple[int, int]] = set()
    for tensor in list(archive.parameters()) + list(archive.buffers()):
        key = (tensor.data_ptr(), tensor.numel())
        if tensor.is_floating_point() and key not in seen:
            seen.add(key)
            floats += tensor.numel()
    return archive, int(floats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", help="TorchScript archive")
    ap.add_argument("--zero", action="store_true", help="evaluate the zero action instead of a policy")
    ap.add_argument("--motion-dir", default=os.environ.get("TRACK_MOTION_DIR", task.DEFAULT_MOTION_DIR))
    ap.add_argument("--protocol", choices=["full", "segments", "random"], required=True)
    ap.add_argument("--perturbed", type=int, default=0)
    ap.add_argument("--segment-s", type=float, default=10.0)
    ap.add_argument("--stride-s", type=float, default=10.0)
    ap.add_argument("--replicas", type=int, default=1)
    ap.add_argument("--push-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clips", type=int, default=0,
                    help="evaluate this many clips of the library, drawn from --seed (default: every clip; a large "
                         "library needs this: every episode is one simulated robot)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", help="write the full result as JSON")
    a = ap.parse_args()

    from mjlab.utils.torch import configure_torch_backends

    configure_torch_backends()
    floats = 0
    if a.zero:
        def policy(sensor, *rest):
            return torch.zeros(sensor.shape[0], task.ACTION_DIM, device=sensor.device)
    else:
        policy, floats = load_policy(a.policy, a.device)
    clips = None
    if a.clips > 0:
        total = len(np.load(os.path.join(a.motion_dir, "motion_ends.npy")))
        if a.clips < total:
            clips = np.random.default_rng(a.seed).choice(total, size=a.clips, replace=False)
    out = evaluate(policy, a.motion_dir, a.device, a.protocol, bool(a.perturbed), a.seed,
                   a.segment_s, a.stride_s, a.replicas, a.push_scale, clips)
    out["policy_floats"] = floats
    brief = {k: v for k, v in out.items() if k != "per_clip"}
    print("MEASURED " + json.dumps(brief), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
