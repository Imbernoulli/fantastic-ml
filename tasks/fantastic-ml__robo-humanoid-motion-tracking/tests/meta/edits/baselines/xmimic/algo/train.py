"""XMimic (Bohlinger and Peters, arXiv:2611.20452): BlinkMimic's world-model motion tracker (PRESET[main]) rebuilt in
JAX. One policy for the whole motion library, trained by backpropagation through imagined rollouts of a learned world
model: every iteration collects about 2.5 simulator steps of 4096 worlds, fits the world model 5 times, updates the
policy by backpropagating through 32 imagined steps and fits the critic, with BlinkMimic's resets (return-based bins,
recent failures, evaluation-guided probe sweeps of the averaged policy), Muon, the policy average and the
learning-rate decay. Everything of an iteration, the simulator included, is one JAX program; ``log_every`` iterations
run as one compiled program (the one-GPU layout, the fast learner).

Here the simulator is the task's reference simulation (algo.physics: mjlab's scene and the installed MuJoCo Warp,
called from JAX), with the reference environment's randomization and resets. Compilation is inside the training
clock. The averaged policy is handed over as a torch module of the eight policy inputs (algo.deploy) every
``ckpt_every`` iterations, once at the start, and right before each mark.
"""

from __future__ import annotations

import concurrent.futures
import faulthandler
import os
import sys
import threading
import time

SUBMIT_LEAD_S = 2.0  # the hand-over for a mark is made about this long before it


STALL_S = 900.0  # set-up, compilation and the first program normally take 1.5-3 min


def _runtime_env() -> None:
    """XLA and JAX settings; they must be in place before JAX starts. No preallocation (the simulator and torch share
    the GPU), cuBLAS for every GEMM (Triton GEMM fusions are slower for these sizes on Hopper), Python tracebacks left
    out of the compiled programs' metadata, and no autotuning: the compiler takes cuBLAS's heuristic choice instead of
    timing candidate kernels on the GPU, so compilation runs no GPU work (two programs compile at once)."""
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_gpu_enable_triton_gemm" not in flags:
        flags = flags + " --xla_gpu_enable_triton_gemm=false"
    if "xla_gpu_autotune_level" not in flags:
        flags = flags + " --xla_gpu_autotune_level=0"
    os.environ["XLA_FLAGS"] = flags.strip()
    os.environ.setdefault("JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS", "false")


def _compile_all(jobs):
    """Run compile jobs in parallel threads (XLA's backend compilation releases the GIL)."""
    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
        return [f.result() for f in [pool.submit(job) for job in jobs]]


def _stall_report(done: threading.Event, timeout_s: float) -> None:
    """If the first program has not returned ``timeout_s`` seconds after the start, print the state of every thread
    (CPU time, kernel wait channel) and their Python stacks. A program stuck on the device cannot be cancelled from
    the process; this only records where it stopped."""

    def run():
        if done.wait(timeout_s):
            return

        def cpu():
            out = {}
            for tid in os.listdir("/proc/self/task"):
                try:
                    st = open(f"/proc/self/task/{tid}/stat").read()
                    f = st[st.rindex(")") + 2 :].split()
                    wchan = open(f"/proc/self/task/{tid}/wchan").read().strip()
                    out[tid] = ((int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK"), f[0], wchan)
                except (OSError, ValueError):
                    pass
            return out

        a = cpu()
        time.sleep(3.0)
        b = cpu()
        busy = sorted(((v[0] - a.get(t, v)[0], t, v[1], v[2]) for t, v in b.items()), reverse=True)[:4]
        print(f"STARTUP_STALL the first program has not returned after {timeout_s:.0f} s; {len(b)} threads; busiest: "
              + ", ".join(f"tid {t} cpu_3s {d:.2f} state {s} wchan {w}" for d, t, s, w in busy), flush=True)
        faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
        sys.stdout.flush()

    threading.Thread(target=run, name="startup-stall-report", daemon=True).start()


def train(ctx, cfg=None):
    _runtime_env()
    import jax
    import numpy as np

    from . import fast_nets  # noqa: F401  (imported before the trainer, as upstream)
    from .config import Config
    from .deploy import DeployedPolicy
    from .fast import FastXMimic
    from .physics import Physics
    from .reference import reference_meta

    t_start = ctx.elapsed()
    first_done = threading.Event()
    _stall_report(first_done, STALL_S)
    cfg = cfg or Config()
    meta = reference_meta()
    library = ctx.load_library()
    xm = FastXMimic(cfg, meta, lambda n: Physics(meta, n, ctx.device), library)
    widths = lambda s: [int(x) for x in s.split(",")]  # noqa: E731
    deployed = DeployedPolicy(xm.obs_dim, xm.goal_dim, xm.J, cfg.hist, cfg.goal_frames,
                              [xm.goal_dim, *widths(cfg.enc_hidden), 32], [32 + xm.obs_dim * cfg.hist, *widths(cfg.dec_hidden), xm.J],
                              xm.ref).to(ctx.device)  # fmt: skip
    consts, carry = xm.init(jax.random.PRNGKey(ctx.seed))
    leaves, tdef = jax.tree.flatten(carry["avg"])
    spec = [(x.shape, int(np.prod(x.shape))) for x in leaves]

    def hand_over(avg_flat) -> None:
        v = np.asarray(jax.device_get(avg_flat))
        out, i = [], 0
        for shape, n in spec:
            out.append(v[i : i + n].reshape(shape))
            i += n
        deployed.load(jax.tree.unflatten(tdef, out))
        ctx.submit(deployed)

    deployed.load(jax.device_get(carry["avg"]))
    ctx.submit(deployed)  # the initial policy, so that every mark holds one even if compilation outlasts it
    t_setup = ctx.elapsed()
    print(f"setup {t_setup - t_start:.1f} s | motion {xm.motion.num_frames} frames, {xm.motion.num_bins} bins, "
          f"{xm.P} probe worlds | goal {xm.goal_dim} critic_in {xm.critic_in} wm_in {xm.wm_in} | {jax.devices()}", flush=True)

    # compile both programs side by side (inside the clock)
    warm, chunk = xm.make_warmup(cfg.warmup_steps), xm.make_chunk(cfg.log_every)
    carry_aval = jax.eval_shape(warm, consts, carry)[0]
    lowered = (warm.lower(consts, carry), chunk.lower(consts, carry_aval))
    warm, chunk = _compile_all([lambda lw=lw: lw.compile() for lw in lowered])
    t_comp = ctx.elapsed()
    carry, _ = warm(consts, carry)
    jax.block_until_ready(carry)
    t_warm = ctx.elapsed()
    ctx.log(phase="setup", setup_s=t_setup - t_start, compile_s=t_comp - t_setup, warmup_s=t_warm - t_comp)

    it, times, decay_at = 0, [], -1
    handed = None  # the mark already served
    while True:
        mark = ctx.next_mark()
        if mark is None:
            break
        typical = sorted(times[-5:])[len(times[-5:]) // 2] if times else None
        if handed != mark and typical is not None and mark - ctx.elapsed() < SUBMIT_LEAD_S + typical:
            # one more program would end later than SUBMIT_LEAD_S before the mark: hand over now
            if it > 0:
                hand_over(avg_flat)
            handed = mark
            if mark >= ctx.marks[-1]:
                break
            continue
        t0 = time.monotonic()
        carry, st, avg_flat = chunk(consts, carry)
        st = jax.device_get(st)
        times.append(time.monotonic() - t0)
        it += cfg.log_every
        first_done.set()
        nd =float(st["n_done"].sum())
        da = int(st["decay_at"].max())
        if decay_at < 0 <= da:
            decay_at = da
        ctx.log(iteration=it, sim_steps=float(st["sim_steps"][-1]), wm=float(st["wm"].mean()), wm_e8=float(st["wm8"].mean()),
                pi=float(st["pi"].mean()), v=float(st["v"].mean()), imag_rew=float(st["ir"].mean()),
                pi_gradnorm=float(st["gn"].mean()), imag_survival=float(st["surv"].mean()),
                sim_rew=float(st["r"].sum() / max(st["n_coll"].sum(), 1)),
                ep_len=float(st["ep_len_sum"].sum()) / max(nd, 1),
                ep_ret_norm=float(st["ep_ret_norm_sum"].sum()) / nd if nd > 0 else float("nan"),
                term_frac=float(st["term_sum"].sum()) / max(nd, 1), it_per_s=cfg.log_every / times[-1],
                pi_lr=float(st["pi_lr"][-1]), decay_at=decay_at, nonfinite=int(st["nonfinite"][-1]),
                probe_fails=int(st["ep_n_fail"][-1]) if "ep_n_fail" in st else -1)  # fmt: skip
        if it % cfg.ckpt_every == 0:
            hand_over(avg_flat)
    return None
