"""FIXED estimator of the model's empirical model statistics (EMS). Not editable.

Run by the setting's script in a trusted process (it never imports submission
code), before sampling and only when the submission's `sample` declares an
`ems` parameter. Its output file is handed to `sample(..., ems=...)` read-only.

The statistics are those of DPM-Solver-v3 (Zheng, Lu, Chen, Zhu, NeurIPS 2023,
arXiv:2310.13268, Sec. 3.4 and App. C.1.1), estimated exactly as the official
estimator does (thu-ml/DPM-Solver-v3 @ b615d707, compute_EMS_scoresde.py:
`compute_l`, `compute_l_d`, `compute_f`, `compute_sb`), with the noise schedule
of these checkpoints (alpha_t = 1, sigma_t = t, lambda = -log t):

* datapoints x_0: K samples of the MODEL itself, drawn with a 200-step
  DPM-Solver++(3M) (the paper's definition, x_lambda ~ p^theta_lambda, Sec. 3.4);
  no dataset image is read. Seeds come from a range disjoint from the scored
  images and from the fitting phase's;
* N + 1 timesteps uniform in logSNR between sigma_max and sigma_min;
* at each timestep, fresh noise per datapoint: x = x_0 + t z;
* l   = E[ sigma (d eps/d x . v) * v ], v Rademacher (Hutchinson diagonal of the
        noise-prediction Jacobian, forward-mode JVP);
* l_d = d l / d lambda, central differences smoothed over a +-5 window;
* f   = (sigma eps - l x) / alpha, f_d = its total derivative along the ODE in
        lambda, s = Cov(f, f_d) / Var(f), b = E[f_d] - s E[f] (per dimension).

Output (np.savez): lambdas [N+1] (float64, from lambda_T = -log sigma_max to
lambda_0 = -log sigma_min), and float32 arrays [N+1, C, H, W]: l, l_d, s, b,
f, f_d, f_f, f_f_d (the per-dimension moments s and b are built from), plus
eps_mean / eps_sq (first and second moments of the noise prediction).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD

sys.path.insert(0, str(Path(__file__).resolve().parent))
import taskrt_solverun as drv  # noqa: E402  (FIXED driver: checkpoint loading, per-seed latents/labels)
from taskrt_core import StackedRandomGenerator  # noqa: E402

# Seed range for the EMS datapoints: disjoint from the scored images' seeds and from the fitting phase's.
EMS_SEED_BASE = 3_000_000_000
# (timesteps N, datapoints K, batch) per model kind: N = 120, K = 1024, the paper's
# Latent-Diffusion LSUN-Bedroom configuration (App. D.3), for every model. The paper's EDM
# runs used (1200, 1024) below 10 NFE and (120, 4096) above; at run time those cost
# 1.5-2.5 GPU-h per setting, 4-10x this one.
CONFIG = {"pixel": (120, 1024, 256), "latent": (120, 1024, 64)}
TEACHER_STEPS = 200
# The text-to-image flow transformer (classifier-free guided): the paper's Stable-Diffusion
# configuration (arXiv:2310.13268 App. D.5): N = 250 logSNR points, K = 1024 datapoints that
# are the guided model's own samples (200-step DPM-Solver++, each with its own prompt from the
# fitting prompt set). With fewer statistics points two steps can snap to the same index (a
# singular linear system); the paper's configuration is costly and is paid only by a solver
# that declares `ems`.
FLOW_CONFIG = (250, 1024, 16)
FLOW_TEACHER_STEPS = 200
# The guided text-to-image latent U-Net (Stable Diffusion): the same Stable-Diffusion configuration
# of the paper (App. D.5: N = 250, K = 1024 guided samples of the model, each with its own prompt
# from the fitting prompt set, 200-step DPM-Solver++ datapoints).
TEXT_UNET_CONFIG = (250, 1024, 16)


def model_samples(model, k, batch, device):
    """K samples of the model: 200-step DPM-Solver++(3M), uniform logSNR (the toolbox's own sampler)."""
    import solvers as _toolbox
    import solver_utils as _su
    net = model.net
    latent = model.decoder is not None
    saved = (_toolbox.dynamic_thresholding_fn, _su.dynamic_thresholding_fn)
    if latent:   # x0 thresholding presumes pixel data in [-1, 1]
        _toolbox.dynamic_thresholding_fn = _su.dynamic_thresholding_fn = lambda x0: x0
    xs, labs = [], []
    try:
        for start in range(0, k, batch):
            seeds = list(range(EMS_SEED_BASE + start, EMS_SEED_BASE + min(start + batch, k)))
            lat, lab = drv.draw(StackedRandomGenerator(device, seeds), net, len(seeds), device, seeds=seeds)
            with torch.no_grad():
                x0 = _toolbox.dpm_pp_sampler(
                    lambda x, t, class_labels=None, **kw: net(x.to(torch.float32), t, class_labels=lab),
                    lat, num_steps=(FLOW_TEACHER_STEPS if drv.is_text(net) else TEACHER_STEPS) + 1, sigma_min=model.sigma_min, sigma_max=model.sigma_max,
                    schedule_type="logsnr", afs=False, denoise_to_zero=False, max_order=3,
                    predict_x0=True, lower_order_final=True)
            xs.append(x0.to(torch.float32))
            labs.append(lab)
    finally:
        _toolbox.dynamic_thresholding_fn, _su.dynamic_thresholding_fn = saved
    return xs, labs


_MODE = {"fwd": True}


def forward_ad_ready(net):
    """Let forward-mode AD through the networks without changing what they compute.

    The EDM U-Nets route attention weights through `AttentionOp`, an autograd.Function
    with a hand-written backward and no forward-mode rule (the reason the paper fell back
    to double-backward JVPs for EDM); the LDM U-Net wraps blocks in activation
    checkpoints. For this inference-only process both are replaced by their plain forward
    computation (identical values): softmax(q^T k / sqrt(c)) in float32, and a direct call.
    """
    import sys as _sys
    seen = set()
    for m in net.modules():
        mod = _sys.modules.get(type(m).__module__)
        if mod is None or id(mod) in seen:
            continue
        seen.add(id(mod))
        if hasattr(mod, "AttentionOp"):
            class _PlainAttentionOp:
                @staticmethod
                def apply(q, k):
                    return torch.einsum("ncq,nck->nqk", q.to(torch.float32),
                                        (k / np.sqrt(k.shape[1])).to(torch.float32)).softmax(dim=2).to(q.dtype)
            mod.AttentionOp = _PlainAttentionOp
        if hasattr(mod, "checkpoint") and "ldm" in getattr(mod, "__name__", ""):
            mod.checkpoint = lambda func, inputs, params, flag: func(*inputs)
    for m in net.modules():
        if type(m).__name__ == "AttentionBlock" and hasattr(m, "_forward"):
            m.forward = m._forward
    # The text-to-image models' attention goes through scaled_dot_product_attention, whose fused
    # kernels have no forward-mode rule; this process uses the math kernel (same values).
    if drv.is_text(net):
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(False)
        except AttributeError:
            pass
    # group_norm's forward-mode rule views its tangent and fails on a non-contiguous one
    # (e.g. after an upsampling resample); feed it contiguous memory (identical values).
    if not getattr(torch.nn.functional.group_norm, "_taskrt_contig", False):
        _gn = torch.nn.functional.group_norm

        def _group_norm(input, *a, **k):
            return _gn(input.contiguous(), *a, **k)
        _group_norm._taskrt_contig = True
        torch.nn.functional.group_norm = _group_norm


def jvp(fn, primals, tangents):
    """Forward-mode JVP (the official estimator's torch.autograd.forward_ad). The EDM networks
    contain a custom autograd.Function without a forward-mode rule; there the paper's own EDM
    route is used, torch.autograd.functional.jvp (double-backward trick, App. D.2)."""
    if _MODE["fwd"]:
        try:
            with fwAD.dual_level():
                out = fn(*[fwAD.make_dual(p.contiguous(), t.contiguous()) for p, t in zip(primals, tangents)])
                return fwAD.unpack_dual(out)
        except NotImplementedError:
            _MODE["fwd"] = False
    with torch.enable_grad():
        out, tan = torch.autograd.functional.jvp(fn, tuple(primals), tuple(tangents))
    return out.detach(), tan.detach()


def _fp32_kw(net):
    """EDM's fp16 networks (the ADM ImageNet model) take force_fp32: the statistics are
    estimated in full precision (an fp16 forward-mode JVP overflows); sampling keeps the
    released precision."""
    import inspect
    try:
        return {"force_fp32": True} if "force_fp32" in inspect.signature(net.forward).parameters else {}
    except (TypeError, ValueError):
        return {}


def eps_fn(net, x, t, lab):
    """Noise prediction eps(x, t) = (x - D(x; t)) / t for the EDM convention (alpha = 1)."""
    tt = t.expand(x.shape[0]) if t.dim() == 0 else t
    d = net(x, tt, class_labels=lab, **_fp32_kw(net)).to(torch.float32)
    return (x - d) / tt.reshape(-1, 1, 1, 1)


def estimate(model, device, n_steps, k, batch, log=print):
    net = model.net
    lam_T, lam_0 = -np.log(model.sigma_max), -np.log(model.sigma_min)
    lambdas = np.linspace(lam_T, lam_0, n_steps + 1)
    t0 = time.time()
    xs, labs = model_samples(model, k, batch, device)
    log(f"EMS: {k} model samples in {time.time() - t0:.0f}s")
    gen = torch.Generator(device=device)
    nb = len(xs)
    shape = xs[0].shape[1:]
    l_lst = np.zeros((n_steps + 1,) + tuple(shape))
    with torch.no_grad():
        for j, lam in enumerate(lambdas):                                     # compute_l
            t = torch.tensor(float(np.exp(-lam)), device=device, dtype=torch.float32)
            gen.manual_seed(1_000_003 * (j + 1))
            acc = torch.zeros(shape, dtype=torch.float64, device=device)
            for x0, lab in zip(xs, labs):
                v = torch.randint(0, 2, x0.shape, device=device, generator=gen).to(torch.float32) * 2.0 - 1
                z = torch.randn(x0.shape, device=device, generator=gen)
                x = x0 + t * z
                _, jv = jvp(lambda xx: eps_fn(net, xx, t, lab), (x,), (v,))
                acc += (t * jv * v).to(torch.float64).sum(0)
            l_lst[j] = (acc / k).cpu().numpy()
    log(f"EMS: l done at {time.time() - t0:.0f}s")
    # compute_l_d (official: central differences in lambda, then a +-5 smoothing window)
    gap = (lam_0 - lam_T) / n_steps
    l_d = np.empty_like(l_lst)
    for i in range(n_steps + 1):
        if i == 0:
            l_d[i] = (l_lst[1] - l_lst[0]) / gap
        elif i == n_steps:
            l_d[i] = (l_lst[i] - l_lst[i - 1]) / gap
        else:
            l_d[i] = (l_lst[i + 1] - l_lst[i - 1]) / (2 * gap)
    w, L = 5, n_steps + 1
    l_d_s = np.empty_like(l_d)
    for i in range(L):
        if i < w:
            l_d_s[i] = np.sum(l_d[: i + w + 1], axis=0) / (i + w + 1)
        elif i >= L - w:
            l_d_s[i] = np.sum(l_d[i - w: L], axis=0) / (L - i + w)
        else:
            l_d_s[i] = np.sum(l_d[i - w: i + w + 1], axis=0) / (2 * w + 1)
    mom = {key: np.zeros_like(l_lst) for key in ("f", "f_d", "f_f", "f_f_d", "eps_mean", "eps_sq")}
    with torch.no_grad():
        for j, lam in enumerate(lambdas):                                     # compute_f
            t = torch.tensor(float(np.exp(-lam)), device=device, dtype=torch.float32)
            gen.manual_seed(2_000_003 * (j + 1))
            l = torch.as_tensor(l_lst[j], dtype=torch.float32, device=device)
            ld = torch.as_tensor(l_d_s[j], dtype=torch.float32, device=device)
            acc = {key: torch.zeros(shape, dtype=torch.float64, device=device) for key in mom}
            for x0, lab in zip(xs, labs):
                z = torch.randn(x0.shape, device=device, generator=gen)
                x = x0 + t * z
                noise = eps_fn(net, x, t, lab)
                # total derivative along the ODE in lambda: dt/dlambda = -t, dx/dlambda = -sigma eps
                tv = t.expand(x.shape[0])
                _, eps_d = jvp(lambda xx, tt: eps_fn(net, xx, tt, lab), (x, tv), (-t * noise, -tv))
                a = t * noise - l * x                                          # alpha = 1
                b = t * ((l - 1) * noise + eps_d) - ld * x                     # exp(-lambda) = t
                for key, val in (("f", a), ("f_d", b), ("f_f", a * a), ("f_f_d", a * b),
                                 ("eps_mean", noise), ("eps_sq", noise * noise)):
                    acc[key] += val.to(torch.float64).sum(0)
            for key in mom:
                mom[key][j] = (acc[key] / k).cpu().numpy()
    log(f"EMS: f done at {time.time() - t0:.0f}s")
    f, f_d, f_f, f_f_d = mom["f"], mom["f_d"], mom["f_f"], mom["f_f_d"]
    s = (f_f_d - f * f_d) / (f_f - f * f)                                     # compute_sb
    b = f_d - s * f
    out = dict(lambdas=lambdas.astype(np.float64), l=l_lst, l_d=l_d_s, s=s, b=b, **mom)
    return {key: (v if key == "lambdas" else v.astype(np.float32)) for key, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(drv.MODEL_FILES))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--k", type=int, default=None, help="datapoints (smoke checks only)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    model = drv.load_net(args.model, device)
    forward_ad_ready(model.net)
    if drv.is_flow(model.net):
        n_steps, k, batch = FLOW_CONFIG
    elif drv.is_text(model.net):
        n_steps, k, batch = TEXT_UNET_CONFIG
    else:
        n_steps, k, batch = CONFIG["latent" if model.decoder is not None else "pixel"]
    if args.k is not None:
        k = int(args.k)
    stats = estimate(model, device, n_steps, k, min(batch, k), log=lambda m: print(m, flush=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as fh:
        np.savez(fh, **stats)
    print(f"DONE: EMS N={n_steps} K={k} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
