"""DyWeight baseline: dynamic gradient weighting, distilled per checkpoint.

Zhao, Lei, Yuan, Yang, Song, Wang, Zhu, Zhang, "DyWeight: Dynamic Gradient
Weighting for Few-Step Diffusion Sampling", arXiv:2603.11607 (2026); official
code Westlake-AGI-Lab/DyWeight @ 620534e3.

A multistep solver whose history weights are learned per step and NOT
constrained to sum to one: step i moves x by (t_{i+1} - t_i) * sum_j w_ij d_j
over the last three derivatives, and the next step starts at the implicitly
rescaled time t_i + (sum_j w_ij)(t_{i+1} - t_i). A learned scale s_i
multiplies the time at which each derivative is queried. The first step is
the analytical first step (AFS), so N = nfe + 2 levels cost exactly nfe
evaluations.

Ported from:
* sampling -- solvers.py:36-123 (`dyweight_sampler`) and :20-33
  (`_apply_t_scale`), base schedule EDM polynomial rho = 7;
* predictor -- training/networks.py (`DyWeight_predictor`: hybrid_weights
  (N-1)x(N-1) masked to a window of max_history_steps = 3, iPNDM
  Adams-Bashforth initialisation, t_scale (N-2) initialised to ones);
* teacher -- solvers.py:228-296 (`ipndm_sampler`, max_order = 4, 35 levels,
  polynomial rho = 7, denoise_to_zero) via training/loss.py
  (`get_final_teacher_output`);
* training -- training/training_loop.py: fresh latents every step, batch 16,
  10 kimg (625 steps), Adam(betas 0.9/0.999, eps 1e-8), linear warm-up from
  0.1x over the first 10% of steps then cosine to 0.01x, gradient-norm clip
  1.0, end-point loss = MSE of Inception-v3 features of the images mapped by
  ((x + 1) * 127.5).clamp(0, 255) (training/loss.py:146-153);
* per-dataset settings from run.sh: CIFAR-10 lr 3e-2, FFHQ-64 1e-2,
  ImageNet-64 5e-3 (polynomial rho = 7, batch 16); LSUN-Bedroom LDM lr 1e-2,
  batch 4, `discrete` schedule rho = 1, unconditional guidance, the Inception
  loss taken on the decoded images (training/loss.py:141-150); all with
  --afs=True --max_history_steps=3 --teacher_steps=35 --loss_type=inception.

Provenance -- deviation: run.sh lists the per-dataset learning rate for its
3-evaluation configuration; the paper says the rate is lowered for more steps
(App. D.2, "1e-3 to 5e-2 depending on the student step count") without giving
the values, so the run.sh rate is used at every budget. Notes: run.sh trains on two
GPUs with a random seed; here the 16 images of a step are drawn on one GPU
from the fitting phase's fixed seed range, so a refit is reproducible. The
released predictors were used only to check this port (same weights and
latents -> same samples as the official sampler). The fitted parameters are
(N-1)^2 + (N-2) numbers: 19 at nfe 3, 29 at nfe 4, 131 at nfe 10.

Text-to-image flow model (FLUX.2 [klein] base): DyWeight's own flow-model recipe
(dyweight_flux/train_example.yaml, train_flux.py, models/flux/dyweight.py and
dyweight_pipeline_flux.py, written for FLUX.1-dev): the solver works on the
velocity in flow time on the model's pipeline schedule, K = nfe student steps (no
AFS: "AFS is not used on SD-v1.5 or Flux", Sec. 4.1), weights over a window of 2
(dyweight_window 2) initialised to Euler, query-time scales 0.5 + sigmoid(phi)
(phi = 0 -> 1), latent MSE loss, AdamW(lr 1e-3, weight decay 5e-2), cosine
schedule without warm-up, no gradient clipping (train_flux.py never applies its
max_grad_norm), 312 updates (its 5k prompts at 16 per update). Deviations:
(1) teacher: the recipe's 28-step Euler is converged on the guidance-distilled
FLUX.1-dev but not on this undistilled guided model, so the teacher is DyWeight's own pixel-model teacher, 35-level
iPNDM(4), run on the velocity in flow time on the pipeline schedule (the paper
reports the student stable across teachers, Tab. 5); (2) a query time is clamped
to the harness's noise range (flow time <= 0.999), where FLUX.1 would extrapolate
past s = 1 when a learned scale exceeds 1 on the first step. The recipe's 16
prompts per update (train_example.yaml) are kept: 312 updates of 16 prompts from
the fitting pool, as 8 accumulated micro-batches of 2 (the same mean gradient;
the 4B model's backward through the rollout does not fit 16 at once).

Shared loss on the latent models (SpanLift arXiv:2606.08672 Sec. 4: "we use the identical loss (16) for
DyWeight" in its latent flow-matching experiments): on the text-to-image flow model (FLUX) and on
LSUN-Bedroom the end-point loss is SpanLift's Eq. 16, 0.1 ||z - z*||^2 + ||f_DINO(D(z)) -
f_DINO(D(z*))||^2 with DINOv2-B (facebook/dinov2-base, baked), the same function the spanlift arm
trains with, instead of DyWeight's own latent MSE (FLUX recipe) / Inception loss on decoded images
(LSUN run.sh A.4). The pixel models keep DyWeight's Inception loss (SpanLift does the same for pixel
models). Text-to-image latent U-Net (Stable Diffusion v1.5, guided at 7.5): DyWeight's own MS-COCO
recipe, run.sh A.5 (--sampler_tea=ipndm --num_steps=N --afs=False --max_history_steps=2, `discrete`
schedule rho 1, --max_order=2 --teacher_steps=35, warm-up 0.1 + cosine to 0.01x, lr 5e-4, batch 2,
total_kimg 5 = 2,500 updates), so N = nfe + 1 levels, window 2, t_scale on every step. Loss: DyWeight's
own run.sh A.5 latent l2 (the plain latent MSE between the student latent and the 35-level iPNDM(2)
teacher latent; paper p. 17 "minimize the standard MSE (l2) loss for Stable Diffusion v1.5"), NOT the
shared Eq. 16. The Eq. 16 shared loss (section above) stays on the FLUX flow model and on LSUN-Bedroom;
SpanLift keeps Eq. 16 on every latent model. Teacher, data and budget are run.sh A.5 unchanged.
(HorizonWind2004 approved re-running DyWeight's two Stable Diffusion cells on its own latent-MSE loss
issuecomment-6814333577.)


"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''import solver_utils as _su  # vendored toolbox: get_schedule (identical to DyWeight's)

_DW_HIST = 3               # max_history_steps


def _dw_mask(n_rows, device, hist=_DW_HIST):
    mask = torch.zeros(n_rows, n_rows, device=device)
    for i in range(n_rows):
        mask[i, max(0, i - (hist - 1)):i + 1] = 1.0
    return mask


def _dw_init(n_rows, device, hist=_DW_HIST):
    """DyWeight_predictor._initialize_parameters, init_mode='ipndm'."""
    w = torch.zeros(n_rows, n_rows)
    ab = {1: [1.0], 2: [3.0 / 2.0, -1.0 / 2.0], 3: [23.0 / 12.0, -16.0 / 12.0, 5.0 / 12.0]}
    for i in range(n_rows):
        avail = min(i + 1, hist)
        for j, c in enumerate(ab[avail]):
            w[i, i - j] = c
    return w.to(device) * _dw_mask(n_rows, device, hist)


def _dw_cfg(nfe, info):
    """Per-model recipe (run.sh): AFS / history window / levels / lr / batch / images / teacher order."""
    if info["latent"] and info.get("conditioning") == "text":     # run.sh A.5 (text-conditioned latent)
        return dict(afs=False, hist=2, n=nfe + 1, lr=5e-4, batch=2, total=5000, tea_order=2)
    if info["latent"]:
        lr, batch = 1e-2, 4                                           # unconditional latent
    elif info["img_resolution"] <= 32:
        lr, batch = 3e-2, 16                                          # 32 px pixel
    elif info["label_dim"]:
        lr, batch = 5e-3, 16                                          # class-conditional pixel
    else:
        lr, batch = 1e-2, 16                                          # unconditional pixel
    return dict(afs=True, hist=_DW_HIST, n=nfe + 2, lr=lr, batch=batch, total=10000, tea_order=4)


def _dw_run(x, levels, weights, t_scale, denoise, afs=True):
    """dyweight_sampler: weights [(N-1),(N-1)] masked, t_scale [N-2] with AFS, [N-1] without."""
    x = x * levels[0]
    derivs = []
    t_next_true = levels[0]
    for i in range(len(levels) - 1):
        t_cur, t_next = t_next_true, levels[i + 1]
        if afs and i == 0:
            d_cur = x / ((1 + t_cur ** 2).sqrt())                     # analytical first step
        else:
            t_q = (t_scale[i - 1 if afs else i] * t_cur).abs()
            d_cur = (x - denoise(x, t_q)) / (t_cur + 1e-8)
        derivs.append(d_cur)
        w = weights[i, :i + 1]
        wd = torch.zeros_like(d_cur)
        for j in range(i + 1):
            wd = wd + w[j] * derivs[j]
        x = x + (t_next - t_cur) * wd
        t_next_true = t_cur + w.sum() * (t_next - t_cur)
    return x


def _dw_levels(n_levels, sigma_min, sigma_max, device, grid):
    """The schedule DyWeight uses: `discrete` (rho 1) for the latent LDM, polynomial rho 7 otherwise."""
    try:
        return grid(n_levels - 1, "discrete")
    except ValueError:
        return _su.get_schedule(n_levels, sigma_min, sigma_max, device=device,
                                schedule_type="polynomial", schedule_rho=7)


def _dw_teacher(x, sigma_min, sigma_max, denoise, grid, max_order=4):
    """ipndm_sampler(max_order, num_steps=35, same schedule as the student, denoise_to_zero=True)."""
    lv = _dw_levels(35, sigma_min, sigma_max, x.device, grid)
    x = x * lv[0]
    buf = []
    for t_cur, t_next in zip(lv[:-1], lv[1:]):
        d = (x - denoise(x, t_cur)) / t_cur
        order = min(max_order, len(buf) + 1)
        if order == 1:
            x_n = x + (t_next - t_cur) * d
        elif order == 2:
            x_n = x + (t_next - t_cur) * (3 * d - buf[-1]) / 2
        elif order == 3:
            x_n = x + (t_next - t_cur) * (23 * d - 16 * buf[-1] + 5 * buf[-2]) / 12
        else:
            x_n = x + (t_next - t_cur) * (55 * d - 59 * buf[-1] + 37 * buf[-2] - 9 * buf[-3]) / 24
        if len(buf) < 3:
            buf.append(d)
        else:
            buf.pop(0)
            buf.append(d)
        x = x_n
    return denoise(x, lv[-1])


_EQ16_C = 0.1             # SpanLift Eq. 16: c ||z - z*||^2 + ||f_DINO(D(z)) - f_DINO(D(z*))||^2, c = 0.1
_EQ16 = {}


def _eq16_dino(decode, z):
    """DINOv2-B CLS embedding (after the final norm) of the decoded latent, 224 px, ImageNet normalisation."""
    if "net" not in _EQ16:
        from transformers import Dinov2Model                  # weights baked in HF_HOME (facebook/dinov2-base)
        dev = z.device
        _EQ16["net"] = Dinov2Model.from_pretrained("facebook/dinov2-base").to(dev).eval().requires_grad_(False)
        _EQ16["mean"] = torch.tensor([0.485, 0.456, 0.406], device=dev).reshape(1, 3, 1, 1)
        _EQ16["std"] = torch.tensor([0.229, 0.224, 0.225], device=dev).reshape(1, 3, 1, 1)
    img = (decode(z).float().clamp(-1, 1) + 1) / 2
    img = torch.nn.functional.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False)
    return _EQ16["net"](pixel_values=(img - _EQ16["mean"]) / _EQ16["std"]).pooler_output


def _eq16_loss(z_s, z_t, decode, scale=1.0, f_t=None):
    """SpanLift's latent loss (Eq. 16), shared by DyWeight and SpanLift on latent models (both squared norms
    as means over elements). z_* in the harness's latent convention; `scale` maps them to the model's state."""
    if f_t is None:
        with torch.no_grad():
            f_t = _eq16_dino(decode, z_t)
    return (_EQ16_C * torch.nn.functional.mse_loss(z_s.float() / scale, z_t.float() / scale)
            + torch.nn.functional.mse_loss(_eq16_dino(decode, z_s), f_t))


_DWF_UPDATES, _DWF_MICRO, _DWF_ACCUM = 312, 2, 8     # the recipe's 312 updates of 16 prompts (5k / 16), as 8 x 2
_DWF_WINDOW, _DWF_TEACHER, _DWF_LO, _DWF_HI = 2, 35, 0.5, 1.5


def _dwf_mask(k, device):
    m = torch.zeros(k, k, device=device)
    for i in range(k):
        m[i, max(0, i - (_DWF_WINDOW - 1)):i + 1] = 1.0
    return m


def _dwf_vel(denoise, x_s, s, smax):
    """Velocity of the flow model at flow state x_s and flow time s (EDM wrapper: sigma = s / (1 - s))."""
    s = torch.clamp(s, max=smax)
    sig = s / (1 - s)
    return (x_s - denoise(x_s * (1 + sig), sig)) / s


def _dwf_run(latents, levels, W, phi, denoise):
    """DyweightRunner._student_forward / DyWeight_FluxPipeline step_mode 'dyweight' in flow time."""
    s_lv = levels / (1 + levels)
    smax = s_lv[0]
    x = latents * s_lv[0]                                   # flow state at the first level
    derivs = []
    s_true = s_lv[0]
    for k in range(len(s_lv) - 1):
        s_cur, s_next = s_true, s_lv[k + 1]
        scale = _DWF_LO + (_DWF_HI - _DWF_LO) * torch.sigmoid(phi[k])
        derivs.append(_dwf_vel(denoise, x, scale * s_cur, smax))
        start = max(0, k - (_DWF_WINDOW - 1))
        w = W[k, start:k + 1]
        v_hat = sum(w[j] * derivs[start + j] for j in range(len(w)))
        x = x + (s_next - s_cur) * v_hat
        s_true = s_cur + w.sum() * (s_next - s_cur)
    return x * (1 + levels[-1])                             # back to the EDM convention


def _dwf_teacher(latents, grid, denoise):
    """35-level iPNDM(4) (DyWeight's teacher), on the velocity in flow time on the pipeline schedule."""
    ab = {1: [1.0], 2: [1.5, -0.5], 3: [23 / 12, -16 / 12, 5 / 12], 4: [55 / 24, -59 / 24, 37 / 24, -9 / 24]}
    lv = grid(_DWF_TEACHER - 1, "discrete")
    x = latents * lv[0] / (1 + lv[0])
    hist = []
    for t_cur, t_next in zip(lv[:-1], lv[1:]):
        s_cur, s_next = t_cur / (1 + t_cur), t_next / (1 + t_next)
        hist.append((x - denoise(x * (1 + t_cur), t_cur)) / s_cur)
        x = x + (s_next - s_cur) * sum(c * hist[-1 - j] for j, c in enumerate(ab[min(4, len(hist))]))
        hist = hist[-3:]
    return x * (1 + lv[-1])


def _dwf_distill(nfe, grid, make_batch, decode):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k = int(nfe)
    mask = _dwf_mask(k, dev)
    theta = torch.nn.Parameter(torch.eye(k, device=dev))     # init_mode 'euler'
    phi = torch.nn.Parameter(torch.zeros(k, device=dev))
    opt = torch.optim.AdamW([theta, phi], lr=1e-3, weight_decay=5e-2)
    updates = _DWF_UPDATES
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=0.0)
    levels = grid(k, "discrete")
    for _ in range(updates):
        opt.zero_grad(set_to_none=True)
        for _ in range(_DWF_ACCUM):
            z, den = make_batch(_DWF_MICRO)
            with torch.no_grad():
                teacher = _dwf_teacher(z, grid, den)
            student = _dwf_run(z, levels, theta * mask, phi, den)
            loss = _eq16_loss(student, teacher, decode, scale=1 + levels[-1]) / _DWF_ACCUM
            loss.backward()
        theta.grad.mul_(mask)                                # theta's gradient hook: window mask
        opt.step()                                          # (max_grad_norm is configured but never applied)
        sched.step()
    return {"flow_weights": (theta * mask).detach(), "flow_phi": phi.detach()}


def distill(nfe, sigma_min, sigma_max, grid, make_batch, inception, info):
    """DyWeight's training loop (training_loop.py) on fresh latents from make_batch."""
    if info["native"] == "flow":
        return _dwf_distill(nfe, grid, make_batch, info["decode"])
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = _dw_cfg(nfe, info)
    lr, batch, afs = cfg["lr"], cfg["batch"], cfg["afs"]
    decode = info["decode"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = cfg["n"]                                                      # NFE = N - 2 with AFS, N - 1 without
    mask = _dw_mask(n - 1, dev, cfg["hist"])
    hw = torch.nn.Parameter(_dw_init(n - 1, dev, cfg["hist"]))
    ts = torch.nn.Parameter(torch.ones(n - 2 if afs else n - 1, device=dev))
    opt = torch.optim.Adam([hw, ts], lr=lr, betas=(0.9, 0.999), eps=1e-8)
    total = cfg["total"] // batch
    warm = int(total * 0.1)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warm, eta_min=lr * 1e-2)],
        milestones=[warm])
    levels = _dw_levels(n, sigma_min, sigma_max, dev, grid)
    seen = 0
    while seen < cfg["total"]:
        z, den = make_batch(batch)
        if info["latent"]:      # latent model
            with torch.no_grad():
                z_t = _dw_teacher(z, sigma_min, sigma_max, den, grid, cfg["tea_order"])
            opt.zero_grad(set_to_none=True)
            student = _dw_run(z, levels, hw * mask, ts, den, afs)
            if info.get("conditioning") == "text":   # Stable Diffusion v1.5: DyWeight's own run.sh A.5 latent l2 (paper p. 17, "standard MSE (l2) loss")
                loss = torch.nn.functional.mse_loss(student.float(), z_t.float())
            else:                                    # LSUN-Bedroom (unconditional latent): shared Eq. 16, same as the SpanLift arm
                loss = _eq16_loss(student, z_t, decode)
        else:
            with torch.no_grad():
                teacher = decode(_dw_teacher(z, sigma_min, sigma_max, den, grid))
            opt.zero_grad(set_to_none=True)
            student = decode(_dw_run(z, levels, hw * mask, ts, den, afs))
            t_img = ((teacher + 1) * 127.5).clamp(0, 255)
            s_img = ((student + 1) * 127.5).clamp(0, 255)
            with torch.no_grad():
                f_t = inception(t_img)
            loss = torch.nn.functional.mse_loss(inception(s_img), f_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([hw, ts], max_norm=1.0)
        opt.step()
        sched.step()
        seen += batch
    return {"hybrid_weights": (hw * mask).detach(), "t_scale": ts.detach()}


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, params):
    """DyWeight with the distilled weights and time scales."""
    if "flow_weights" in params:
        with torch.no_grad():
            return _dwf_run(latents, grid(int(nfe), "discrete"), params["flow_weights"], params["flow_phi"], denoise)
    afs = params["hybrid_weights"].shape[0] == nfe + 1             # AFS: N - 1 = nfe + 1 rows; else nfe
    n = nfe + 2 if afs else nfe + 1
    levels = _dw_levels(n, sigma_min, sigma_max, latents.device, grid)
    with torch.no_grad():
        return _dw_run(latents, levels, params["hybrid_weights"], params["t_scale"], denoise, afs)
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
