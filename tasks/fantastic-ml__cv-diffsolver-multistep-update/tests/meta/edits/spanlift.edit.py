"""SpanLift baseline: a learned spatial residual operator on top of DyWeight.

Kim, Lee, Singh, Kim, "Learning to Solve Generative ODEs Beyond the Linear
Span", arXiv:2606.08672 (2026). No code is released and the arXiv version
(v1) does not contain the appendix its text cites for the architecture and
hyper-parameters, so this is a port from the paper's Sec. 3-5 with every
unstated choice listed below.

Each step of a scalar-coefficient multistep solver moves x inside the span of
its buffered derivatives. SpanLift keeps such a solver frozen as the base
(here DyWeight, fitted exactly as the dyweight baseline) and adds a learned
operator R over the state and the derivative buffer that is not confined to
that span (Eq. 14-15):

    x_{i+1} = x_i + h_i (alpha_i Delta_base_i + beta_i R(concat(x_i, d_i, d_{i-1}, d_{i-2}); xi_i)),

alpha_i, beta_i learned per step (initialised 1 and 0), xi_i = (time, logSNR,
step size). R is a shallow FiLM-conditioned CNN: a 1x1 stem, two FiLM-
modulated residual blocks with depthwise spatial convolutions, a
convolutional head, hidden width 64 (Sec. 4 "Architecture"). R costs no NFE.
Trained end to end through the full rollout against the teacher's endpoint
with the generative model and the base solver frozen (Sec. 4 "Training
objective"), following the DyWeight protocol for pixel models, "including the
teacher solver and training set size" (Sec. 5.1): 35-level iPNDM teacher,
10 kimg, Inception-feature loss.

Provenance -- deviations (choices the paper leaves unstated):
* blocks: depthwise 3x3 conv -> GroupNorm(8) -> FiLM (gamma, beta from an MLP
  of xi, 3 -> 128 -> 4 x 64, zero-initialised so FiLM starts at identity) ->
  pointwise 64 -> 256 -> SiLU -> 64, residual; head SiLU -> 3x3 conv. Kernel
  3x3 is the smallest of Tab. 1's three spatial kernels (3 / 5 / 9 give FID
  8.22 / 8.21 / 8.16 there); the expansion of 4 brings the operator to
  ~103k weights, the paper's reported overhead being 0.111M on the
  ImageNet-64 model (Fig. 6: 296.010M vs DyWeight's 295.899M);
* inputs: x_i scaled by 1 / sqrt(t_i^2 + 0.25) (EDM's c_in), derivatives as
  they are, a missing history entry (first steps) is zero; xi_i = (i / S,
  -log t_i / 4, (t_i - t_{i+1}) / t_i) for the S solver steps; the operator
  acts on every step including DyWeight's analytical first step;
* optimiser for R, alpha, beta: Adam lr 1e-3 with DyWeight's loop schedule
  (10% linear warm-up from 0.1x, cosine to 0.01x, gradient clip 1.0, batch 16
  -- 4 for the latent model, as DyWeight), after DyWeight's own fit;
* latent model (LSUN-Bedroom, not in the paper): the paper's latent loss,
  Eq. 16 (0.1 latent MSE + DINOv2-B CLS MSE on the decoded images), for the
  DyWeight base and for R alike, the loss the dyweight arm shares;
* DyWeight's time rescaling (t_cur + sum(w) h) is kept for the base; R's
  output is added at the step's own h_i.
* teacher set: R, alpha and beta are trained on the base fit's own batches
  and teacher targets -- the same 10 kimg (and, for the text-to-image model,
  the same 4,992 prompts and noises), in the same order, kept from the base
  fit -- the paper's "same teacher trajectories" for DyWeight and SpanLift
  (Sec. 5.1), not a second set of draws whose 35-level teacher is recomputed.
  The pixel and latent models keep the batches themselves (< 1 GB); the
  text-to-image model keeps only the 2,496 teacher endpoints (~2.6 GB) and
  re-draws each micro-batch by its index (make_batch(n, index=...): the same
  noise and prompts), so no prompt embeddings stay resident.

Text-to-image flow model (FLUX.2 [klein] base), the paper's latent flow-matching
protocol (Sec. 4-5.1, SANA-0.6B / FLUX.1-dev): the base is DyWeight fitted
exactly as the dyweight baseline fits a flow model (its own FLUX recipe: velocity
in flow time, pipeline schedule, window 2, 35-level iPNDM(4) teacher, 312 updates
of 16 prompts, and the shared Eq. 16 loss -- "we use the identical loss (16) for
DyWeight", Sec. 4),
then R, alpha and beta are trained through the full rollout of that base with
Eq. 16, l = c ||z - z*||^2 + ||f_DINO(D(z)) - f_DINO(D(z*))||^2, c = 0.1, against
the same teacher trajectories as the base (the paper trains SpanLift and DyWeight
on the same teacher; its SANA teacher, 20-NFE iPNDM(2M), is not converged on this
model -- see dyweight.edit.py), at the model's guidance scale. Inputs are the flow
state x_s (already unit scale) and the last three velocities; xi_i = (i / S,
log((1 - s_i) / s_i) / 4, (s_i - s_{i+1}) / s_i). Deviations: DINOv2 size
unstated -> ViT-B/14 (facebook/dinov2-base, CLS embedding after the final norm,
images resized to 224 with ImageNet normalisation); both squared norms taken as
means over elements; R trained for 312 updates of 16 prompts (8 accumulated
micro-batches of 2; the base's schedule); optimiser as for the pixel models above.
Text-to-image latent U-Net (Stable Diffusion v1.5, guided at 7.5; not in the paper): the
base is DyWeight fitted exactly as the dyweight baseline fits this model (its run.sh A.5
recipe: AFS off, window 2, 35-level iPNDM(2) teacher, 2,500 updates of 2, lr 5e-4, with
the shared Eq. 16 loss), then R, alpha and beta are trained on the same batches and
teacher targets with Eq. 16, 16 prompts per update as on the flow text-to-image model
(312 updates of 8 accumulated micro-batches of 2 -- the base's own batch; lr 1e-3 as for
every model). A first SD run that stepped R on every pair (2,500 updates of 2) diverged
at 8 evaluations (FID 80.2 against the base's 15.1; 14.29 at 5). R reads the state and the last three derivatives as everywhere (a missing
entry is zero); with AFS off the first step's derivative is a network evaluation.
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


def _dw_fit(nfe, sigma_min, sigma_max, grid, make_batch, inception, info, keep=None):
    """DyWeight's fit, unchanged (dyweight.edit.py): the frozen base solver of SpanLift.

    keep: a list that receives every batch with its teacher target, (z, denoise, z_t) for the
    latent model and (z, denoise, Inception features of the teacher image) for the pixel models
    -- the precomputed teacher set SpanLift's operator is then trained on."""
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
        if info["latent"]:      # latent model: Eq. 16, the loss the dyweight arm shares
            with torch.no_grad():
                z_t = _dw_teacher(z, sigma_min, sigma_max, den, grid, cfg["tea_order"])
            if keep is not None:
                keep.append((z, den, z_t))
            opt.zero_grad(set_to_none=True)
            loss = _eq16_loss(_dw_run(z, levels, hw * mask, ts, den, afs), z_t, decode)
        else:
            with torch.no_grad():
                teacher = decode(_dw_teacher(z, sigma_min, sigma_max, den, grid))
            opt.zero_grad(set_to_none=True)
            student = decode(_dw_run(z, levels, hw * mask, ts, den, afs))
            t_img = ((teacher + 1) * 127.5).clamp(0, 255)
            s_img = ((student + 1) * 127.5).clamp(0, 255)
            with torch.no_grad():
                f_t = inception(t_img)
            if keep is not None:
                keep.append((z, den, f_t))
            loss = torch.nn.functional.mse_loss(inception(s_img), f_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([hw, ts], max_norm=1.0)
        opt.step()
        sched.step()
        seen += batch
    return {"hybrid_weights": (hw * mask).detach(), "t_scale": ts.detach()}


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


_SL_D, _SL_EXP, _SL_K = 64, 4, 3            # hidden width, pointwise expansion, depthwise kernel


def _sl_init(c_img, n_steps, dev):
    """SpanLift operator parameters (a dict of tensors, so the fitted dict carries them as they are)."""
    g = torch.Generator(device="cpu").manual_seed(0)
    D, E = _SL_D, _SL_EXP * _SL_D
    cin = c_img * (1 + _DW_HIST)

    def u(shape, fan_in):
        b = 1.0 / math.sqrt(fan_in)
        return (torch.rand(shape, generator=g) * 2 - 1) * b

    P = {"stem_w": u((D, cin), cin), "stem_b": torch.zeros(D),
         "mlp1_w": u((128, 3), 3), "mlp1_b": torch.zeros(128),
         "mlp2_w": torch.zeros(4 * D, 128), "mlp2_b": torch.zeros(4 * D),
         "head_w": u((c_img, D, 3, 3), D * 9), "head_b": torch.zeros(c_img),
         "alpha": torch.ones(n_steps), "beta": torch.zeros(n_steps)}
    for k in range(2):
        P["dw%d_w" % k] = u((D, 1, _SL_K, _SL_K), _SL_K * _SL_K)
        P["dw%d_b" % k] = torch.zeros(D)
        P["pa%d_w" % k] = u((E, D), D)
        P["pa%d_b" % k] = torch.zeros(E)
        P["pb%d_w" % k] = u((D, E), E)
        P["pb%d_b" % k] = torch.zeros(D)
    return {k: v.to(dev) for k, v in P.items()}


def _sl_op(P, xin, xi):
    """R(xin; xi): 1x1 stem, two FiLM-modulated depthwise residual blocks, 3x3 head."""
    F = torch.nn.functional
    D = _SL_D
    h = F.conv2d(xin, P["stem_w"][:, :, None, None], P["stem_b"])
    e = F.silu(xi @ P["mlp1_w"].t() + P["mlp1_b"]) @ P["mlp2_w"].t() + P["mlp2_b"]
    for k in range(2):
        r = F.conv2d(h, P["dw%d_w" % k], P["dw%d_b" % k], padding=_SL_K // 2, groups=D)
        r = F.group_norm(r, 8)
        gam, bet = e[2 * k * D:(2 * k + 1) * D], e[(2 * k + 1) * D:(2 * k + 2) * D]
        r = r * (1 + gam)[None, :, None, None] + bet[None, :, None, None]
        r = F.silu(F.conv2d(r, P["pa%d_w" % k][:, :, None, None], P["pa%d_b" % k]))
        h = h + F.conv2d(r, P["pb%d_w" % k][:, :, None, None], P["pb%d_b" % k])
    return F.conv2d(F.silu(h), P["head_w"], P["head_b"], padding=1)


def _sl_run(x, levels, weights, t_scale, denoise, P, afs=True):
    """dyweight_sampler (AFS or not, as the base) with the SpanLift residual added at every step (Eq. 15)."""
    x = x * levels[0]
    derivs = []
    t_next_true = levels[0]
    S = len(levels) - 1
    for i in range(S):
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
        hist = derivs[::-1][:_DW_HIST]
        hist = hist + [torch.zeros_like(d_cur)] * (_DW_HIST - len(hist))
        xin = torch.cat([x / (t_cur ** 2 + 0.25).sqrt()] + hist, 1)
        xi = torch.stack([torch.as_tensor(i / S, device=x.device, dtype=x.dtype),
                          (-torch.log(t_cur) / 4).to(x.dtype),
                          ((t_cur - t_next) / t_cur).to(x.dtype)])
        op = _sl_op(P, xin, xi)
        x = x + (t_next - t_cur) * (P["alpha"][i] * wd + P["beta"][i] * op)
        t_next_true = t_cur + w.sum() * (t_next - t_cur)
    return x


_DWF_UPDATES, _DWF_MICRO, _DWF_ACCUM = 312, 2, 8     # the dyweight baseline's flow recipe (312 x 16 prompts)
_DWF_WINDOW, _DWF_TEACHER, _DWF_LO, _DWF_HI = 2, 35, 0.5, 1.5
_SLF_UPDATES, _SLF_C = 312, 0.1


def _dwf_mask(k, device):
    m = torch.zeros(k, k, device=device)
    for i in range(k):
        m[i, max(0, i - (_DWF_WINDOW - 1)):i + 1] = 1.0
    return m


def _dwf_vel(denoise, x_s, s, smax):
    s = torch.clamp(s, max=smax)
    sig = s / (1 - s)
    return (x_s - denoise(x_s * (1 + sig), sig)) / s


def _slf_run(latents, levels, W, phi, denoise, P=None):
    """DyWeight in flow time (the dyweight baseline's flow sampler), plus R when P is given."""
    s_lv = levels / (1 + levels)
    smax = s_lv[0]
    x = latents * s_lv[0]
    derivs = []
    s_true = s_lv[0]
    S = len(s_lv) - 1
    for k in range(S):
        s_cur, s_next = s_true, s_lv[k + 1]
        scale = _DWF_LO + (_DWF_HI - _DWF_LO) * torch.sigmoid(phi[k])
        derivs.append(_dwf_vel(denoise, x, scale * s_cur, smax))
        start = max(0, k - (_DWF_WINDOW - 1))
        w = W[k, start:k + 1]
        v_hat = sum(w[j] * derivs[start + j] for j in range(len(w)))
        if P is None:
            x = x + (s_next - s_cur) * v_hat
        else:
            hist = derivs[::-1][:_DW_HIST]
            hist = hist + [torch.zeros_like(v_hat)] * (_DW_HIST - len(hist))
            xi = torch.stack([torch.as_tensor(k / S, device=x.device, dtype=x.dtype),
                              (torch.log((1 - s_cur) / s_cur) / 4).to(x.dtype),
                              ((s_cur - s_next) / s_cur).to(x.dtype)])
            op = _sl_op(P, torch.cat([x] + hist, 1), xi)
            x = x + (s_next - s_cur) * (P["alpha"][k] * v_hat + P["beta"][k] * op)
        s_true = s_cur + w.sum() * (s_next - s_cur)
    return x * (1 + levels[-1])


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




def _dwf_fit(nfe, grid, make_batch, decode, keep=None):
    """The dyweight baseline's flow fit, unchanged; keep receives every micro-batch's teacher endpoint."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k = int(nfe)
    mask = _dwf_mask(k, dev)
    theta = torch.nn.Parameter(torch.eye(k, device=dev))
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
            if keep is not None:
                keep.append(teacher)
            student = _slf_run(z, levels, theta * mask, phi, den)
            loss = _eq16_loss(student, teacher, decode, scale=1 + levels[-1]) / _DWF_ACCUM
            loss.backward()
        theta.grad.mul_(mask)
        opt.step()
        sched.step()
    return (theta * mask).detach(), phi.detach()


def _slf_distill(nfe, grid, make_batch, info):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decode = info["decode"]
    cache = []                       # the base fit's teacher endpoints (its micro-batches are re-drawn by index)
    W, phi = _dwf_fit(nfe, grid, make_batch, decode, keep=cache)
    _cache_note(cache)

    k = int(nfe)
    levels = grid(k, "discrete")
    P = _sl_init(int(info["img_channels"]), k, dev)
    for v in P.values():
        v.requires_grad_(True)
    lr = 1e-3
    opt = torch.optim.Adam(list(P.values()), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    total = _SLF_UPDATES
    warm = max(1, int(total * 0.1))
    sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warm, eta_min=lr * 1e-2)],
        milestones=[warm])
    for u in range(total):
        opt.zero_grad(set_to_none=True)
        for k in range(u * _DWF_ACCUM, (u + 1) * _DWF_ACCUM):
            # the base fit's k-th micro-batch again (same noise, same prompts), against its stored teacher
            z, den = make_batch(_DWF_MICRO, index=range(k * _DWF_MICRO, (k + 1) * _DWF_MICRO))
            z_t = cache[k]
            z_s = _slf_run(z, levels, W, phi, den, P)
            loss = _eq16_loss(z_s, z_t, decode, scale=1 + levels[-1]) / _DWF_ACCUM
            loss.backward()
        torch.nn.utils.clip_grad_norm_(list(P.values()), max_norm=1.0)
        opt.step()
        sched.step()
    out = {k_: v.detach() for k_, v in P.items()}
    out["flow_weights"], out["flow_phi"] = W, phi
    return out


def _cache_note(cache):
    gb = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    print(f"SETUP: spanlift teacher set = {len(cache)} base-fit batches, peak GPU memory {gb:.1f} GiB", flush=True)


def distill(nfe, sigma_min, sigma_max, grid, make_batch, inception, info):
    """DyWeight's fit (frozen afterwards), then the operator, alpha and beta by the same loop."""
    if info["native"] == "flow":
        return _slf_distill(nfe, grid, make_batch, info)
    cache = []                       # the base fit's batches and teacher targets, reused below
    base = _dw_fit(nfe, sigma_min, sigma_max, grid, make_batch, inception, info, keep=cache)
    _cache_note(cache)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = _dw_cfg(nfe, info)
    batch, afs = cfg["batch"], cfg["afs"]          # DyWeight's own batch (16; 4 unconditional latent; 2 for the text-conditioned recipe)
    lr = 1e-3
    decode = info["decode"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = cfg["n"]
    hw, ts = base["hybrid_weights"].to(dev), base["t_scale"].to(dev)
    P = _sl_init(int(info["img_channels"]), n - 1, dev)
    for v in P.values():
        v.requires_grad_(True)
    opt = torch.optim.Adam(list(P.values()), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    # SD recipe (base batch 2): R takes 16 prompts per update, as on the flow text-to-image model
    # (312 updates of 8 accumulated micro-batches of 2); every other model one cached batch per update.
    accum = 8 if batch == 2 else 1
    total = cfg["total"] // batch if accum == 1 else -(-len(cache) // accum)
    warm = int(total * 0.1)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warm, eta_min=lr * 1e-2)],
        milestones=[warm])
    levels = _dw_levels(n, sigma_min, sigma_max, dev, grid)
    for k, (z, den, tgt) in enumerate(cache):        # same 10 kimg, same order, as the base fit
        if k % accum == 0:
            opt.zero_grad(set_to_none=True)
        if info["latent"]:      # latent model: the paper's latent loss, Eq. 16 (DINOv2 is baked now)
            loss = _eq16_loss(_sl_run(z, levels, hw, ts, den, P, afs), tgt, decode)
        else:
            f_t = tgt
            student = decode(_sl_run(z, levels, hw, ts, den, P, afs))
            loss = torch.nn.functional.mse_loss(inception(((student + 1) * 127.5).clamp(0, 255)), f_t)
        (loss / accum).backward()
        if (k + 1) % accum == 0 or k + 1 == len(cache):
            torch.nn.utils.clip_grad_norm_(list(P.values()), max_norm=1.0)
            opt.step()
            sched.step()
    out = {k: v.detach() for k, v in P.items()}
    out["hybrid_weights"], out["t_scale"] = hw, ts
    return out


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, params):
    """DyWeight with the distilled weights plus the distilled SpanLift operator."""
    if "flow_weights" in params:
        with torch.no_grad():
            return _slf_run(latents, grid(int(nfe), "discrete"), params["flow_weights"], params["flow_phi"],
                            denoise, params)
    afs = params["hybrid_weights"].shape[0] == nfe + 1             # AFS: N - 1 = nfe + 1 rows; else nfe
    n = nfe + 2 if afs else nfe + 1
    levels = _dw_levels(n, sigma_min, sigma_max, latents.device, grid)
    with torch.no_grad():
        return _sl_run(latents, levels, params["hybrid_weights"], params["t_scale"], denoise, params, afs)
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
