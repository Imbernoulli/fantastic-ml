"""EPD-Solver baseline: ensemble of parallel directions, distilled per checkpoint.

Zhu, Wang, Zhao, Zhang, Zhang, "Distilling Parallel Gradients for Fast ODE
Solvers of Diffusion Models", ICCV 2025, arXiv:2507.14797; official code
BeierZhu/EPD, branch EPD-Solver @ 94c00d0f.

Each step evaluates the model at the current state, then at K intermediate
points x_cur + (tau_k - t_cur) d_cur with learned positions tau_k = t_next^r_k
t_cur^(1-r_k), queried at a learned time scale, and combines the K directions
with learned simplex weights and direction scales. The per-step parameters
(r, scale_dir, scale_time, weight) are distilled against a high-accuracy
teacher (Heun on a finer grid) with an Inception-feature loss on the final
sample.

Ported from (EPD-Solver branch):
* sampling -- solvers.py:197-300 (`epd_parallel_sampler`, the sampler
  sample.py uses), predictor parameterisation training/networks.py:9-96
  (`EPD_predictor.forward`: sigmoid r, softmax weights, scale_dir / scale_time
  = 2*sigmoid(0.5 p)*s + (1 - s));
* teacher -- solvers.py (`heun_sampler`, inner_steps = 3: two Heun sub-steps
  on a polynomial rho = 7 sub-grid of every teacher interval) on
  (M+1)*(N-1)+1 time-uniform levels, trajectory sliced at the student levels
  (training/loss.py:142-167);
* training -- training/training_loop.py:150-232 and training/loss.py:68-140:
  Adam(lr 0.2, betas 0.9/0.999, eps 1e-8), CosineAnnealingLR(T_max =
  10000//batch + 1, eta_min = 0.01), 10 kimg, parameters initialised N(0, 1)
  under seed 0, student run along its own trajectory and, for these EDM
  checkpoints with fewer than 6 student levels, only the final step's loss
  alpha * MSE(Inception features) (alpha = 10, images mapped by x*127.5+128
  and clipped) back-propagated through the whole student chain, non-finite
  gradients zeroed;
* settings: the configuration stored in the released predictors that
  produced the paper's EDM numbers (exps/0000{1..12}-*: loss_fn and
  EPD_predictor attributes) -- teacher Heun, M = 3, time-uniform schedule
  rho = 1, AFS on, alpha = 10, scale_dir = 0.05, scale_time = 0.05 (CIFAR-10,
  FFHQ-64) / 0.1 (ImageNet-64); where launch.sh disagrees with the released
  predictors (it lists a DPM-Solver-2 teacher, and M = 1 for ImageNet-64) the
  predictors are followed. Batch size (128 CIFAR-10, 64 FFHQ-64 / ImageNet-64)
  and lr are from launch.sh, which the predictors do not record.

Provenance -- deviation: budget accounting. The
paper counts "parallel NFE" (the K intermediate evaluations of a step count
once); this task counts every evaluation per image. The arm keeps the paper's
structure for the largest odd parallel-NFE p <= nfe -- N = (p + 3) / 2 levels,
AFS on -- and takes the largest K that budget pays for, (N-1)(1+K) - 1 <= nfe:
N = 3, K = 1 at nfe 3 and 4; N = 6, K = 1 at nfe 10. Everything else is the
official method. The fitted parameters are 4 * (N-1) * K numbers plus the two
bound constants (scale_dir, scale_time) the sampler needs: 10 at N = 3, 22 at
N = 6. LSUN-Bedroom LDM: the released predictors' structure (Heun teacher,
M = 3, M = 2 at N = 6, scale_dir 0.05, scale_time 0.05 at N = 3 and 0 above),
lr 0.02 and batch 64 from launch.sh, Inception loss on the decoded images
(training/loss.py:100-110); the batch is accumulated in rounds of 8 images
there (16 for the pixel models), the same mean gradient as EPD's 16 per GPU
averaged over its 4 GPUs, so it fits one 80 GB GPU.

Text-to-image flow model (FLUX.2 [klein] base, guided): EPD's own text-to-image
recipe, launch.sh A.5 (Stable Diffusion): student epd with K = 2 parallel points
(train.py default num_points), AFS on, teacher `dpm` (solvers.py dpm_sampler:
DPM-Solver-2, r = 0.5, inner_steps 3) with M = 3, scale_dir 0.05, scale_time 0.2,
lr 0.01 with no cosine schedule, batch 32, 5 kimg of fitting prompts, schedule
`discrete` rho 1 = the pipeline's own schedule; training step by step as
training_loop.py does for this dataset (every step's loss back-propagated through
the chain and one optimizer step per student step; MSE to the teacher state at the
intermediate levels, alpha * Inception MSE on the decoded images at the last).
Per-image counting: N = the largest level count with (N - 1)(1 + K) - 1 <= nfe,
i.e. N = 4 (8 evaluations) at nfe 8 and N = 6 (14) at nfe 16. The teacher grid is
the same pipeline schedule (M + 1) times finer, so the student levels are on it.
Deviations: the batch of 32 is accumulated as 16 rounds of 2 (the 4B model's graph),
and because 16 retained chains do not fit, each round recomputes its chain up to
the current step under the current parameters, where EPD retains the chain built
before the step's earlier optimizer updates (same losses and gradient paths; the
earlier steps' parameter values differ by those updates).
"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''import solver_utils as _su  # vendored toolbox: get_schedule (identical to EPD's)

def _epd_steps(nfe):
    """N: the paper's student levels for the largest odd parallel-NFE p <= nfe, N = (p + 3) / 2, AFS on."""
    p = nfe if nfe % 2 else nfe - 1
    return (p + 3) // 2


def _epd_config(nfe):
    """K = number of intermediate points per step the per-image budget pays for."""
    k = (nfe + 1) // (_epd_steps(nfe) - 1) - 1
    if k < 1:
        raise ValueError(f"EPD needs at least 3 evaluations, got {nfe}")
    return k


def _epd_levels(nfe, sigma_min, sigma_max, device):
    return _su.get_schedule(_epd_steps(nfe), sigma_min, sigma_max, device=device,
                            schedule_type="time_uniform", schedule_rho=1)


def _epd_step_params(p, step):
    """EPD_predictor.forward for one step: r, scale_dir, scale_time, weight, each [K]."""
    r = torch.sigmoid(p["r_params"][step])
    w = torch.softmax(p["weight_s"][step], dim=-1)
    s_d, s_t = p["scale_dir"].reshape(()), p["scale_time"].reshape(())
    sd = 2 * torch.sigmoid(0.5 * p["scale_dir_params"][step]) * s_d + (1 - s_d)
    st = 2 * torch.sigmoid(0.5 * p["scale_time_params"][step]) * s_t + (1 - s_t)
    return r, sd, st, w


def _epd_run(x, levels, p, denoise):
    """epd_parallel_sampler with AFS on the first step; K points evaluated as one K*B-row call."""
    b = x.shape[0]
    x = x * levels[0]
    for i in range(len(levels) - 1):
        t_cur, t_next = levels[i], levels[i + 1]
        if i == 0:
            d_cur = x / ((1 + t_cur ** 2).sqrt())                     # analytical first step
        else:
            d_cur = (x - denoise(x, t_cur)) / t_cur
        r, sd, st, w = _epd_step_params(p, i)
        k = r.shape[0]
        t_mid = (t_next ** r) * (t_cur ** (1 - r))                   # [K]
        x_mid = x.unsqueeze(0) + (t_mid - t_cur).view(k, 1, 1, 1, 1) * d_cur.unsqueeze(0)
        sig = (st * t_mid).repeat_interleave(b)
        den = denoise(x_mid.reshape(k * b, *x.shape[1:]), sig).view(k, b, *x.shape[1:])
        d_mid = (x_mid - den) / t_mid.view(k, 1, 1, 1, 1)
        factor = (w * sd).view(k, 1, 1, 1, 1) * (t_next - t_cur)
        x = x + (factor * d_mid).sum(dim=0)
    return x


def _epd_teacher(x, sigma_min, sigma_max, m, n_steps, denoise):
    """EPD's heun_sampler teacher (inner_steps=3) on (M+1)*(N-1)+1 time-uniform levels."""
    n_t = (m + 1) * (n_steps - 1) + 1
    lv = _su.get_schedule(n_t, sigma_min, sigma_max, device=x.device,
                          schedule_type="time_uniform", schedule_rho=1)
    x = x * lv[0]
    for t_cur, t_next in zip(lv[:-1], lv[1:]):
        ts = _su.get_schedule(3, t_next, t_cur, device=x.device, schedule_type="polynomial", schedule_rho=7)
        for t_c, t_n in zip(ts[:-1], ts[1:]):
            d = (x - denoise(x, t_c)) / t_c
            x_e = x + (t_n - t_c) * d
            d_prime = (x_e - denoise(x_e, t_n)) / t_n
            x = x + (t_n - t_c) * (0.5 * d + 0.5 * d_prime)
    return x                                                          # the student's final level


# ---- text-to-image flow model: EPD's Stable-Diffusion recipe (launch.sh A.5) ----
_EPDF_K, _EPDF_M = 2, 3            # num_points (train.py default), teacher sub-steps per student interval
_EPDF_BATCH, _EPDF_MICRO, _EPDF_KIMG = 32, 2, 5
_EPDF_LR, _EPDF_SDIR, _EPDF_STIME, _EPDF_ALPHA = 0.01, 0.05, 0.2, 10.0


def _epdf_steps(nfe):
    """Largest N with (N - 1)(1 + K) - 1 <= nfe (AFS on): every evaluation per image counted."""
    n = 2
    while (n * (1 + _EPDF_K) - 1) <= nfe:
        n += 1
    return n


def _epdf_teacher_levels(lv, m, smin, smax):
    """(M+1)(N-1)+1 levels of the same pipeline schedule as the student's (the student levels are a
    subset, as EPD's tea_slice requires): sigma = e^mu u / (1 - u), u uniform, e^mu read off lv."""
    n = len(lv) - 1
    e = float(lv[1]) / (n - 1)                       # lv[i] = e^mu (n - i) / i
    tot = (m + 1) * n
    out = [float(lv[0])]
    for j in range(1, tot):
        u = 1.0 - j / tot
        out.append(min(smax, max(smin, e * u / (1.0 - u))))
    out.append(float(lv[-1]))
    return torch.tensor(out, dtype=lv.dtype, device=lv.device)


def _epdf_teacher(z, lv_t, m, denoise):
    """EPD's dpm_sampler (DPM-Solver-2, r = 0.5, inner_steps = 3: two sub-steps on a polynomial rho 7
    sub-grid of every teacher interval), states at every (M+1)-th level = the student levels."""
    x = z * lv_t[0]
    out = []
    for j, (t_cur, t_next) in enumerate(zip(lv_t[:-1], lv_t[1:])):
        ts = _su.get_schedule(3, t_next, t_cur, device=x.device, schedule_type="polynomial", schedule_rho=7)
        for t_c, t_n in zip(ts[:-1], ts[1:]):
            d = (x - denoise(x, t_c)) / t_c
            t_mid = (t_n * t_c).sqrt()
            x_m = x + (t_mid - t_c) * d
            d_mid = (x_m - denoise(x_m, t_mid)) / t_mid
            x = x + (t_n - t_c) * d_mid
        if (j + 1) % (m + 1) == 0:
            out.append(x)
    return out


def _epdf_step(x, i, levels, p, denoise):
    """One epd_sampler step (AFS on step 0); K points evaluated as one K*B-row call."""
    b = x.shape[0]
    t_cur, t_next = levels[i], levels[i + 1]
    d_cur = x / ((1 + t_cur ** 2).sqrt()) if i == 0 else (x - denoise(x, t_cur)) / t_cur
    r, sd, st, w = _epd_step_params(p, i)
    k = r.shape[0]
    t_mid = (t_next ** r) * (t_cur ** (1 - r))
    x_mid = x.unsqueeze(0) + (t_mid - t_cur).view(k, 1, 1, 1, 1) * d_cur.unsqueeze(0)
    den = denoise(x_mid.reshape(k * b, *x.shape[1:]), (st * t_mid).repeat_interleave(b)).view(k, b, *x.shape[1:])
    d_mid = (x_mid - den) / t_mid.view(k, 1, 1, 1, 1)
    return x + ((w * sd).view(k, 1, 1, 1, 1) * (t_next - t_cur) * d_mid).sum(dim=0)


def _epdf_distill(nfe, grid, make_batch, inception, info, sigma_min, sigma_max):
    n_steps = _epdf_steps(nfe)
    levels = grid(n_steps - 1, "discrete")
    lv_t = _epdf_teacher_levels(levels, _EPDF_M, sigma_min, sigma_max)
    decode = info["decode"]
    np.random.seed(0)
    torch.manual_seed(np.random.randint(1 << 31))
    names = ("r_params", "scale_dir_params", "scale_time_params", "weight_s")
    init = {n: torch.randn(n_steps - 1, _EPDF_K) for n in names}
    dev = levels.device
    p = {n: torch.nn.Parameter(v.to(dev)) for n, v in init.items()}
    opt = torch.optim.Adam(list(p.values()), lr=_EPDF_LR, betas=(0.9, 0.999), eps=1e-8)   # no --coslr in A.5
    p["scale_dir"] = torch.tensor([_EPDF_SDIR], device=dev)
    p["scale_time"] = torch.tensor([_EPDF_STIME], device=dev)
    rounds = _EPDF_BATCH // _EPDF_MICRO
    seen = 0
    while seen < _EPDF_KIMG * 1000:
        batch = [make_batch(_EPDF_MICRO) for _ in range(rounds)]
        with torch.no_grad():
            teach = [_epdf_teacher(z, lv_t, _EPDF_M, den) for z, den in batch]
        for step_idx in range(n_steps - 1):              # EPD trains step by step (training_loop.py)
            opt.zero_grad(set_to_none=True)
            for (z, den), tt in zip(batch, teach):
                x = z * levels[0]
                for i in range(step_idx + 1):               # the chain under the current parameters
                    x = _epdf_step(x, i, levels, p, den)
                if step_idx == n_steps - 2:                 # final step: alpha * Inception MSE on decoded images
                    s_img = (decode(x) * 127.5 + 128).clip(0, 255)
                    with torch.no_grad():
                        f_t = inception((decode(tt[step_idx]) * 127.5 + 128).clip(0, 255))
                    loss = _EPDF_ALPHA * torch.nn.functional.mse_loss(inception(s_img), f_t) * x[0].numel() * x.shape[0]
                else:
                    loss = ((x - tt[step_idx]) ** 2).sum()
                (loss / _EPDF_BATCH).backward()
            for v in p.values():
                if v.grad is not None:
                    torch.nan_to_num(v.grad, nan=0, posinf=1e5, neginf=-1e5, out=v.grad)
            opt.step()
        seen += _EPDF_BATCH
    return {n: v.detach() for n, v in p.items()}


def _epdf_sample(latents, nfe, grid, params, denoise):
    levels = grid(_epdf_steps(nfe) - 1, "discrete")
    x = latents * levels[0]
    with torch.no_grad():
        for i in range(len(levels) - 1):
            x = _epdf_step(x, i, levels, params, denoise)
    return x


def distill(nfe, sigma_min, sigma_max, grid, make_batch, inception, info):
    """EPD's distillation (training_loop.py), on fresh latents from make_batch."""
    if info["native"] == "flow":
        return _epdf_distill(nfe, grid, make_batch, inception, info, sigma_min, sigma_max)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    k = _epd_config(nfe)
    n_steps = _epd_steps(nfe)
    m, s_dir, lr = 3, 0.05, 0.2
    if info["latent"]:                                                # LSUN-Bedroom LDM
        batch, lr = 64, 0.02
        s_time = 0.05 if n_steps == 3 else 0.0
        m = 2 if n_steps == 6 else 3
    elif info["img_resolution"] <= 32:
        batch, s_time = 128, 0.05                                     # CIFAR-10
    elif info["label_dim"]:
        batch, s_time = 64, 0.1                                       # ImageNet-64
    else:
        batch, s_time = 64, 0.05                                      # FFHQ-64
    decode = info["decode"]
    np.random.seed(0)
    torch.manual_seed(np.random.randint(1 << 31))
    names = ("r_params", "scale_dir_params", "scale_time_params", "weight_s")
    init = {n: torch.randn(n_steps - 1, k) for n in names}         # same draw order as EPD_predictor
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = {n: torch.nn.Parameter(v.to(dev)) for n, v in init.items()}
    opt = torch.optim.Adam(list(p.values()), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    p["scale_dir"] = torch.tensor([s_dir], device=dev)
    p["scale_time"] = torch.tensor([s_time], device=dev)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10000 // batch + 1, eta_min=0.01)
    alpha = 10.0
    micro = 8 if info["latent"] else 16                               # images per accumulation round
    rounds = batch // micro                                           # = EPD's 16 per GPU, averaged
    levels = _epd_levels(nfe, sigma_min, sigma_max, dev)
    seen = 0
    while seen < 10000:
        opt.zero_grad(set_to_none=True)
        for _ in range(rounds):
            z, den = make_batch(micro)
            with torch.no_grad():
                teacher = _epd_teacher(z, sigma_min, sigma_max, m, n_steps, den)
                t_img = (decode(teacher) * 127.5 + 128).clip(0, 255)
            student = _epd_run(z, levels, p, den)
            s_img = (decode(student) * 127.5 + 128).clip(0, 255)
            with torch.no_grad():
                f_t = inception(t_img)
            mse = torch.nn.functional.mse_loss(inception(s_img), f_t)
            # loss.sum() / batch_gpu_total with the loss broadcast over the image, averaged over rounds
            loss = (alpha * mse) * student[0].numel() / rounds
            loss.backward()
        for v in p.values():
            if v.grad is not None:
                torch.nan_to_num(v.grad, nan=0, posinf=1e5, neginf=-1e5, out=v.grad)
        opt.step()
        sched.step()
        seen += batch
    return {n: v.detach() for n, v in p.items()}


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, params, info=None):
    """EPD-Solver with the distilled per-step parameters."""
    if (info or {}).get("native") == "flow":
        return _epdf_sample(latents, nfe, grid, params, denoise)
    with torch.no_grad():
        return _epd_run(latents, _epd_levels(nfe, sigma_min, sigma_max, latents.device), params, denoise)
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
