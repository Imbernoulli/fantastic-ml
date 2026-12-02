"""S4S-Alt baseline: learned solver coefficients and time steps by alternating minimisation.

Frankel, Chen, Li, Koh, Ratner, Oh, "S4S: Solving for a Diffusion Model Solver",
ICML 2025, arXiv:2502.17423. No official code is released (github.com/iGentAI/
s4s-demo is an unofficial demo), so this is a port from the paper (Sec. 3,
Algorithm 2, App. C, E, F, G.2) on top of this task's LD3 port, which S4S-Alt
builds on (its time-step objective is LD3's, Tong et al. 2024).

Student: the k = 3 linear multistep solver of Table 1 (noise prediction,
x_i = (alpha_i/alpha_{i-1}) x_{i-1} - sigma_i (e^{h_i} - 1) sum_j b_{j,i} eps(x_{i-j}, t^c_{i-j}))
with time-dependent coefficients b_{j,i} (Sec. 3.1.1) initialised at iPNDM
("iPNDM-S4S (3M)"); time steps t^xi (cumulative softmax of a free vector,
rescaled to [t_min, T], App. E.1) and decoupled network-input steps
t^c = t^xi + clip(xi^c, +-delta), delta = alpha min gap, endpoints pinned (App. E.2)
-- LD3's own two discretisations (window_rate alpha = 0.5), initialised at the
LD3 discretisation (Sec. 4: "initialized with iPNDM coefficients and LD3
discretization"). Objective: LPIPS between the student's and the teacher's
(decoded) samples under the relaxed objective (Eq. 7, 9): each training latent
x'_T moves by projected SGD inside the ball of radius r around x_T and is kept
in the dataset (Algorithm 2, lines 7-9 / 14-16), with the same r for both phases
(App. F.1). Algorithm 2: K = 8 alternations, each a coefficient phase then a
time-step phase (App. G.2). Data (App. G.2): pixel models 1400 training /
400 validation samples, latent models 1000 / 400, batch 40. Teacher (App. G.2,
following LD3): UniPC with 20 NFE, logSNR grid for the pixel models, time-uniform
for LSUN-Bedroom; for the text-to-image model this task's LD3 teacher (UniPC-bh2,
20 steps on the pipeline's own schedule; the paper's MS-COCO teacher is UniPC on
a GITS grid, which needs GITS's own fitted schedule).

Provenance -- deviations (choices the paper leaves unstated or this harness forces):
* "while not converged" per phase (the LD3 initialisation phase included):
  passes over the training data, validated after every pass; the best
  parameters are kept, a pass that does not improve the validation LPIPS is
  rolled back to them with the learning rates decayed by 0.8 (LD3's patience
  rule), and the phase ends after 3 consecutive non-improving passes (at most
  30 passes). A wall-clock guard at 80% of the fitting phase's cap (2 / 5 / 20 h
  for pixel / LSUN / text-to-image) ends the alternation early, keeping the best
  parameters. (The first version ran one pass per phase; on FFHQ-64 nfe3 it stopped
  far from convergence: FID 46.97 against the published 19.86.)
* optimisers ("momentum-based methods work best", Sec. 3.3; none named):
  Adam(lr 1e-3) for the coefficients, Adam(lr 0.005, LD3's rate) for the
  step-size vector and LD3's SGD for the decoupled offsets, with LD3's gradient
  clipping. LD3's own RMSprop(momentum 0.9) is not used: from a fresh state
  its first updates move every parameter by ~10x its rate, and without LD3's
  per-iteration validation rollback each phase worsens the validation LPIPS;
* radius r and latent step: LD3's (r = 0.001 H W C / NFE^2, shift lr 12 / NFE);
  the paper's "r proportional to m^{15/2}" gives no constant;
* teacher pairs are drawn in fitting batches of <= 200 latents; the solver runs
  in chunks of <= 20 (pixel) / 8 (LSUN) / 2 (text-to-image) rows sharing one
  denoiser batch, the gradient accumulated over the batch of 40;
* pixel-space class-conditional ImageNet-64 uses the pixel recipe (as the LD3
  port does), each image's class carried along.
Published: FFHQ-64 NFE 3 / 5 / 7 / 9: 19.86 / 6.25 / 3.45 / 3.00 (as tabulated
by DyWeight arXiv:2603.11607 Table 1(b)); CIFAR-10 NFE 4 / 6 / 8: 6.35 / 2.67 /
2.39 (S4S Table 3).
"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''

_S4S_K, _S4S_ALT_K = 3, 8      # LMS steps of information (iPNDM-S4S (3M)); alternating steps K


def _ld3_times(p1, p2, lam_min, lam_max, window_rate=0.5):
    """discretize_model_wrapper(mode='lambda'): two t-grids (t = sigma) from the free vectors."""
    lamb_md = torch.cumsum(torch.softmax(p1, dim=0), dim=0)
    normed = (lamb_md - lamb_md.min()) / (lamb_md.max() - lamb_md.min())
    lamb1 = normed * (lam_max - lam_min) + lam_min
    raw = p1.clone().detach()
    max_move = (raw[1:] - raw[:-1]).abs().min().item() * window_rate
    mask = torch.ones_like(lamb1)
    mask[0] = 0.0
    mask[-1] = 0.0
    lamb2 = lamb1 + torch.clamp(p2, min=-max_move, max=max_move) * mask
    return torch.exp(-lamb1), torch.exp(-lamb2)


def _ld3_times_vp(p1, p2, t_max, t_min, vp_sigma, window_rate=0.5):
    """discretize_model_wrapper(mode='time') on the VP time of a discrete-time model; returns sigma levels."""
    time_md = torch.cumsum(torch.softmax(p1, dim=0), dim=0).flip(0)
    normed = (time_md - time_md[-1]) / (time_md[0] - time_md[-1])
    time1 = normed * (t_max - t_min) + t_min
    raw = time1.clone().detach()
    max_move = (raw[1:] - raw[:-1]).abs().min().item() * window_rate
    mask = torch.ones_like(normed)
    mask[0] = 0.0
    mask[-1] = 0.0
    time2 = time1 + torch.clamp(p2, min=-max_move, max=max_move) * mask
    return vp_sigma(time1), vp_sigma(time2)


def _ld3_eps(denoise, rows=None):
    def eps_fn(x, t):
        t = t.reshape(())
        if rows is None:
            d = denoise(x.float(), t.expand(x.shape[0]))
        else:
            d = denoise(x.float(), t.expand(x.shape[0]), rows=rows)
        return ((x - d) / t).to(torch.float64)                   # noise prediction, float64 as in LD3
    return eps_fn


def _ld3_unipc_teacher(x, ts, eps_fn, variant="bh1", order=3):
    """samplers/uni_pc.py sample_simple: data prediction, lower_order_final, on the levels ts (sigma)."""
    steps = len(ts) - 1

    def x0_fn(x_, t):
        return x_ - t * eps_fn(x_, t)                             # alpha = 1, sigma = t

    def update(x_, model_prev, t_prev, t, k, use_corrector):
        lam_p0, lam_t = -torch.log(t_prev[-1]), -torch.log(t)
        m0 = model_prev[-1]
        h = lam_t - lam_p0
        rks, d1s = [], []
        for i in range(1, k):
            rk = (-torch.log(t_prev[-(i + 1)]) - lam_p0) / h
            rks.append(rk)
            d1s.append((model_prev[-(i + 1)] - m0) / rk)
        rks.append(torch.ones((), device=x_.device))
        rks = torch.stack([torch.as_tensor(r, device=x_.device, dtype=torch.float32).reshape(()) for r in rks])
        hh = -h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        fact = 1
        b_h = hh if variant == "bh1" else torch.expm1(hh)        # B(h): bh1 / bh2
        rr, bb = [], []
        for i in range(1, k + 1):
            rr.append(torch.pow(rks, i - 1))
            bb.append((h_phi_k * fact / b_h).reshape(1))
            fact *= (i + 1)
            h_phi_k = h_phi_k / hh - 1 / fact
        rr = torch.stack(rr)
        bb = torch.cat(bb)
        d1 = torch.stack(d1s, dim=1) if d1s else None
        if d1 is not None:
            rhos_p = torch.tensor([0.5], device=x_.device) if k == 2 else torch.linalg.solve(rr[:-1, :-1], bb[:-1])
        if use_corrector:
            rhos_c = torch.tensor([0.5], device=x_.device) if k == 1 else torch.linalg.solve(rr, bb)
        sigma_t, sigma_p0 = t, t_prev[-1]
        x_t_ = sigma_t / sigma_p0 * x_ - h_phi_1 * m0
        pred = torch.einsum("k,bkchw->bchw", rhos_p.double(), d1.double()).float() if d1 is not None else 0
        x_t = x_t_ - b_h * pred
        model_t = None
        if use_corrector:
            model_t = x0_fn(x_t, t)
            corr = torch.einsum("k,bkchw->bchw", rhos_c[:-1].double(), d1.double()).float() if d1 is not None else 0
            x_t = x_t_ - b_h * (corr + rhos_c[-1] * (model_t - m0))
        return x_t, model_t

    t_prev, model_prev = [ts[0]], [x0_fn(x, ts[0])]
    for step in range(1, order):
        x, m = update(x, model_prev, t_prev, ts[step], step, True)
        t_prev.append(ts[step])
        model_prev.append(m if m is not None else x0_fn(x, ts[step]))
    for step in range(order, steps + 1):
        k = min(order, steps + 1 - step)
        x, m = update(x, model_prev, t_prev, ts[step], k, step != steps)
        if m is None:
            m = x0_fn(x, ts[step])
        for j in range(order - 1):
            t_prev[j] = t_prev[j + 1]
            model_prev[j] = model_prev[j + 1]
        t_prev[-1] = ts[step]
        model_prev[-1] = m
    return x


def _s4s_lms(x, t1, t2, eps_fn, B):
    """S4S LMS (k = 3, noise prediction, alpha = 1, sigma = t): x_{i+1} = x_i - t_{i+1} expm1(h) sum_j b_ij eps_{i-j},
    time-dependent coefficients B [steps, 3] (row i uses its first min(i+1, 3) entries)."""
    buf = []
    for step in range(len(t1) - 1):
        q = min(_S4S_K, step + 1)
        eps = eps_fn(x, t2[step])
        h = torch.log(t1[step]) - torch.log(t1[step + 1])
        coef = t1[step + 1] * torch.expm1(h)
        hist = [eps] + buf[::-1]
        x = x - coef * sum(B[step, j].to(x.dtype) * hist[j] for j in range(q))
        buf = (buf + [eps])[-(_S4S_K - 1):]
    return x


def _s4s_init_coeffs(steps, dev):
    """iPNDM (3M) coefficients (warm start orders 1, 2, 3), the S4S initialisation 'iPNDM-S4S'."""
    ab = {1: [1.0], 2: [1.5, -0.5], 3: [23 / 12, -16 / 12, 5 / 12]}
    B = torch.zeros(steps, _S4S_K)
    for i in range(steps):
        for j, c in enumerate(ab[min(_S4S_K, i + 1)]):
            B[i, j] = c
    return B.to(dev)


def distill(nfe, sigma_min, sigma_max, grid, make_batch, inception, info):
    """S4S-Alt (Algorithm 2): LD3 discretisation, then K = 8 alternations of coefficient / time-step phases."""
    import lpips                                                  # lpips 0.1.4, VGG weights baked in TORCH_HOME
    np.random.seed(0)
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    steps = int(nfe)
    res, ch = info["img_resolution"], info["img_channels"]
    latent, decode = info["latent"], info["decode"]
    flow = info.get("native") == "flow"
    prior_bound = round(0.001 * res * res * ch / steps ** 2, 8)  # LD3's radius r (utils.adjust_hyper)
    shift_lr = round(3.0 * 4 / steps, 8)
    if flow:
        n_train, n_valid, batch, micro = 1000, 400, 40, 2
        e = float(grid(steps, "discrete")[1]) / (steps - 1)
        vp_sigma = lambda u: e * u / (1 - u)
        t_max = sigma_max / (sigma_max + e)
        t_min = sigma_min / (sigma_min + e)
        start = 1.0 + sigma_max
        teacher_levels = grid(20, "discrete").to(dev)
        variant, lr2 = "bh2", round(0.001 / steps, 8)
    elif latent:
        n_train, n_valid, batch, micro = 1000, 400, 40, 8
        vp_sigma = info["vp_sigma"]
        t_max = float(info["vp_sigma_inv"](torch.tensor(sigma_max)))
        t_min = float(info["vp_sigma_inv"](torch.tensor(sigma_min)))
        start = math.sqrt(1.0 + sigma_max ** 2)
        teacher_levels = vp_sigma(torch.linspace(t_max, t_min, 21, device=dev))
        variant, lr2 = "bh2", round(0.001 / steps, 8)
    else:
        n_train, n_valid, batch, micro = 1400, 400, 40, 20
        lam_min, lam_max = -math.log(sigma_max), -math.log(sigma_min)
        start = sigma_max
        teacher_levels = torch.exp(-torch.linspace(lam_min, lam_max, 21, device=dev))
        variant, lr2 = "bh1", round(0.1 / steps, 8)
    dchunk = 5 if flow else 25
    import time as _time
    t_start = _time.time()
    guard = 0.8 * (72000 if flow else 18000 if latent else 7200)   # 80% of the fitting phase's wall-clock cap

    def times():
        if latent or flow:
            return _ld3_times_vp(p1, p2, t_max, t_min, vp_sigma)
        return _ld3_times(p1, p2, lam_min, lam_max)

    n_all = n_train + n_valid
    zs, dens = [], []
    for j in range(0, n_all, 200):                              # teacher pairs, in fitting batches of <= 200
        z, den = make_batch(min(200, n_all - j))
        zs.append(z)
        dens.append(den)
    with torch.no_grad():
        targets = []
        for z, den in zip(zs, dens):
            for j in range(0, z.shape[0], 25):
                rows = torch.arange(j, min(j + 25, z.shape[0]), device=dev)
                tx = _ld3_unipc_teacher(z[j:j + 25].to(torch.float64) * start, teacher_levels,
                                        _ld3_eps(den, rows=rows), variant=variant)
                targets.append(torch.cat([decode(tx[q:q + dchunk].float()) for q in range(0, tx.shape[0], dchunk)]).float())
        target = torch.cat(targets)
    owner = [(b, j) for b, z in enumerate(zs) for j in range(z.shape[0])]   # global index -> (batch, row)
    ori = torch.cat(zs).detach().clone()
    lat = ori.clone()
    loss_fn = lpips.LPIPS(net="vgg", verbose=False).to(dev)
    for q in loss_fn.parameters():
        q.requires_grad_(False)

    p1 = torch.nn.Parameter(torch.ones(steps + 1, device=dev))
    p2 = torch.nn.Parameter(torch.zeros(steps + 1, device=dev))
    Bc = torch.nn.Parameter(_s4s_init_coeffs(steps, dev))
    mask = (_s4s_init_coeffs(steps, dev) != 0).float()
    opt_xi1 = torch.optim.Adam([p1], lr=0.005)                    # LD3's lr for the step-size vector
    opt_xi2 = torch.optim.SGD([p2], lr=lr2)                       # LD3's optimiser for the decoupled offsets
    opt_phi = torch.optim.Adam([Bc], lr=1e-3)                     # momentum-based (Sec. 3.3)

    def solve(gidx, latents):
        """LPIPS of the student's decoded output vs the teacher's, per sample (same den batch per call)."""
        t1, t2 = times()
        b0 = owner[gidx[0]][0]
        rows = torch.tensor([owner[g][1] for g in gidx], device=dev)
        x = latents.reshape(len(gidx), ch, res, res).to(torch.float64) * start
        x = _s4s_lms(x, t1.to(torch.float64), t2.to(torch.float64), _ld3_eps(dens[b0], rows=rows), Bc * mask)
        img = torch.cat([decode(x[q:q + dchunk].float()) for q in range(0, x.shape[0], dchunk)])
        return loss_fn(target[gidx].float(), img.float()).reshape(-1)

    def groups(idx):
        """split an index list into chunks of <= micro that share one fitting batch (one denoiser)."""
        out, cur = [], []
        for g in idx:
            if cur and (len(cur) == micro or owner[g][0] != owner[cur[0]][0]):
                out.append(cur)
                cur = []
            cur.append(g)
        if cur:
            out.append(cur)
        return out

    train_idx, valid_idx = list(range(n_train)), list(range(n_train, n_all))
    best = {"v": float("inf"), "state": None}

    def validate(tag):
        """Validation LPIPS after a phase; keep the best parameters, and when a phase did not improve,
        restart from the best ones with the learning rates decayed by 0.8 (LD3's patience rule)."""
        with torch.no_grad():
            v = torch.cat([solve(g, lat[g]) for g in groups(valid_idx)]).mean().item()
        print(f"SETUP S4S-Alt {tag}: valid LPIPS {v:.6f}", flush=True)
        if v < best["v"]:
            t1, t2 = times()
            best.update(v=v, state=(t1.detach().clone(), t2.detach().clone(), (Bc * mask).detach().clone()),
                        raw=(p1.detach().clone(), p2.detach().clone(), Bc.detach().clone()))
            return True
        else:
            with torch.no_grad():
                p1.copy_(best["raw"][0]); p2.copy_(best["raw"][1]); Bc.copy_(best["raw"][2])
            for o in (opt_xi1, opt_xi2, opt_phi):
                for gr in o.param_groups:
                    gr["lr"] *= 0.8
            return False

    def phase(which):
        """One pass over the training data: update the phase's parameters and the shifted latents x'_T
        (projected SGD into the ball of radius r around x_T, kept in the dataset; Algorithm 2)."""
        p1.requires_grad_(which == "xi")
        p2.requires_grad_(which == "xi")
        Bc.requires_grad_(which == "phi")
        order = [train_idx[i] for i in torch.randperm(n_train).tolist()]
        order = sorted(order, key=lambda g: owner[g][0])          # keep chunks inside one denoiser batch
        for b in range(0, n_train, batch):
            idx = order[b:b + batch]
            for g in groups(idx):
                lp = torch.nn.Parameter(lat[g].reshape(len(g), -1).clone())
                vec = solve(g, lp)
                (vec.sum() / len(idx)).backward()
                with torch.no_grad():
                    cand = lp - shift_lr * lp.grad
                    o = ori[g].reshape(len(g), -1)
                    diff = cand - o
                    norm = diff.norm(dim=1, keepdim=True)
                    out_ = (norm > prior_bound).flatten()
                    cand[out_] = o[out_] + prior_bound * diff[out_] / norm[out_]
                    lat[g] = cand.reshape(len(g), ch, res, res)
            if which == "xi":
                torch.nn.utils.clip_grad_norm_(p1, 1.0)
                torch.nn.utils.clip_grad_norm_(p2, 1.0)
                opt_xi1.step(); opt_xi2.step()
                opt_xi1.zero_grad(); opt_xi2.zero_grad()
            else:
                Bc.grad.mul_(mask)
                opt_phi.step()
                opt_phi.zero_grad()

    def converge(which, tag, patience=3, max_passes=30):
        """'while not converged': passes until `patience` consecutive passes fail to improve validation."""
        miss = 0
        for n in range(max_passes):
            if _time.time() - t_start > guard:
                return False
            phase(which)
            miss = 0 if validate(f"{tag} pass {n + 1}") else miss + 1
            if miss >= patience:
                break
        return True

    validate("init (iPNDM, uniform)")
    if converge("xi", "LD3 init"):                                 # LD3 discretisation (the initialisation)
        for k in range(_S4S_ALT_K):
            if not converge("phi", f"k={k + 1} coefficients") or not converge("xi", f"k={k + 1} time steps"):
                break
    t1, t2, B = best["state"]
    return {"t1": t1.float(), "t2": t2.float(), "coeffs": B.float(), "start": torch.tensor([start], dtype=torch.float32)}


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, params):
    """The learned LMS on the learned discretisations."""
    with torch.no_grad():
        x = latents.to(torch.float64) * params["start"].to(torch.float64).reshape(())
        return _s4s_lms(x, params["t1"].to(torch.float64), params["t2"].to(torch.float64), _ld3_eps(denoise),
                        params["coeffs"].to(torch.float64)).float()
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
