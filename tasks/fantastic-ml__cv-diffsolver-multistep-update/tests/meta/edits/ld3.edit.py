"""LD3 baseline: learning the time discretisation of a multistep solver.

Tong, Hoang, Liu, Van den Broeck, Niepert, "Learning to Discretize Denoising
Diffusion ODEs", ICLR 2025 (oral), arXiv:2405.15506; official code
vinhsuhi/LD3 @ ec1bf603.

The solver is iPNDM (third order, "iPNDM (3M)"); what is learned is where it
steps. Two discretisations are parameterised in logSNR (softmax-cumsum of a
free vector, endpoints pinned): t1 sets the step sizes and t2, a bounded
per-level offset of t1, sets where the network is queried. Both are fitted on
100 teacher pairs (latent, 20-step UniPC image) with an LPIPS(VGG) loss under
LD3's relaxed objective: each training latent may move inside a ball of
radius r around its original value, and the move is kept only when it lowers
that sample's loss.

Ported from (official code):
* student -- samplers/ipndm.py (`iPNDM.sample_simple`, noise prediction,
  model output in float64 as models/edm_uncond.py's wrapper returns it),
  EDM VE schedule (noise_schedulers.py `NoiseScheduleVE(schedule='edm')`:
  t = sigma, lambda = -log t, prior = latent * sigma_max);
* parameterisation -- trainer.py `discretize_model_wrapper` (time_mode
  'lambda', window_rate 0.5);
* teacher -- gen_data.sh: UniPC, 20 steps, logSNR grid, order 3, variant bh1,
  data prediction, lower order at the end (configs/ffhq.yml), 100 samples;
  samplers/uni_pc.py (`multistep_uni_pc_bh_update`, `sample_simple`) ported
  line for line (no x0 thresholding, unlike the toolbox's UniPC);
* training -- trainer.py `LD3Trainer.train` / `_train_one_round` /
  `_examine_checkpoint` / `_update_latents` and main.py: 50 train / 50 valid
  pairs, train batch 2, validation on all 50 after every iteration,
  RMSprop(lr 0.005, momentum 0.9) on the t1 vector, SGD(lr 0.1/NFE) on t2
  (frozen in the 2 version-1 rounds, trained in the 5 version-2 rounds),
  gradient-norm clip 1.0, latent SGD with shift_lr = 12/NFE inside radius
  r = 0.001*H*W*C/NFE^2 (utils.adjust_hyper), patience 5 with lr decay 0.8,
  min lrs 5e-5 / 1e-6, stop after 5 hits of the t2 lr floor, best-validation
  discretisation kept; LPIPS(net='vgg') (lpips 0.1.4) on images in [-1, 1];
  seed 0.

* latent LSUN-Bedroom LDM -- configs/latent_diff_LSUN.yml + scripts/gen_data.sh:
  time_mode 'time' (softmax-cumsum over the model's VP time, t in [1e-3, 1]),
  train batch 1, 2 + 3 rounds, lr_time_2 0.001/NFE, r from the latent
  dimensions, UniPC-bh2 teacher on 20 time-uniform steps, LPIPS on the decoded
  images, prior x_T = latent (VP), i.e. latent / alpha_T in this convention.

Provenance -- deviations:
* LD3's released configs cover CIFAR-10, AFHQv2, FFHQ-64 and latent models,
  not pixel-space class-conditional ImageNet-64; there the FFHQ-64 recipe
  (same resolution) is used, with each image's class label carried along.
* Student solver: iPNDM (3M) (LD3's best on FFHQ-64 and on LSUN-Bedroom in its
  Tables 2 and 4; the LSUN config file names UniPC); iPNDM (2M) on the Stable
  Diffusion model, as configs/stable_diff_v1-5.yml sets order: 2 (Tab. 5 "iPNDM [LD3]").
* The training-pair shuffling uses a seeded permutation, not the DataLoader's
  internal generator (the paper fixes no specific order).
The fitted parameters are the two discretisations plus the start scale, 2*(NFE+1) + 1 numbers.

Text-to-image flow model (FLUX.2 [klein] base): LD3's latent text-to-image
recipe, configs/stable_diff_v1-5.yml (time_mode 'time', train batch 1, 25 train /
25 valid pairs, 2 + 3 rounds, lr_time_2 0.001/NFE, LPIPS on the decoded images,
r from the latent dimensions), with the model's own time: the softmax-cumsum
runs over the scheduler's time u (sigma = exp(mu) u / (1 - u), the pipeline's shift
for this step count, so LD3 starts from the pipeline's own grid as it starts from
SD's uniform discrete grid), the prior is x_T = latent / alpha_T = latent * (1 +
sigma_max). Teacher: UniPC-bh2, 20 steps on the pipeline's own schedule (the
latent config's teacher on the model's own time; the SD script's GITS teacher
needs GITS's own fitted grid). The iPNDM (3M) student is the same
exponential integrator in any parameterisation.

Text-to-image latent U-Net (Stable Diffusion v1.5, guided at 7.5 -- the model
configs/stable_diff_v1-5.yml is written for): that config (time_mode 'time' over the
model's VP time, train batch 1, 25 train / 25 valid pairs, 2 + 3 rounds, lr_time_2
0.001/NFE, LPIPS on the decoded images, r from the latent dimensions, VP prior x_T =
latent / alpha_T) with the release's own Stable Diffusion recipe (order-audit fix; until
then the UniPC-bh2 20-step teacher and LD3's default initialisation were used, on the
wrong belief that GITS's grids are not part of LD3):
* teacher -- scripts/gen_data.sh (`--solver_name ipndm --skip_type gits --use_gits`, the
  config's order 2) with scripts/script_stable_diff.sh's data dir
  `ipndm_NFE${steps + 1}_gits`: iPNDM (2M) on GITS's SD grid for student steps + 1; paper
  App. D (PDF p. 24): "the NFE equal to the number of NFE of the student plus one. We
  used optimized GITS timestep as teacher";
* initialisation -- `--match_prior` (trainer.py `_train_to_match_prior`): before training,
  RMSprop (the t1 optimiser) on the t1 vector alone until the mean squared difference
  between its model times and GITS's grid for the student's step count is below 1e-3
  (sigmas -> model time by inverse_lambda(-log sigma));
* GITS grids -- utils.py `PRIOR_TIMESTEPS['sd']` (sigmas, steps 3-11), copied verbatim.
  At the pinned commit main.py passes `prior_timesteps=args.gits_ts`, an attribute
  nothing sets (utils.parse_prior_timesteps stores the grid in custom_ts_1), so the
  script as released stops there; the port takes the grid parse_prior_timesteps loads
  for the student's step count, the only one --use_gits provides. The grid's end points
  must equal the model's sigma range (checked to the table's 4-decimal rounding) and are set
  to it exactly.
"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''

_LD3_ORDER = 3                 # iPNDM (3M)

# utils.py PRIOR_TIMESTEPS['sd'] (GITS's grids for the guided text-to-image latent model, sigmas),
# used by the release's text-to-image recipe (--use_gits: teacher grid and --match_prior target).
_LD3_GITS_T2I = {
    3: [14.6146, 1.7083, 0.532, 0.0292],
    4: [14.6146, 3.1131, 1.0421, 0.3811, 0.0292],
    5: [14.6146, 4.39, 1.5286, 0.6526, 0.2667, 0.0292],
    6: [14.6146, 4.7242, 1.9132, 0.9324, 0.4557, 0.1801, 0.0292],
    7: [14.6146, 6.4477, 2.2797, 1.1629, 0.6114, 0.3058, 0.1258, 0.0292],
    8: [14.6146, 6.4477, 2.7391, 1.4467, 0.8319, 0.4936, 0.2667, 0.1258, 0.0292],
    9: [14.6146, 6.4477, 3.3251, 1.9132, 1.1629, 0.7391, 0.4557, 0.2667, 0.1258, 0.0292],
    10: [14.6146, 5.9489, 3.3251, 2.0267, 1.2969, 0.8319, 0.5712, 0.3811, 0.2255, 0.1258, 0.0292],
    11: [14.6146, 6.4477, 3.8092, 2.2797, 1.5286, 1.0421, 0.7391, 0.4936, 0.3437, 0.2255, 0.1258, 0.0292],
}


def _ld3_gits_levels(n, sigma_min, sigma_max, device):
    """GITS grid for n steps as sigmas, end points set to the model's range (checked to the table's rounding)."""
    g = list(_LD3_GITS_T2I[n])
    if abs(g[0] - sigma_max) > 5e-5 + 1e-4 * sigma_max or abs(g[-1] - sigma_min) > 5e-5 + 1e-4 * sigma_min:
        raise ValueError(f"GITS grid range {g[0]}..{g[-1]} != model range {sigma_max}..{sigma_min}")
    g[0], g[-1] = float(sigma_max), float(sigma_min)
    return torch.tensor(g, dtype=torch.float32, device=device)


def _ld3_time1_vp(p1, t_max, t_min):
    """The t1 model times of discretize_model_wrapper(mode='time') (as in _ld3_times_vp)."""
    time_md = torch.cumsum(torch.softmax(p1, dim=0), dim=0).flip(0)
    normed = (time_md - time_md[-1]) / (time_md[0] - time_md[-1])
    return normed * (t_max - t_min) + t_min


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


def _ld3_ipndm(x, t1, t2, eps_fn, max_order=_LD3_ORDER):
    """samplers/ipndm.py sample_simple on the EDM VE schedule (alpha = 1, sigma = t)."""
    buf = []
    for step in range(len(t1) - 1):
        order = min(max_order, step + 1)
        eps = eps_fn(x, t2[step])
        h = torch.log(t1[step]) - torch.log(t1[step + 1])        # lambda_t - lambda_s
        coef = t1[step + 1] * torch.expm1(h)                     # sigma_t * phi_1
        if order == 1:
            x = x - coef * eps
        elif order == 2:
            x = x - coef * (3 * eps - buf[-1]) / 2
        else:
            x = x - coef * (23 * eps - 16 * buf[-1] + 5 * buf[-2]) / 12
        if len(buf) == max_order - 1:
            for k in range(max_order - 2):
                buf[k] = buf[k + 1]
            buf[-1] = eps
        else:
            buf.append(eps)
    return x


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


def distill(nfe, sigma_min, sigma_max, grid, make_batch, inception, info):
    """LD3Trainer.train: the repo's pixel or latent config, + utils.adjust_hyper."""
    import random
    import lpips                                                  # lpips 0.1.4, VGG weights baked in TORCH_HOME
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    steps = int(nfe)
    res, ch = info["img_resolution"], info["img_channels"]        # latent dims for the latent model
    latent, decode = info["latent"], info["decode"]
    prior_bound = round(0.001 * res * res * ch / steps ** 2, 8)
    shift_lr = round(3.0 * 4 / steps, 8)
    lr1, mom1 = 0.005, 0.9
    min_lr1, min_lr2, decay, patient, lr2_patient = 5e-5, 1e-6, 0.8, 5, 5
    shift_decay = 0.5
    n_train, n_valid = 50, 50
    ipndm_order = _LD3_ORDER
    flow = info.get("native") == "flow"
    gits = False
    if flow:                                                      # the repo's text-to-image config, scheduler time
        n_train, n_valid = 25, 25
        lr2 = round(0.001 / steps, 8)
        rounds_v1, rounds_v2, train_bs = 2, 3, 1
        # the scheduler's own time u (before its shift exp(mu) for this step count): sigma = e u / (1 - u)
        e = float(grid(steps, "discrete")[1]) / (steps - 1)
        vp_sigma = lambda u: e * u / (1 - u)
        t_max = sigma_max / (sigma_max + e)
        t_min = sigma_min / (sigma_min + e)
        start = 1.0 + sigma_max                                   # x_T = latent / alpha_T, alpha = 1 - s
        teacher_levels = grid(20, "discrete").to(dev)             # the pipeline's own 20-step schedule
        variant = "bh2"
    elif latent:                                                  # the repo's latent config
        if info.get("conditioning") == "text":                   # the repo's text-to-image config (same model class)
            n_train, n_valid, ipndm_order = 25, 25, 2            # the config's order: 2 -> iPNDM (2M) student
            gits = True                                          # script_stable_diff.sh: --use_gits --match_prior
        lr2 = round(0.001 / steps, 8)
        rounds_v1, rounds_v2, train_bs = 2, 3, 1
        vp_sigma = info["vp_sigma"]
        t_max = float(info["vp_sigma_inv"](torch.tensor(sigma_max)))
        t_min = float(info["vp_sigma_inv"](torch.tensor(sigma_min)))
        start = math.sqrt(1.0 + sigma_max ** 2)                   # VP prior x_T = latent, i.e. latent / alpha_T
        teacher_levels = vp_sigma(torch.linspace(t_max, t_min, 21, device=dev))      # float32, as in LD3
        variant = "bh2"                                           # gen_data: UniPC, 20 steps, time_uniform
    else:                                                         # the repo's pixel config
        lr2 = round(0.1 / steps, 8)
        rounds_v1, rounds_v2, train_bs = 2, 5, 2
        lam_min, lam_max = -math.log(sigma_max), -math.log(sigma_min)
        start = sigma_max
        teacher_levels = torch.exp(-torch.linspace(lam_min, lam_max, 21, device=dev))  # float32, as in LD3
        variant = "bh1"                                           # gen_data: UniPC, 20 steps, logSNR

    def times():
        if latent or flow:
            return _ld3_times_vp(p1, p2, t_max, t_min, vp_sigma)
        return _ld3_times(p1, p2, lam_min, lam_max)

    # Teacher pairs (100): the final teacher sample, decoded for the latent model.
    z, den = make_batch(n_train + n_valid)
    with torch.no_grad():
        if gits:                                                  # gen_data.sh: iPNDM (order 2) on GITS, steps + 1
            gl = _ld3_gits_levels(steps + 1, sigma_min, sigma_max, dev).to(torch.float64)
            tx = _ld3_ipndm(z.to(torch.float64) * start, gl, gl, _ld3_eps(den), ipndm_order)
        else:
            tx = _ld3_unipc_teacher(z.to(torch.float64) * start, teacher_levels, _ld3_eps(den), variant=variant)
        dchunk = 5 if info.get("conditioning") == "text" else 25  # 512 x 512 decodes: smaller chunks
        target = torch.cat([decode(tx[j:j + dchunk].float()) for j in range(0, tx.shape[0], dchunk)]).float()
    loss_fn = lpips.LPIPS(net="vgg", verbose=False).to(dev)
    for q in loss_fn.parameters():
        q.requires_grad_(False)

    p1 = torch.nn.Parameter(torch.ones(steps + 1, device=dev))
    p2 = torch.nn.Parameter(torch.zeros(steps + 1, device=dev))
    opt1 = torch.optim.RMSprop([p1], lr=lr1, momentum=mom1, weight_decay=0.0)
    opt2 = torch.optim.SGD([p2], lr=lr2)
    if gits:                                                      # trainer.py _train_to_match_prior
        prior = info["vp_sigma_inv"](_ld3_gits_levels(steps, sigma_min, sigma_max, dev)).to(dev).float()
        prior = prior.reshape(-1).detach()
        p2.requires_grad_(False)
        loss_time, it_m = float("inf"), 0
        while loss_time > 1e-3:
            opt1.zero_grad()
            opt2.zero_grad()
            loss = (_ld3_time1_vp(p1, t_max, t_min) - prior).pow(2).mean()
            loss_time = float(loss)
            loss.backward()
            opt1.step()
            it_m += 1
            if it_m > 200000:
                raise RuntimeError("match_prior did not converge")
        opt1.zero_grad()
        p2.requires_grad_(True)
    ori = z.detach().clone()
    data = {"train": list(range(n_train)), "valid": list(range(n_train, n_train + n_valid))}
    lat = z.detach().clone()                                      # current (possibly shifted) latents
    st = {"best": float("inf"), "worse": 0, "hit1": 0, "hit2": 0, "round": 0, "it": 0,
          "best_p": None, "best_t": None, "best_lat": None}

    def solve(idx, latents):
        t1, t2 = times()
        vecs = []
        for j in range(0, len(idx), 25):                          # chunks of 25, as the valid loader batches
            sub = idx[j:j + 25]
            x = latents[j:j + 25].reshape(len(sub), ch, res, res).to(torch.float64) * start
            x = _ld3_ipndm(x, t1.to(torch.float64), t2.to(torch.float64),
                           _ld3_eps(den, rows=torch.tensor(sub, device=dev)), ipndm_order)
            img = torch.cat([decode(x[q:q + dchunk].float()) for q in range(0, x.shape[0], dchunk)])
            vecs.append(loss_fn(target[sub].float(), img.float()).reshape(-1))
        return torch.cat(vecs), (t1.detach(), t2.detach())

    def v1():
        return st["round"] < rounds_v1

    def load_best(reload_data):
        p1.data.copy_(st["best_p"][0])
        p2.data.copy_(st["best_p"][1])
        if reload_data:
            lat.copy_(st["best_lat"])

    def examine():
        with torch.no_grad():
            vec, times = solve(data["valid"], lat[data["valid"]])
        loss = vec.mean().item()
        if loss < st["best"]:
            st["best"], st["worse"] = loss, 0
            st["best_p"] = (p1.detach().clone(), p2.detach().clone())
            st["best_t"] = times
            st["best_lat"] = lat.clone()
        else:
            st["worse"] += 1
        if st["worse"] >= patient:
            load_best(reload_data=True)
            st["worse"] = 0
            opt1.param_groups[0]["lr"] = max(decay * opt1.param_groups[0]["lr"], min_lr1)
            if v1():
                if opt1.param_groups[0]["lr"] <= min_lr1:
                    st["hit1"] += 1
            else:
                opt2.param_groups[0]["lr"] = max(decay * opt2.param_groups[0]["lr"], min_lr2)
                if opt2.param_groups[0]["lr"] <= min_lr2:
                    st["hit2"] += 1

    def one_round():
        no_change = True
        if st["round"] > 0:
            load_best(reload_data=False)
            st["worse"] = 0
        examine()
        snap = lat.clone()                                        # both passes read the round's starting data
        for which in ("train", "valid"):
            if which == "valid" and prior_bound == 0.0:
                continue
            p1.requires_grad_(which == "train")
            p2.requires_grad_(which == "train" and not v1())
            order = list(data[which])
            if which == "train":
                order = [order[i] for i in torch.randperm(len(order)).tolist()]
            new_lat = {}
            for b in range(0, len(order), train_bs):
                idx = order[b:b + train_bs]
                lp = torch.nn.Parameter(snap[idx].reshape(len(idx), -1).clone())
                lopt = torch.optim.SGD([lp], lr=shift_lr)
                vec, _ = solve(idx, lp)
                ref = vec.detach().clone()
                vec.mean().backward()
                lopt.step()
                lopt.zero_grad()
                if which == "train":
                    torch.nn.utils.clip_grad_norm_(p1, 1.0)
                    torch.nn.utils.clip_grad_norm_(p2, 1.0)
                    opt1.step()
                    opt1.zero_grad()
                    opt2.step()
                    opt2.zero_grad()
                    st["it"] += 1
                    examine()
                    if st["hit2"] >= lr2_patient:
                        return no_change, True
                with torch.no_grad():                             # _update_latents
                    o = ori[idx].reshape(len(idx), -1)
                    cand = lp.detach().clone()
                    diff = cand - o
                    norm = diff.norm(dim=1, keepdim=True)
                    out = (norm > prior_bound).flatten()
                    cand[out] = o[out] + prior_bound * diff[out] / norm[out]
                    vec2, _ = solve(idx, cand)
                    take = vec2 < ref
                    cur = snap[idx].reshape(len(idx), -1).clone()
                    cur[take] = cand[take]
                    if which == "valid" and int(take.sum()) > 0:
                        no_change = False
                for j, i in enumerate(idx):
                    new_lat[i] = cur[j].reshape(ch, res, res)
            if prior_bound > 0:
                for i, v in new_lat.items():
                    lat[i] = v
        return no_change, False

    while st["round"] < rounds_v1 + rounds_v2:
        no_change, stop = one_round()
        if stop:
            break
        st["round"] += 1
        if no_change and prior_bound > 0:
            shift_lr *= shift_decay
    t1, t2 = st["best_t"]
    out = {"t1": t1.float(), "t2": t2.float(), "start": torch.tensor([start], dtype=torch.float32)}
    if ipndm_order != _LD3_ORDER:
        out["order"] = torch.tensor([float(ipndm_order)])
    return out


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, params):
    """iPNDM (3M; 2M where the config says order 2) on the learned discretisations."""
    order = int(params["order"][0]) if "order" in params else _LD3_ORDER
    with torch.no_grad():
        x = latents.to(torch.float64) * params["start"].to(torch.float64).reshape(())
        t1 = params["t1"].to(torch.float64)
        t2 = params["t2"].to(torch.float64)
        return _ld3_ipndm(x, t1, t2, _ld3_eps(denoise), order).float()
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
