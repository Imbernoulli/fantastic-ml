"""MTEO baseline: multi-layer time-embedding optimisation on a frozen network.

Cai, Wang, Li, Li, Liu, Su, "Three Creates All: You Only Sample 3 Steps",
arXiv:2603.22375 (2026). No code is released (github.com/CyrTus/DI holds a
README only, "Code is on the way", at 45678db0), so this is a port from the
paper: Sec. 3.4-3.5, Algorithm 3 (App. D.3) and Table 15 (App. B.3).

The network weights stay frozen. At step i of a few-step DDIM (Euler) solve,
every block that consumes the time embedding gets its OWN embedding phi_{i,l}
instead of the shared embedding of t_i; the phi are distilled stage-wise
against a high-NFE iPNDM teacher trajectory that passes through the student's
time points. Here a block's embedding is its default embedding plus a learned
offset (`denoise(..., temb=...)`), initialised at zero, i.e. at the vanilla
embedding as in the paper.

Ported from the paper:
* solver -- DDIM (the toolbox's Euler step), the paper's best sampler (Tab. 2,
  8, 13); schedule time_uniform, rho 2 for the pixel models (Tab. 13: the best
  schedule, reported as the main result), rho 1 for LSUN (Tab. 15's "uni / 1");
* teacher -- iPNDM (max order 4) on the same schedule with 22 / 21 / 21 / 25
  points for NFE 3 / 4 / 5 / 6 (Tab. 15), so that every student time point is
  a teacher grid point; the student is matched to the teacher state there;
* training (Algorithm 3) -- stage by stage, for step i the embeddings Phi_i
  are trained by l2 between the student's next state x_{t_{i+1}} (started
  from the student's own optimised state x_{t_i}) and the teacher's; an
  epoch is one pass over the training trajectories in batches of 64; early
  stopping when the relative improvement of the epoch loss stays below eps
  for `patience` = 10 consecutive epochs, at most Emax epochs; no early
  stopping at the last step; eps tightened from eps to eps_min for later
  steps;
* per-dataset settings (Tab. 15): CIFAR-10 / FFHQ lr 2e-2 -> 1e-3, eps 1e-2
  -> 1e-3, Emax 300, 256 trajectories; ImageNet-64 lr 1e-3, eps 1e-2 -> 1e-3,
  Emax 300, 1024 trajectories; LSUN-Bedroom lr 5e-2, eps 5e-3 -> 5e-5, Emax
  150, 256 trajectories; batch 64 everywhere.

Provenance -- deviations (choices the paper leaves unstated, and why):
* the optimiser is not named: Adam (betas 0.9 / 0.999) is used;
* "lr -> lr_min" and "eps -> eps_min" are interpolated geometrically over the
  steps (step 0 gets lr / eps, the last trained step lr_min / eps_min); the
  learning rate is constant within a step;
* Algorithm 3 sets L_pre only at the first epoch; the text defines the
  relative improvement between consecutive checks (Eq. 5), which is used;
* the l2 objective is the mean squared error over the batch (Adam is
  invariant to the scale);
* ImageNet-64 is class-conditional: the paper does not say how its per-layer
  embeddings meet the class embedding; here the offsets are added to the
  block's full embedding (time + class), so the class conditioning stays;
* NFE 10 is outside Tab. 15 (NFE 3-6): teacher of 21 points (20 NFE, the
  table's typical teacher length; 20 = 2 x 10 keeps the student times on
  the teacher grid), other settings as at NFE 6;
* the training latents come from the fitting phase's seed range (the paper
  uses seeds 50000-50255 / 50000-51023), same counts;
* the fitting phase evaluates the fp16 ImageNet-64 ADM in float32
  (`denoise(..., fp32=True)`, EDM's force_fp32; a no-op for the other models):
  through the released fp16 forward the gradients w.r.t. the per-block
  embedding offsets are unusable (the stage losses rise instead of falling),
  while the same port in float32 learns. Sampling keeps the released precision.
The fitted numbers are nfe x (blocks x width) + 1: FFHQ-64 44 x 512 = 22,528
per evaluation, ImageNet-64 36 x 768 = 27,648, LSUN-Bedroom 22 x 896 = 19,712.

Text-to-image flow model (FLUX.2 [klein] base, classifier-free guided): the paper's MS-COCO / Stable-Diffusion
configuration (Tab. 15, DDIM rows: schedule "discrete" rho 1 = the pipeline's own schedule, lr 3e-2 -> 2e-2, eps
1e-2 -> 1e-3, patience 10, Emax 200 -> 50 as a labelled deviation, 256 trajectories, batch 64, DPM-Solver++(2M)
teacher) with App. E.1's extension for guided text-to-image models: the "unconditional_condition" embedding of
every step (here the empty-prompt text embedding of the guided evaluation, 512 x 7680, through `denoise(...,
uncond=)`) is optimised jointly with the step's time embeddings (`temb=` on the 4 modules that consume FLUX.2's
time embedding). Choices: the teacher has the smallest multiple of nfe >= 21 steps (Tab. 15 lists 21-25 teacher
steps for its 4-7 student steps; the multiple keeps every student level on the teacher grid), on the pipeline
schedule refined with the student's own shift; micro-batches of 4 (the 4B model's backward). Fitted numbers: nfe x
(4 x 3072 + 512 x 7680) + 1.




Text-to-image latent U-Net (Stable Diffusion v1.5, guided at 7.5 -- the model of Tab. 15's
MS-COCO rows): the same configuration as written, Emax 200 (no deviation): DDIM on the
model's `discrete` schedule (rho 1), lr 3e-2 -> 2e-2, eps 1e-2 -> 1e-3, patience 10,
256 trajectories, batch 64 (micro-batches of 16), DPM-Solver++(2M) teacher on the
stride-times finer discrete grid (smallest multiple of nfe >= 21 steps: 25 at nfe 5, 24
at nfe 8; time-uniform, so every student level is a teacher level), App. E.1's per-step
unconditional embedding (77 x 768) jointly with the time embeddings of the U-Net's 22
ResBlocks (22 x 1280). Fitted numbers: nfe x (22 x 1280 + 77 x 768) + 1 = 436,481 at
nfe 5, 698,369 at nfe 8.
"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''_MTEO_TEACHER = {3: 21, 4: 20, 5: 20, 6: 24}   # teacher intervals (Tab. 15: 22 / 21 / 21 / 25 points)


def _mteo_cfg(info):
    """Table 15 of the paper, per dataset."""
    if info["latent"]:                                               # unconditional latent
        return dict(rho=1.0, lr=5e-2, lr_min=5e-2, eps=5e-3, eps_min=5e-5, emax=150, n_train=256, micro=16)
    if info["label_dim"]:                                            # class-conditional pixel
        return dict(rho=2.0, lr=1e-3, lr_min=1e-3, eps=1e-2, eps_min=1e-3, emax=300, n_train=1024, micro=64)
    return dict(rho=2.0, lr=2e-2, lr_min=1e-3, eps=1e-2, eps_min=1e-3, emax=300, n_train=256, micro=64)


def _mteo_geo(a, b, i, n):
    return a if n <= 1 else a * (b / a) ** (i / (n - 1))


def _mteo_temb(names, phi):
    return {name: phi[j] for j, name in enumerate(names)}


def _mteo_teacher(z, idx, den, t_t, stride, n_out):
    """iPNDM (max order 4) on t_t; returns the states at every `stride`-th level."""
    x = z[idx] * t_t[0]
    out = [x]
    buf = []
    for k, (t_cur, t_next) in enumerate(zip(t_t[:-1], t_t[1:])):
        d = (x - den(x, t_cur, rows=idx, fp32=True)) / t_cur
        order = min(4, len(buf) + 1)
        if order == 1:
            x = x + (t_next - t_cur) * d
        elif order == 2:
            x = x + (t_next - t_cur) * (3 * d - buf[-1]) / 2
        elif order == 3:
            x = x + (t_next - t_cur) * (23 * d - 16 * buf[-1] + 5 * buf[-2]) / 12
        else:
            x = x + (t_next - t_cur) * (55 * d - 59 * buf[-1] + 37 * buf[-2] - 9 * buf[-3]) / 24
        buf = (buf + [d])[-3:]
        if (k + 1) % stride == 0:
            out.append(x)
    assert len(out) == n_out
    return torch.stack(out, 1)


# ---- text-to-image flow model: the paper's text-to-image configuration (Tab. 15) + App. E.1 ----
def _mteo_flow_teacher_levels(lv, stride, smin, smax):
    """The pipeline schedule `stride` times finer with the student's own shift (student levels on it)."""
    n = len(lv) - 1
    e = float(lv[1]) / (n - 1)
    tot = stride * n
    out = [float(lv[0])] + [min(smax, max(smin, e * (1 - j / tot) / (j / tot))) for j in range(1, tot)]
    out.append(float(lv[-1]))
    return torch.tensor(out, dtype=lv.dtype, device=lv.device)


def _mteo_flow_teacher(z, idx, den, t_t, stride):
    """DPM-Solver++(2M) (the text-to-image rows' teacher), data prediction; states at every stride-th level."""
    x = z[idx] * t_t[0]
    out, prev = [x], None
    for k, (tc, tn) in enumerate(zip(t_t[:-1], t_t[1:])):
        D = den(x, tc, rows=idx)
        if prev is None:
            Dh = D
        else:
            D1, t1 = prev
            h, h0 = torch.log(tc / tn), torch.log(t1 / tc)
            Dh = D + (D - D1) * h / (2 * h0)
        prev = (D, tc)
        x = (tn / tc) * x + (1 - tn / tc) * Dh
        if (k + 1) % stride == 0:
            out.append(x)
    return torch.stack(out, 1)


def _mteo_flow_distill(nfe, sigma_min, sigma_max, grid, make_batch, unet=False):
    # Flow model: Emax 50 instead of Tab. 15's 200, a LABELLED DEVIATION: at 200 epochs per stage
    # the full fit on the 4B model at nfe 8 / 16 exceeds the
    # fitting budget. The guided latent U-Net (the model class of Tab. 15's text-to-image rows): Emax 200.
    lr0, lr1, eps0, eps1, emax, n_train, bs, micro = 3e-2, 2e-2, 1e-2, 1e-3, 50, 256, 64, 4
    if unet:
        emax, micro = 200, 16
    z, den = make_batch(n_train)
    dev = z.device
    names = list(den.temb_names())
    width = den.temb_names()[names[0]]
    ushape = den.uncond_shape()
    t_s = grid(nfe, "discrete")
    stride = -(-21 // nfe)                                 # teacher steps: the smallest multiple of nfe >= 21
    if unet:   # time-uniform VP time: the stride-times finer discrete grid contains the student's levels
        t_t = grid(stride * nfe, "discrete")
    else:
        t_t = _mteo_flow_teacher_levels(t_s, stride, sigma_min, sigma_max)
    with torch.no_grad():
        teach = torch.cat([_mteo_flow_teacher(z, torch.arange(j, min(j + micro, n_train), device=dev), den, t_t,
                                              stride) for j in range(0, n_train, micro)])
    x_cur = teach[:, 0].clone()
    out = {}
    gen = torch.Generator(device="cpu").manual_seed(0)
    for i in range(nfe):
        t_cur, t_next = t_s[i], t_s[i + 1]
        phi = torch.nn.Parameter(torch.zeros(len(names), width, device=dev))
        unc = torch.nn.Parameter(torch.zeros(*ushape, device=dev))          # App. E.1: per-step uncond embedding
        lr = _mteo_geo(lr0, lr1, i, nfe)
        eps = _mteo_geo(eps0, eps1, i, max(nfe - 1, 1))
        opt = torch.optim.Adam([phi, unc], lr=lr, betas=(0.9, 0.999))
        prev, patience, epoch = None, 0, 0
        last = i == nfe - 1
        while epoch < emax and (last or patience < 10):
            perm = torch.randperm(n_train, generator=gen).to(dev)
            tot = 0.0
            for j in range(0, n_train, bs):
                b = perm[j:j + bs]
                opt.zero_grad(set_to_none=True)
                for m in range(0, len(b), micro):
                    bb = b[m:m + micro]
                    xb = x_cur[bb]
                    d = (xb - den(xb, t_cur, rows=bb, temb=_mteo_temb(names, phi), uncond=unc)) / t_cur
                    x_next = xb + (t_next - t_cur) * d
                    loss = torch.nn.functional.mse_loss(x_next, teach[bb, i + 1], reduction="sum") / (
                        len(b) * x_next[0].numel())
                    loss.backward()
                    tot += float(loss) * len(b)
                opt.step()
            cur = tot / n_train
            if prev is not None:
                patience = patience + 1 if (prev - cur) / max(prev, 1e-12) < eps else 0
            prev = cur
            epoch += 1
            print(f"MTEO step {i} epoch {epoch}: loss {cur:.6g}", flush=True)
        print(f"MTEO step {i}: epochs {epoch} loss {prev:.6g} lr {lr:.2e} eps {eps:.1e}", flush=True)
        with torch.no_grad():
            nxt = []
            for j in range(0, n_train, micro):
                b = torch.arange(j, min(j + micro, n_train), device=dev)
                xb = x_cur[b]
                d = (xb - den(xb, t_cur, rows=b, temb=_mteo_temb(names, phi.detach()), uncond=unc.detach())) / t_cur
                nxt.append(xb + (t_next - t_cur) * d)
            x_cur = torch.cat(nxt)
        out["phi%d" % i] = phi.detach()
        out["unc%d" % i] = unc.detach()
    out["rho"] = torch.tensor([1.0])
    return out


def distill(nfe, sigma_min, sigma_max, grid, make_batch, inception, info):
    """Algorithm 3: stage-wise distillation of the per-step, per-block embeddings."""
    if info["native"] == "flow":
        return _mteo_flow_distill(nfe, sigma_min, sigma_max, grid, make_batch)
    if info["conditioning"] == "text":                     # guided latent U-Net: Tab. 15 text-to-image rows + App. E.1
        return _mteo_flow_distill(nfe, sigma_min, sigma_max, grid, make_batch, unet=True)
    c = _mteo_cfg(info)
    n_train, bs = c["n_train"], 64
    z, den = make_batch(n_train)
    dev = z.device
    names = list(den.temb_names())
    widths = den.temb_names()
    t_s = grid(nfe, "time_uniform", c["rho"])
    T = _MTEO_TEACHER.get(nfe, -(-20 // nfe) * nfe)     # else the smallest multiple of nfe >= 20 (every level on the grid)
    stride = T // nfe
    t_t = grid(T, "time_uniform", c["rho"])
    with torch.no_grad():
        teach = torch.cat([_mteo_teacher(z, torch.arange(j, min(j + bs, n_train), device=dev), den, t_t,
                                         stride, nfe + 1) for j in range(0, n_train, bs)])
    x_cur = teach[:, 0].clone()
    phis = []
    gen = torch.Generator(device="cpu").manual_seed(0)
    for i in range(nfe):
        t_cur, t_next = t_s[i], t_s[i + 1]
        phi = torch.nn.Parameter(torch.zeros(len(names), widths[names[0]], device=dev))
        lr = _mteo_geo(c["lr"], c["lr_min"], i, nfe)
        eps = _mteo_geo(c["eps"], c["eps_min"], i, max(nfe - 1, 1))
        opt = torch.optim.Adam([phi], lr=lr, betas=(0.9, 0.999))
        prev, patience, epoch = None, 0, 0
        last = i == nfe - 1
        while epoch < c["emax"] and (last or patience < 10):
            perm = torch.randperm(n_train, generator=gen).to(dev)
            tot = 0.0
            for j in range(0, n_train, bs):
                b = perm[j:j + bs]
                opt.zero_grad(set_to_none=True)
                for m in range(0, len(b), c["micro"]):
                    bb = b[m:m + c["micro"]]
                    xb = x_cur[bb]
                    d = (xb - den(xb, t_cur, rows=bb, temb=_mteo_temb(names, phi), fp32=True)) / t_cur
                    x_next = xb + (t_next - t_cur) * d
                    loss = torch.nn.functional.mse_loss(x_next, teach[bb, i + 1], reduction="sum") / (
                        len(b) * x_next[0].numel())
                    loss.backward()
                    tot += float(loss) * len(b)
                opt.step()
            cur = tot / n_train
            if prev is not None:
                patience = patience + 1 if (prev - cur) / max(prev, 1e-12) < eps else 0
            prev = cur
            epoch += 1
        print(f"MTEO step {i}: epochs {epoch} loss {prev:.6g} lr {lr:.2e} eps {eps:.1e}", flush=True)
        with torch.no_grad():
            nxt = []
            for j in range(0, n_train, bs):
                b = torch.arange(j, min(j + bs, n_train), device=dev)
                xb = x_cur[b]
                d = (xb - den(xb, t_cur, rows=b, temb=_mteo_temb(names, phi.detach()), fp32=True)) / t_cur
                nxt.append(xb + (t_next - t_cur) * d)
            x_cur = torch.cat(nxt)
        phis.append(phi.detach())
    out = {"phi%d" % i: p for i, p in enumerate(phis)}
    out["rho"] = torch.tensor([c["rho"]])
    return out


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, params):
    """DDIM with the distilled per-step, per-block embeddings."""
    names = list(denoise.temb_names())
    if "unc0" in params:                                   # text-to-image model: + per-step uncond embedding
        t = grid(nfe, "discrete")
        x = latents * t[0]
        with torch.no_grad():
            for i in range(nfe):
                d = (x - denoise(x, t[i], temb=_mteo_temb(names, params["phi%d" % i]),
                                 uncond=params["unc%d" % i])) / t[i]
                x = x + (t[i + 1] - t[i]) * d
        return x
    t = grid(nfe, "time_uniform", float(params["rho"][0]))
    x = latents * t[0]
    with torch.no_grad():
        for i in range(nfe):
            d = (x - denoise(x, t[i], temb=_mteo_temb(names, params["phi%d" % i]))) / t[i]
            x = x + (t[i + 1] - t[i]) * d
    return x
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
