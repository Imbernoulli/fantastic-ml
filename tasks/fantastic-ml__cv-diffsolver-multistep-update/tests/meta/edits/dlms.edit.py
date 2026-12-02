"""DLMS baseline: distilled linear multistep solver with a designer network.

Liang, Fang, Chen, Wang, "Linear Multistep Solver Distillation for Fast Sampling
of Diffusion Models", ICLR 2025 (OpenReview vkOFOUDLTn; proceedings
520fa95508d43d4c5bdfc966c05aff45). No code is released, so this is a port from
the paper (Sec. 3, Algorithms 1-2, App. B) with every unstated choice listed.

Solver (Eq. 8-9, data prediction, EDM noise schedule alpha = 1, sigma = t):
    D_n = sum_{k=1..q} a_k x_theta(x_{n-k}, s_{n-k} t_{n-k}),  sum_k a_k = 1,
    x_n = (t_n / t_{n-1}) x_{n-1} + (1 - t_n / t_{n-1}) D_n,
with q = min(n, p). A designer network g_phi(h_{n-1}, t_{n-1}, n-1) -- the
channel-mean-pooled bottleneck feature of the evaluation at x_{n-1} plus
embeddings of the time and the step index, through fully connected layers
(Fig. 2; "modified from AMED-Plugin", App. A) -- outputs, per trajectory and
step, the coefficients {a_k}, the next time t_n and the next time scaling s_n.
Analytical first step (Sec. 3.3): x_theta(x_{t0}) = 0 and h_{t0} = 0, so the
network is first evaluated at t_1: levels t_0 .. t_N with N = nfe + 1 cost nfe
evaluations (at t_1 .. t_{N-1}).

Training (Algorithm 1): per trajectory the student follows its own adaptive
times; at step n the predictions for step n-1 (from h_{n-2}) and step n (from
h_{n-1}) are applied from the detached state x_{n-2}, the loss is the distance
between x_n and the teacher state at the student's t_n, with stop-gradients on
t_n, on the buffer and on t_{n-1} after the step, exactly as Algorithm 1 lists.
The teacher (DPM-Solver++) integrates from its own previous state between the
student's times with M interpolation steps. The last step's distance is the
Inception distance on the pixel models (Sec. 3.3, "Inception distance at the
final step"); latent models keep the square distance there. Initialisation
(Sec. 3.3, 4.1): PLMS (iPNDM) coefficients, the uniform time schedule (Ho et al.
2020), time scaling 1. Adam, lr 5e-3. EMA with half-lives 1, 2 and 3 kimg, the
best of the four parameter sets kept.

Per-model settings (App. B): EDM pixel models p = 4, M = 4, 20k trajectories;
LSUN-Bedroom LDM p = 3, M = 1, 10k trajectories; Stable Diffusion (the paper's
text-to-image recipe, used for the guided text-to-image flow model here) p = 2,
M = 1, 5k trajectories. Schedules: the EDM models' time-uniform grid (the
harness's "time_uniform"), the latent models' own discrete grid (LDM uniform t;
the flow pipeline's schedule).

Provenance -- deviations (choices the paper leaves unstated):
* designer network: AMED-Plugin's predictor body (8-channel positional
  embeddings through one shared 8 -> 8 layer, the 8 x 8 channel-mean bottleneck
  through 64 -> 128 -> 4), inputs = embeddings of t_{n-1} and of the step index
  n-1 plus the 4 bottleneck features, one linear head with p + 2 outputs;
  ~9.0k weights at p = 4 (the paper: "approximately 9k");
* output parameterisation, chosen so that zero outputs reproduce the
  initialisation exactly (the paper initialises "by setting the output biases";
  the head's weights start at zero, its bias at zero): a = PLMS(q) + delta with
  sum(delta) = 0 (delta_1 = -sum of the others); t_n = t_{n-1}^(1 - r)
  sigma_min^r with r = sigmoid(logit(r0_n) + o_t), r0_n the uniform grid's own
  ratio at step n; s_n = 1 + 0.2 (2 sigmoid(o_s) - 1) (AMED's bounded time
  scale with bound 0.2); the last level is sigma_min;
* teacher: DPM-Solver++(2M) (data prediction, multistep; the order the
  paper's guided results use) on a uniform-logSNR sub-grid of M + 1 intervals
  between consecutive student times (per trajectory), its history continuing
  across intervals, first order on the last sub-step when the whole solve has
  fewer than 15 steps (the toolbox's lower_order_final rule);
* distance: mean squared error; Inception distance = mean squared error of
  Inception-v3 pool features of ((x + 1) 127.5).clamp(0, 255);
* batch: 64 trajectories per update (pixel), 16 (LSUN), 8 (text-to-image, in
  micro-batches of 4); EMA selection by the final-step distance of the full
  sampler (Algorithm 2) to the teacher on held-out fitting trajectories (256 /
  64 / 16), since the paper's FID-based selection needs data the fitting phase
  does not have;
* bottleneck of the flow transformer: its image-token stream after the
  double-stream blocks, channel mean average-pooled to 8 x 8 (as AMED's port).

Published: CIFAR-10 / FFHQ / ImageNet-64 / LSUN at NFE 4: 4.52 / 9.63 / 10.07 /
8.20; MS-COCO (SD v1.5) NFE 5: 12.52 (App. C, Table 5).
"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''import torch.nn.functional as _F

_DL_HID, _DL_EMB, _DL_BOT_IN, _DL_BOT_OUT = 128, 8, 64, 4
_DL_LR, _DL_HALF_LIVES, _DL_STIME = 5e-3, (1, 2, 3), 0.2
_DL_PLMS = {1: [1.0], 2: [1.5, -0.5], 3: [23 / 12, -16 / 12, 5 / 12], 4: [55 / 24, -59 / 24, 37 / 24, -9 / 24]}


def _dl_cfg(info):
    """App. B: order p, interpolation steps M, trajectories, schedule; batch / micro-batch / held-out (ours)."""
    if info["native"] == "flow":
        return dict(p=2, m=1, n_traj=5000, sched="discrete", batch=8, micro=4, held=16)
    if info["latent"]:
        return dict(p=3, m=1, n_traj=10000, sched="discrete", batch=16, micro=16, held=64)
    return dict(p=4, m=4, n_traj=20000, sched="time_uniform", batch=64, micro=64, held=256)


def _dl_init(shape, mode, fin, fout, gen):
    if mode == "xavier_uniform":
        return math.sqrt(6 / (fin + fout)) * (torch.rand(*shape, generator=gen) * 2 - 1)
    return math.sqrt(1 / fin) * torch.randn(*shape, generator=gen)


class _DlLinear(torch.nn.Module):
    def __init__(self, fin, fout, gen, mode="kaiming_normal", zero=False):
        super().__init__()
        w = torch.zeros(fout, fin) if zero else _dl_init([fout, fin], mode, fin, fout, gen)
        self.weight = torch.nn.Parameter(w)
        self.bias = torch.nn.Parameter(torch.zeros(fout))

    def forward(self, x):
        return x @ self.weight.t() + self.bias


def _dl_pos(x, ch=_DL_EMB, max_positions=10000):
    freqs = torch.arange(ch // 2, dtype=torch.float32, device=x.device) / (ch // 2 - 1)
    freqs = (1 / max_positions) ** freqs
    x = x.reshape(-1).float().ger(freqs)
    e = torch.cat([x.cos(), x.sin()], dim=1)
    return e.reshape(e.shape[0], 2, -1).flip(1).reshape(*e.shape)


class _DlNet(torch.nn.Module):
    """Designer network g_phi(h, t, n) -> raw outputs [B, p + 2]."""

    def __init__(self, p, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.p = p
        self.map_layer0 = _DlLinear(_DL_EMB, _DL_EMB, gen, mode="xavier_uniform")
        self.enc_layer0 = _DlLinear(_DL_BOT_IN, _DL_HID, gen)
        self.enc_layer1 = _DlLinear(_DL_HID, _DL_BOT_OUT, gen)
        self.head = _DlLinear(2 * _DL_EMB + _DL_BOT_OUT, p + 2, gen, zero=True)

    def forward(self, h, t, n):
        b = h.shape[0]
        et = _F.silu(self.map_layer0(_dl_pos(t.expand(b))))
        en = _F.silu(self.map_layer0(_dl_pos(torch.full((b,), float(n), device=h.device))))
        z = self.enc_layer1(_F.silu(self.enc_layer0(h.reshape(b, -1).float())))
        return self.head(torch.cat([z, et, en], dim=1))


def _dl_pool(feat, b, dev):
    if feat is None:
        return torch.zeros(b, 8, 8, device=dev)
    enc = feat.float().mean(dim=1)
    if enc.shape[-1] != 8:
        enc = _F.adaptive_avg_pool2d(enc[:, None], 8)[:, 0]
    return enc.detach()


def _dl_decode(out, n, q, t_prev, r0, smin, last):
    """Raw head outputs -> (coefficients [B, q], t_n [B], s_n [B]) around PLMS / the uniform grid / 1."""
    base = torch.tensor(_DL_PLMS[q], device=out.device)
    d = out[:, :q]
    d = torch.cat([-(d[:, 1:].sum(dim=1, keepdim=True)), d[:, 1:]], dim=1) if q > 1 else d * 0
    a = base + d
    if last:
        t_n = torch.full_like(t_prev, smin)
    else:
        r = torch.sigmoid(math.log(r0 / (1 - r0)) + out[:, -2])
        t_n = t_prev ** (1 - r) * smin ** r
    s_n = 1 + _DL_STIME * (2 * torch.sigmoid(out[:, -1]) - 1)
    return a, t_n, s_n


def _dl_phi(x, t_prev, t_n, a, Q):
    """Eq. 8-9 (alpha = 1, sigma = t): exponential-integrator step with D = sum a_k Q[-k]."""
    D = sum(a[:, k].reshape(-1, 1, 1, 1) * Q[-1 - k] for k in range(a.shape[1]))
    ratio = (t_n / t_prev).reshape(-1, 1, 1, 1)
    return ratio * x + (1 - ratio) * D


def _dl_ratios(levels, smin):
    lv = [float(v) for v in levels]
    return [None] + [min(max(math.log(lv[i - 1] / lv[i]) / math.log(lv[i - 1] / smin), 1e-4), 1 - 1e-4)
                     for i in range(1, len(lv))]


def _dl_sample_path(net, z, levels, den, p, smin, features=True):
    """Algorithm 2 (AFS): per-trajectory adaptive times; returns x_N."""
    b, dev = z.shape[0], z.device
    r0 = _dl_ratios(levels, smin)
    N = len(levels) - 1
    t_prev = torch.full((b,), float(levels[0]), device=dev)
    x = z * levels[0]
    Q, h = [torch.zeros_like(x)], torch.zeros(b, 8, 8, device=dev)
    for n in range(1, N + 1):
        q = min(n, p)
        a, t_n, s_n = _dl_decode(net(h, t_prev, n - 1), n, q, t_prev, r0[n], smin, n == N)
        x = _dl_phi(x, t_prev, t_n, a, Q)
        if n < N:
            D, feat = den(x, s_n * t_n, features=True)
            Q, h = (Q + [D])[-p:], _dl_pool(feat, b, dev)
        t_prev = t_n
    return x


def _dl_teacher_step(x, t_from, t_to, den, m, hist, final_low):
    """DPM-Solver++(2M) (data prediction) from t_from to t_to with M interpolation steps, uniform in
    logSNR, per-row times; the multistep history `hist` continues across the student's intervals."""
    lam0, lam1 = -t_from.log(), -t_to.log()
    ts = [torch.exp(-(lam0 + (lam1 - lam0) * j / (m + 1))) for j in range(m + 2)]
    for j in range(m + 1):
        tc, tn = ts[j], ts[j + 1]
        D = den(x, tc)
        r = (tn / tc).reshape(-1, 1, 1, 1)
        if not hist or (final_low and j == m):
            Dh = D
        else:
            D1, t1 = hist[-1]
            h = (tc / tn).log().reshape(-1, 1, 1, 1)
            h0 = (t1 / tc).log().reshape(-1, 1, 1, 1)
            Dh = D + (D - D1) * h / (2 * h0)
        hist[:] = [(D, tc)]
        x = r * x + (1 - r) * Dh
    return x


def distill(nfe, sigma_min, sigma_max, grid, make_batch, inception, info):
    """Algorithm 1 with EMA (half-lives 1 / 2 / 3 kimg) and selection of the best parameter set."""
    c = _dl_cfg(info)
    p, m = c["p"], c["m"]
    N = int(nfe) + 1                                   # AFS: evaluations at t_1 .. t_{N-1}
    levels = grid(N, c["sched"])
    smin = float(levels[-1])
    r0 = _dl_ratios(levels, smin)
    pix = not info["latent"]
    dev = levels.device
    net = _DlNet(p).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=_DL_LR)
    emas = {hl: {k: v.detach().clone() for k, v in net.state_dict().items()} for hl in _DL_HALF_LIVES}

    def dist(xs, xt, final):
        if final and pix:
            fs = inception(((xs + 1) * 127.5).clamp(0, 255))
            with torch.no_grad():
                ft = inception(((xt + 1) * 127.5).clamp(0, 255))
            return _F.mse_loss(fs, ft)
        return _F.mse_loss(xs.float(), xt.float())

    seen = 0
    while seen < c["n_traj"]:
        opt.zero_grad(set_to_none=True)
        for _ in range(c["batch"] // c["micro"]):
            z, den = make_batch(c["micro"])
            b = z.shape[0]
            t_prev2 = torch.full((b,), float(levels[0]), device=dev)        # t_{n-2}
            x2 = z * levels[0]                                              # x_{n-2} (detached)
            xt = x2.clone()                                                 # teacher state
            Q, h2 = [torch.zeros_like(x2)], torch.zeros(b, 8, 8, device=dev)
            thist = []
            low = (m + 1) * N < 15                                        # toolbox lower_order_final rule
            for n in range(2, N + 1):
                q1 = min(n - 1, p)
                a1, t1, s1 = _dl_decode(net(h2, t_prev2, n - 2), n - 1, q1, t_prev2, r0[n - 1], smin, False)
                x1 = _dl_phi(x2, t_prev2, t1, a1, Q)                       # x_{n-1}
                D1, feat = den(x1, s1 * t1, features=True)
                Qn = (Q + [D1])[-p:]
                h1 = _dl_pool(feat, b, dev)
                q = min(n, p)
                a, tn, _ = _dl_decode(net(h1, t1, n - 1), n, q, t1, r0[n], smin, n == N)
                tn = tn.detach()
                xn = _dl_phi(x1, t1, tn, a, Qn)
                with torch.no_grad():
                    if n == 2:
                        xt = _dl_teacher_step(xt, t_prev2, t1.detach(), den, m, thist, False)
                    xt = _dl_teacher_step(xt, t1.detach(), tn, den, m, thist, low and n == N)
                loss = dist(xn, xt, n == N) / (c["batch"] // c["micro"])
                loss.backward()
                Q = [v.detach() for v in Qn]
                t_prev2, x2, h2 = t1.detach(), x1.detach(), h1
        opt.step()
        seen += c["batch"]
        with torch.no_grad():
            for hl, e in emas.items():
                beta = 0.5 ** (c["batch"] / (hl * 1000.0))
                for k, v in net.state_dict().items():
                    e[k].mul_(beta).add_(v.detach(), alpha=1 - beta)
    # selection among {raw, EMA 1/2/3 kimg} on held-out fitting trajectories (full sampler vs teacher)
    cands = {"raw": {k: v.detach().clone() for k, v in net.state_dict().items()}}
    cands.update({f"ema{hl}": e for hl, e in emas.items()})
    z, den = make_batch(c["held"])
    with torch.no_grad():
        xt, th = z * levels[0], []
        for i in range(N):
            xt = _dl_teacher_step(xt, levels[i].expand(z.shape[0]), levels[i + 1].expand(z.shape[0]), den,
                                  4 * m + 3, th, False)
        best, best_v = None, None
        for name, sd in cands.items():
            net.load_state_dict(sd)
            v = 0.0
            for j in range(0, z.shape[0], c["micro"]):
                sl = slice(j, j + c["micro"])
                rows = torch.arange(j, min(j + c["micro"], z.shape[0]), device=dev)
                dsub = (lambda rr: (lambda xx, tt, features=False: den(xx, tt, rows=rr, features=features)))(rows)
                xs = _dl_sample_path(net, z[sl], levels, dsub, p, smin)
                v += float(dist(xs, xt[sl], True)) * xs.shape[0]
            print(f"SETUP DLMS candidate {name}: held-out final distance {v / z.shape[0]:.6g}", flush=True)
            if best_v is None or v < best_v:
                best, best_v = name, v
    print(f"SETUP DLMS selected {best}", flush=True)
    out = {k.replace(".", "__"): v.detach().float() for k, v in cands[best].items()}
    out["dl_levels"] = levels.detach().float()
    out["dl_p"] = torch.tensor([float(p)])
    return out


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, params):
    """Algorithm 2 with the distilled designer network."""
    p = int(params["dl_p"][0])
    net = _DlNet(p).to(latents.device)
    net.load_state_dict({k.replace("__", "."): v for k, v in params.items() if not k.startswith("dl_")})
    net.eval().requires_grad_(False)
    levels = params["dl_levels"].to(latents.device)
    with torch.no_grad():
        return _dl_sample_path(net, latents, levels, denoise, p, float(levels[-1]))
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
