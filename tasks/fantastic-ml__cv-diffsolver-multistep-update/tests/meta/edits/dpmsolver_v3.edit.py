"""DPM-Solver-v3 (reported control, not a scoring anchor).

Zheng, Lu, Chen, Zhu, "DPM-Solver-v3: Improved Diffusion ODE Solver with
Empirical Model Statistics", NeurIPS 2023, arXiv:2310.13268; official code
thu-ml/DPM-Solver-v3 @ b615d707.

A multistep exponential integrator whose linear part and parameterisation are
fitted to the model: per-dimension statistics l, s, b (the EMS) on a fine
logSNR grid define the integrating factor and the "g" function the predictor
extrapolates; a corrector (UniC-style) reuses each new evaluation.

Ported from codebases/edm/samplers/dpm_solver_v3.py (class `DPM_Solver_v3`:
`weighted_cumsumexp_trapezoid` integrals L, S, I, B, C; index snapping
`convert_to_indexes` / `convert_to_timesteps`; `get_g`;
`compute_exponential_coefficients_high_order`; `compute_high_order_derivatives`
(exact and pseudo); `multistep_predictor_update`; `multistep_corrector_update`;
`sample`) with the EDM noise schedule (codebases/edm/samplers/utils.py
`NoiseScheduleEDM`: alpha = 1, sigma = t, lambda = -log t) and the noise
prediction (x - D(x; t)) / t (`model_wrapper`), float64 state as in
codebases/edm/sample.py.

Settings, per model:
* pixel models: codebases/edm/sample.py + sample.sh -- uniform logSNR steps,
  order 3, pseudo-order predictor when steps <= 5, corrector when steps <= 6
  (non-pseudo), lower_order_final; steps = nfe (every step one evaluation, the
  corrector reuses it);
* latent model: codebases/stable-diffusion (ldm/models/diffusion/dpm_solver_v3/
  sampler.py, txt2img.py with scale 0) -- time-uniform steps in the model's VP
  time (the harness's "discrete" grid at rho 1), order 3, non-pseudo predictor,
  pseudo corrector, corrector on, lower_order_final.

The EMS come from the harness's fixed estimator (`sample(..., ems=...)`; see
taskrt_ems.py): the official estimator's formulas on N = 120 logSNR timesteps.

Provenance -- deviations (both in the statistics, fixed before
measuring): (1) the EMS datapoints are K samples of the model (200-step
DPM-Solver++), the paper's own definition of x_lambda ~ p^theta_lambda (Sec. 3.4),
where the official runs use training images (no dataset is available here);
(2) every model uses (N, K) = (120, 1024), the paper's Latent-Diffusion
configuration; its EDM runs used (1200, 1024) below 10 NFE and (120, 4096)
above, which at run time cost 1.5-2.5 GPU-h per setting; its ablation (Tab. 8)
finds N the less important of the two. (3) statistics of fp16 networks are
estimated with the network in fp32. The sampler itself is
faithful. ImageNet-64 (class-conditional EDM) has no paper configuration; the
EDM codebase settings are used.

Text-to-image flow model (FLUX.2 [klein] base, guided): the
stable-diffusion codebase's guided configuration (codebases/stable-diffusion/
ldm/models/diffusion/dpm_solver_v3/sampler.py: classifier-free guidance -> ORDER = 2,
p_pseudo False, c_pseudo True, lower_order_final; txt2img.py: use_corrector =
scale < 5.0, on at the model's CFG 4.0; skip_type time_uniform = the pipeline's own
schedule, the harness's "discrete" grid). The EMS are the guided model's statistics
on guided datapoints, as the paper does for Stable Diffusion (App. D.5).

Text-to-image latent U-Net (Stable Diffusion v1.5, guided at 7.5): the stable-diffusion
codebase's own model class -- the same guided configuration (ORDER = 2, p_pseudo False,
c_pseudo True, lower_order_final, time-uniform steps = the harness's "discrete" grid)
with txt2img.py's use_corrector = scale < 5.0, i.e. OFF at the model's CFG 7.5. EMS:
the paper's Stable-Diffusion estimate (N = 250, K = 1024 guided model samples,
200-step DPM-Solver++ datapoints; taskrt_ems TEXT_UNET_CONFIG).
"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''def _v3_cumsumexp(a, x, b, cumsum=True):
    """weighted_cumsumexp_trapezoid: integral of b * e^a dx along dim 0 (y_0 = 0)."""
    a_max = torch.amax(a, dim=0, keepdim=True)
    tmp = torch.exp(a - a_max) if b is None else b * torch.exp(a - a_max)
    out = 0.5 * (x[1:] - x[:-1]) * (tmp[1:] + tmp[:-1])
    if not cumsum:
        return torch.sum(out, dim=0) * torch.exp(a_max[0])
    out = torch.cumsum(out, dim=0) * torch.exp(a_max)
    return torch.cat([torch.zeros_like(out[:1]), out], dim=0)


class _DPMv3:
    def __init__(self, ems, steps, timesteps_sigma):
        dev = ems["l"].device
        l = ems["l"].to(torch.float64)
        s = ems["s"].to(torch.float64)
        b = ems["b"].to(torch.float64)
        self.statistics_steps = l.shape[0] - 1
        ts = ems["lambdas"].to(device=dev, dtype=torch.float64).reshape(-1, 1, 1, 1)
        self.ts = ts
        self.lambda_T, self.lambda_0 = float(ts[0]), float(ts[-1])
        z, o = torch.zeros_like(l), torch.ones_like(l)
        L = _v3_cumsumexp(z, ts, l)
        S = _v3_cumsumexp(z, ts, s)
        I = _v3_cumsumexp(L + S, ts, o)
        B = _v3_cumsumexp(-S, ts, b)
        C = _v3_cumsumexp(L + S, ts, B)
        self.l, self.s, self.b, self.L, self.S, self.I, self.B, self.C = l, s, b, L, S, I, B, C
        self.steps = steps
        lam = -torch.log(timesteps_sigma.to(torch.float64))
        self.indexes = list((self.statistics_steps * (lam - self.lambda_T) / (self.lambda_0 - self.lambda_T))
                            .round().cpu().numpy().astype(np.int64))
        lam_idx = self.lambda_T + (self.lambda_0 - self.lambda_T) * torch.tensor(
            [float(i) for i in self.indexes], device=dev, dtype=torch.float32) / self.statistics_steps
        self.timesteps = torch.exp(-lam_idx).to(torch.float64)                # inverse_lambda (EDM)
        self.exp_coeffs = {}

    def get_g(self, f_t, i_s, i_t):
        return torch.exp(self.S[i_s] - self.S[i_t]) * f_t - torch.exp(self.S[i_s]) * (self.B[i_t] - self.B[i_s])

    def exp_coeff(self, i_s, i_t, order=2):
        key = (i_s, i_t, order)
        if key not in self.exp_coeffs:
            n = order - 1
            a = self.L[i_s:i_t + 1] + self.S[i_s:i_t + 1] - self.L[i_s] - self.S[i_s]
            x = self.ts[i_s:i_t + 1]
            bb = (self.ts[i_s:i_t + 1] - self.ts[i_s]) ** n / math.factorial(n)
            self.exp_coeffs[key] = _v3_cumsumexp(a, x, bb, cumsum=False)
        return self.exp_coeffs[key]

    @staticmethod
    def high_order_derivatives(n, lambda_0n, g_0n, pseudo=False):
        if pseudo:
            D = [[] for _ in range(n + 1)]
            D[0] = g_0n
            for i in range(1, n + 1):
                for j in range(n - i + 1):
                    D[i].append((D[i - 1][j] - D[i - 1][j + 1]) / (lambda_0n[j] - lambda_0n[i + j]))
            return [D[i][0] * math.factorial(i) for i in range(1, n + 1)]
        R = torch.stack([torch.pow(lambda_0n[1:] - lambda_0n[0], i) for i in range(1, n + 1)]).t()
        Bm = (torch.stack(g_0n[1:]) - g_0n[0]).reshape(n, -1)
        shape = g_0n[0].shape
        sol = (torch.linalg.inv(R) @ Bm).reshape([n] + list(shape))
        return [sol[i - 1] * math.factorial(i) for i in range(1, n + 1)]

    def _update(self, x_0n, eps_0n, time_0n, index_0n, i_s, i_t, alpha_s, alpha_t, n, pseudo):
        lambda_0n = -torch.log(time_0n).to(torch.float64)
        alpha_0n = torch.ones_like(time_0n).to(torch.float64)
        sigma_0n = time_0n.to(torch.float64)
        x_s = x_0n[0]
        g_0n = []
        for i in range(n + 1):
            f_i = (sigma_0n[i] * eps_0n[i] - self.l[index_0n[i]] * x_0n[i]) / alpha_0n[i]
            g_0n.append(self.get_g(f_i, index_0n[0], index_0n[i]))
        g_0 = g_0n[0]
        x_t = (alpha_t / alpha_s * torch.exp(self.L[i_s] - self.L[i_t]) * x_s
               - alpha_t * torch.exp(-self.L[i_t] - self.S[i_s]) * (self.I[i_t] - self.I[i_s]) * g_0
               - alpha_t * torch.exp(-self.L[i_t]) * (self.C[i_t] - self.C[i_s] - self.B[i_s] * (self.I[i_t] - self.I[i_s])))
        if n > 0:
            g_d = self.high_order_derivatives(n, lambda_0n, g_0n, pseudo=pseudo)
            for i in range(n):
                x_t = x_t - alpha_t * torch.exp(self.L[i_s] - self.L[i_t]) * self.exp_coeff(i_s, i_t, order=i + 2) * g_d[i]
        return x_t

    def predictor(self, x_lst, eps_lst, time_lst, index_lst, i_t, order=1, pseudo=False):
        n = order - 1
        idx = [-i - 1 for i in range(n + 1)]
        time_0n = torch.tensor([float(time_lst[i]) for i in idx], dtype=torch.float32, device=x_lst[-1].device)
        index_0n = [index_lst[i] for i in idx]
        one = torch.ones((), dtype=torch.float64, device=time_0n.device)
        return self._update([x_lst[i] for i in idx], [eps_lst[i] for i in idx], time_0n, index_0n,
                            index_0n[0], i_t, one, one, n, pseudo)

    def corrector(self, x_lst, eps_lst, time_lst, index_lst, order=1, pseudo=False):
        n = order - 1
        idx = [-i - 1 for i in range(n + 1)]
        idx[0], idx[1] = -2, -1
        time_0n = torch.tensor([float(time_lst[i]) for i in idx], dtype=torch.float32, device=x_lst[-1].device)
        index_0n = [index_lst[i] for i in idx]
        one = torch.ones((), dtype=torch.float64, device=time_0n.device)
        return self._update([x_lst[i] for i in idx], [eps_lst[i] for i in idx], time_0n, index_0n,
                            index_0n[0], index_0n[1], one, one, n, pseudo)

    def sample(self, eps_model, x, order, p_pseudo, use_corrector, c_pseudo, lower_order_final):
        steps = self.steps
        cx, ce, ct, ci = [], [], [], []
        step_p_order = 0
        for step in range(1, steps + 1):
            cx.append(x)
            ce.append(eps_model(x, self.timesteps[step - 1]))
            ct.append(self.timesteps[step - 1])
            ci.append(self.indexes[step - 1])
            if use_corrector:
                step_c_order = step_p_order + c_pseudo
                if step_c_order > 1:
                    x_new = self.corrector(cx, ce, ct, ci, order=step_c_order, pseudo=c_pseudo)
                    sigma_t = ct[-1].to(torch.float64)
                    l_t = self.l[ci[-1]]
                    N_old = sigma_t * ce[-1] - l_t * cx[-1]
                    cx[-1] = x_new
                    ce[-1] = (N_old + l_t * cx[-1]) / sigma_t
            step_p_order = step if step < order else order
            if lower_order_final:
                step_p_order = min(step_p_order, steps + 1 - step)
            x = self.predictor(cx, ce, ct, ci, self.indexes[step], order=step_p_order, pseudo=p_pseudo)
        return x


def _v3_latent(grid):
    try:
        grid(1, "discrete")
        return True
    except ValueError:
        return False


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, ems, info=None):
    """DPM-Solver-v3 with the harness's empirical model statistics; one evaluation per step."""
    steps = nfe
    latent = _v3_latent(grid)
    flow = (info or {}).get("native") == "flow"
    if latent:     # time-uniform in the latent model's VP time (the paper's latent-model codebase)
        sig = grid(steps, "discrete")
    else:          # uniform logSNR (EDM codebase)
        lam = torch.linspace(-math.log(sigma_max), -math.log(sigma_min), steps + 1, dtype=torch.float64)
        sig = torch.exp(-lam).to(latents.device)
    solver = _DPMv3(ems, steps, sig)

    def eps_model(x, t):
        tt = t.to(torch.float32)
        return ((x - denoise(x, tt).to(torch.float64)) / t.to(torch.float64)).to(torch.float64)

    x = latents.to(torch.float64) * sigma_max
    with torch.no_grad():
        if flow:       # the paper's latent-model codebase, classifier-free guided (sampler.py ORDER = 2;
            #              its text-to-image script: use_corrector = scale < 5.0, the model's CFG is 4.0)
            out = solver.sample(eps_model, x, order=2, p_pseudo=False, use_corrector=True, c_pseudo=True,
                                lower_order_final=True)
        elif latent and (info or {}).get("conditioning") == "text":
            # guided text-to-image latent U-Net: the same guided configuration (ORDER = 2, p_pseudo False,
            # c_pseudo True, lower_order_final); its text-to-image script: use_corrector = scale < 5.0 -> off at this model's guidance scale
            out = solver.sample(eps_model, x, order=2, p_pseudo=False, use_corrector=False, c_pseudo=True,
                                lower_order_final=True)
        elif latent:
            out = solver.sample(eps_model, x, order=3, p_pseudo=False, use_corrector=True, c_pseudo=True,
                                lower_order_final=True)
        else:
            out = solver.sample(eps_model, x, order=3, p_pseudo=steps <= 5, use_corrector=steps <= 6,
                                c_pseudo=False, lower_order_final=True)
    return out.to(torch.float32)
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
