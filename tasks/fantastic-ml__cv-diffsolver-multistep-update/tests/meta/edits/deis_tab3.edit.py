"""DEIS (tAB3) exponential-integrator baseline (reported control, not a scoring anchor).

Zhang & Chen, "Fast Sampling of Diffusion Models with Exponential Integrator",
ICLR 2023, arXiv:2204.13902. The probability-flow ODE is semilinear, so the
linear part can be integrated exactly and only the epsilon term is
approximated -- by a polynomial through the last `max_order` evaluations, with
the integration weights computed exactly for the schedule in use (tAB).

Provenance: faithful, no deviations. The vendored toolbox's own sampler is reproduced with the
settings its results table states for DEIS (diff-solvers-main/README.md:118): deis_mode='tab',
max_order=3, schedule_type='time_uniform', schedule_rho=2, afs=False, denoise_to_zero=False,
num_steps = nfe + 1, with the coefficient list and schedule computed exactly as the toolbox's
sample.py:198-239 does. The network is reached only through the budgeted `denoise`.




Text-to-image flow model (FLUX.2 [klein] base): the same toolbox
sampler and tAB3 coefficient routine, on the model's own pipeline schedule
(the harness's `grid(nfe, "discrete")`, the n-step FlowMatch schedule with the
pipeline's resolution shift) instead of the VP time-uniform grid, whose rho=2 VP
construction has no meaning for a flow model; the tAB coefficients are the exact
integrals for whatever grid is used (get_deis_coeff_list). The ODE integrated is the
flow model's own (sigma = s / (1 - s) is the same ODE, rescaled). Pixel and LSUN
paths are byte-identical to before.

Implementation: the toolbox routines are written out in this file line for line
(the update rules and the sampler loop; outputs bit-identical to calling the
vendored toolbox: CPU sample hashes compared on FFHQ-64 / ImageNet-64), so the
algorithm itself is in the editable region; the toolbox stays importable as a
helper but is not called.
Text-to-image latent U-Net (Stable Diffusion v1.5, guided at 7.5): the same branch as the
flow model -- the model's own `discrete` schedule (time-uniform in its VP time, the
toolbox's ms_coco recommendation and the guided-latent setting of the solver papers)
at the guided order.
"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''def _time_uniform_grid(num_steps, sigma_min, sigma_max, device, rho=2):
    """solver_utils.get_schedule(schedule_type='time_uniform', schedule_rho=rho)."""
    epsilon_s = 1e-3
    vp_sigma = lambda beta_d, beta_min: lambda t: (np.e ** (0.5 * beta_d * (t ** 2) + beta_min * t) - 1) ** 0.5
    step_indices = torch.arange(num_steps, device=device)
    vp_beta_d = 2 * (np.log(torch.tensor(sigma_min).cpu() ** 2 + 1) / epsilon_s - np.log(torch.tensor(sigma_max).cpu() ** 2 + 1)) / (epsilon_s - 1)
    vp_beta_min = np.log(torch.tensor(sigma_max).cpu() ** 2 + 1) - 0.5 * vp_beta_d
    t_steps_temp = (1 + step_indices / (num_steps - 1) * (epsilon_s ** (1 / rho) - 1)) ** rho
    t_steps = vp_sigma(vp_beta_d.clone().detach().cpu(), vp_beta_min.clone().detach().cpu())(t_steps_temp.clone().detach().cpu())
    return t_steps.to(device)


def _deis_edm2t(edm_steps, epsilon_s=1e-3, sigma_min=0.002, sigma_max=80):
    """solver_utils.edm2t: EDM sigma -> DEIS's VP time t, with its (beta_0, beta_1)."""
    vp_sigma_inv = lambda beta_d, beta_min: lambda sigma: ((beta_min ** 2 + 2 * beta_d * (sigma ** 2 + 1).log()).sqrt() - beta_min) / beta_d
    vp_beta_d = 2 * (np.log(torch.tensor(sigma_min).cpu() ** 2 + 1) / epsilon_s - np.log(torch.tensor(sigma_max).cpu() ** 2 + 1)) / (epsilon_s - 1)
    vp_beta_min = np.log(torch.tensor(sigma_max).cpu() ** 2 + 1) - 0.5 * vp_beta_d
    t_steps = vp_sigma_inv(vp_beta_d.clone().detach().cpu(), vp_beta_min.clone().detach().cpu())(edm_steps.clone().detach().cpu())
    return t_steps, vp_beta_min, vp_beta_d + vp_beta_min


def _deis_poly(prev_t, j, taus):
    poly = 1
    for k in range(prev_t.shape[0]):
        if k == j:
            continue
        poly *= (taus - prev_t[k]) / (prev_t[j] - prev_t[k])
    return poly


def _deis_integrand(beta_0, beta_1, taus):
    with torch.enable_grad():
        taus.requires_grad_(True)
        alpha = torch.exp(-0.5 * taus ** 2 * (beta_1 - beta_0) - taus * beta_0)
        alpha.log().sum().backward()
        d_log_alpha_dtau = taus.grad
    return -0.5 * d_log_alpha_dtau / torch.sqrt(alpha * (1 - alpha))


def _deis_coeffs(t_steps, max_order, N=10000):
    """get_deis_coeff_list(deis_mode='tab'): exact integrals of the Lagrange basis (N-point quadrature)."""
    t_steps, beta_0, beta_1 = _deis_edm2t(t_steps)
    C = []
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        order = min(i + 1, max_order)
        if order == 1:
            C.append([])
            continue
        taus = torch.linspace(t_cur, t_next, N)
        dtau = (t_next - t_cur) / N
        prev_t = t_steps[[i - k for k in range(order)]]
        integrand = _deis_integrand(beta_0, beta_1, taus)
        C.append([torch.sum(integrand * _deis_poly(prev_t, j, taus)) * dtau for j in range(order)])
    return C


def _deis(denoise, latents, t_steps, max_order, coeff_list):
    """deis_sampler (tab): x_{i+1} = x_i + sum_j c_ij d_{i-j}, Euler on the first step."""
    x_next = latents * t_steps[0]
    buf = []
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        d_cur = (x_cur - denoise(x_cur, t_cur)) / t_cur
        order = min(max_order, i + 1)
        if order == 1:
            x_next = x_cur + (t_next - t_cur) * d_cur
        else:
            c = coeff_list[i]
            x_next = x_cur + c[0] * d_cur
            for j in range(1, order):
                x_next = x_next + c[j] * buf[-j]
        if len(buf) == max_order - 1:
            for k in range(max_order - 2):
                buf[k] = buf[k + 1]
            buf[-1] = d_cur
        else:
            buf.append(d_cur)
    return x_next


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, info=None):
    """DEIS-tAB3 on its native time-uniform (rho=2) schedule (text-to-image models: their own schedule)."""
    if (info or {}).get("conditioning") == "text":
        t_steps = grid(nfe, "discrete").to(latents.device)
    else:
        t_steps = _time_uniform_grid(nfe + 1, sigma_min, sigma_max, latents.device, rho=2)
    return _deis(denoise, latents, t_steps, 3, _deis_coeffs(t_steps, 3))
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
