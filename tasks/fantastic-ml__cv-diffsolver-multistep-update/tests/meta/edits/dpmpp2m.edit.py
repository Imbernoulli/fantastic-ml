"""DPM-Solver++(2M) baseline (reported control, not a scoring anchor).

Lu, Zhou, Bao, Chen, Li, Zhu, "DPM-Solver++: Fast Solver for Guided Sampling
of Diffusion Probabilistic Models", arXiv:2211.01095 (Machine Intelligence
Research 2025). Second-order multistep exponential integrator in the
data-prediction form (the variant the paper recommends for guided sampling).

Provenance: faithful for the pixel models. The vendored toolbox's own sampler
is reproduced with the settings its results table states for DPM-Solver++
(diff-solvers-main/README.md:116): schedule_type='logsnr', predict_x0=True,
lower_order_final=True, max_order=2, afs=False, denoise_to_zero=False,
num_steps = nfe + 1. The network is reached only through the budgeted
`denoise`.


Latent model: the toolbox clips every data prediction to the
image range ("dynamic thresholding", solver_utils.py:77), which presumes pixel data in [-1, 1];
it is switched off there, as DyWeight's copy of this code does for latent models
(DyWeight solvers.py:475) and as the official DPM-Solver code runs latent diffusion.

Text-to-image flow model (FLUX.2 [klein] base): the same toolbox
sampler, run on the model's own pipeline schedule (passed as its t_steps argument) (the harness's
`grid(nfe, "discrete")`: the n-step FlowMatch schedule with the pipeline's
resolution shift), the schedule the diffusers flow-model ports of this solver use
(use_flow_sigmas / FlowMatch sigmas) and the flow-model analogue of the paper's
"discrete"/time-uniform recommendation for latent text-to-image models. The update
is the data-prediction form in lambda = -log sigma = log((1-s)/s), which is the
flow model's own logSNR, so the sampler integrates the flow ODE exactly as written
for it. Dynamic thresholding is off (latent model, as above). The pixel and LSUN
paths are byte-identical to before. 2M is the paper's recommended solver for guided sampling.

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

_CONTENT = '''def _latent_model(grid):
    try:
        grid(1, "discrete")
        return True
    except ValueError:
        return False


def _dynamic_thresholding(x0):
    """solver_utils.dynamic_thresholding_fn: clip x0 predictions to the image range (pixel models only)."""
    dims = x0.dim()
    s = torch.quantile(torch.abs(x0).reshape((x0.shape[0], -1)), 0.995, dim=1)
    s = torch.maximum(s, 1. * torch.ones_like(s).to(s.device))[(...,) + (None,) * (dims - 1)]
    return torch.clamp(x0, -s, s) / s


def _logsnr_grid(num_steps, sigma_min, sigma_max, device):
    """solver_utils.get_schedule(schedule_type='logsnr'): uniform in lambda = -log t."""
    logsnr_max = -1 * torch.log(torch.tensor(sigma_min))
    logsnr_min = -1 * torch.log(torch.tensor(sigma_max))
    t_steps = torch.linspace(logsnr_min.item(), logsnr_max.item(), steps=num_steps, device=device)
    return (-t_steps).exp().to(device)


def _dpm_first(x, s, t, m_s):
    """dpm_solver_first_update (data prediction, VE form)."""
    s, t = s.reshape(-1, 1, 1, 1), t.reshape(-1, 1, 1, 1)
    h = -1 * t.log() - (-1 * s.log())
    phi_1 = torch.expm1(-h)
    return (t / s) * x - phi_1 * m_s


def _dpm_second(x, ms, ts, t):
    """multistep_dpm_solver_second_update (data prediction)."""
    t = t.reshape(-1, 1, 1, 1)
    m_1, m_0 = ms[-2], ms[-1]
    t_1, t_0 = ts[-2].reshape(-1, 1, 1, 1), ts[-1].reshape(-1, 1, 1, 1)
    l_1, l_0, l_t = -1 * t_1.log(), -1 * t_0.log(), -1 * t.log()
    h_0, h = l_0 - l_1, l_t - l_0
    r0 = h_0 / h
    D1_0 = (1. / r0) * (m_0 - m_1)
    phi_1 = torch.expm1(-h)
    return (t / t_0) * x - phi_1 * m_0 - 0.5 * phi_1 * D1_0


def _dpm_third(x, ms, ts, t):
    """multistep_dpm_solver_third_update (data prediction)."""
    t = t.reshape(-1, 1, 1, 1)
    m_2, m_1, m_0 = ms[-3], ms[-2], ms[-1]
    t_2, t_1, t_0 = ts[-3].reshape(-1, 1, 1, 1), ts[-2].reshape(-1, 1, 1, 1), ts[-1].reshape(-1, 1, 1, 1)
    l_2, l_1, l_0, l_t = -1 * t_2.log(), -1 * t_1.log(), -1 * t_0.log(), -1 * t.log()
    h_1, h_0, h = l_1 - l_2, l_0 - l_1, l_t - l_0
    r0, r1 = h_0 / h, h_1 / h
    D1_0 = (1. / r0) * (m_0 - m_1)
    D1_1 = (1. / r1) * (m_1 - m_2)
    D1 = D1_0 + (r0 / (r0 + r1)) * (D1_0 - D1_1)
    D2 = (1. / (r0 + r1)) * (D1_0 - D1_1)
    phi_1 = torch.expm1(-h)
    phi_2 = phi_1 / h + 1.
    phi_3 = phi_2 / h - 0.5
    return (t / t_0) * x - phi_1 * m_0 + phi_2 * D1 - phi_3 * D2


def _dpm_pp(denoise, latents, t_steps, max_order, threshold):
    """dpm_pp_sampler (predict_x0, lower_order_final, no AFS, no denoise_to_zero), buffers of the last 3."""
    num_steps = len(t_steps)
    x_next = latents * t_steps[0]
    ms, ts = [], []
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        denoised = denoise(x_cur, t_cur)
        ms.append(threshold(denoised))
        ts.append(t_cur)
        order = i + 1 if i + 1 < max_order else min(max_order, num_steps - (i + 1))
        if order == 1:
            x_next = _dpm_first(x_cur, ts[-1], t_next, ms[-1])
        elif order == 2:
            x_next = _dpm_second(x_cur, ms, ts, t_next)
        else:
            x_next = _dpm_third(x_cur, ms, ts, t_next)
        ms, ts = ms[-3:], ts[-3:]
    return x_next


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, info=None):
    """DPM-Solver++(2M) on its native uniform-logSNR schedule (text-to-image models: their own schedule)."""
    text = (info or {}).get("conditioning") == "text"   # guided text-to-image models: the model's own schedule
    t_steps = grid(nfe, "discrete").to(latents.device) if text else _logsnr_grid(nfe + 1, sigma_min, sigma_max, latents.device)
    threshold = (lambda x0: x0) if _latent_model(grid) else _dynamic_thresholding
    return _dpm_pp(denoise, latents, t_steps, 2, threshold)
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
