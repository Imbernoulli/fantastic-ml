"""UniPC-3 (B(h)=bh2) baseline (reported control, not a scoring anchor).

Zhao, Bai, Rao, Zhou, Lu, "UniPC: A Unified Predictor-Corrector Framework for
Fast Sampling of Diffusion Models", NeurIPS 2023, arXiv:2302.04867. A
multistep predictor in the data-prediction form, followed by a corrector that
re-uses the evaluation the next step needs anyway, so the corrector costs no
extra NFE.

Provenance: faithful for the pixel models. The vendored toolbox's own sampler
is reproduced with the settings its results table states for UniPC
(diff-solvers-main/README.md:116): schedule_type='logsnr', predict_x0=True,
lower_order_final=True, variant='bh2', max_order=3, afs=False,
denoise_to_zero=False, num_steps = nfe + 1. The network is reached only
through the budgeted `denoise`.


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
paths are byte-identical to before.
Order on the guided text-to-image model: UniP-2 / UniC-2 with B(h) = bh2, the paper's
guided-sampling configuration (arXiv:2302.04867 Sec. 4.1: "For our UniPC, we use UniP-2 and
UniC-2"; B2 better than B1 for guided sampling, Sec. 4.2); the pixel models keep order 3.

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


def _unipc_update(x, ms, ts, t, order, denoise, threshold, variant, use_corrector):
    """solver_utils.unipc_update (data prediction, VE form): predictor UniP-order, corrector UniC."""
    t_0 = ts[-1].reshape(1,)
    t = t.reshape(1,)
    l_0, l_t = -1 * t_0.log(), -1 * t.log()
    m_0 = ms[-1]
    h = l_t - l_0
    rks, D1s = [], []
    for i in range(1, order):
        t_i = ts[-(i + 1)].reshape(1,)
        rk = (-1 * t_i.log() - l_0) / h
        rks.append(rk)
        D1s.append((ms[-(i + 1)] - m_0) / rk)
    rks.append(1.)
    rks = torch.tensor(rks, device=x.device)
    hh = -h
    h_phi_1 = torch.expm1(hh)
    h_phi_k = h_phi_1 / hh - 1
    factorial_i = 1
    B_h = hh if variant == "bh1" else torch.expm1(hh)
    R, b = [], []
    for i in range(1, order + 1):
        R.append(torch.pow(rks, i - 1))
        b.append(h_phi_k * factorial_i / B_h)
        factorial_i *= (i + 1)
        h_phi_k = h_phi_k / hh - 1 / factorial_i
    R = torch.stack(R)
    b = torch.cat(b)
    if len(D1s) > 0:
        D1s = torch.stack(D1s, dim=1)
        rhos_p = torch.tensor([0.5], device=b.device) if order == 2 else torch.linalg.solve(R[:-1, :-1], b[:-1])
    else:
        D1s = None
    if use_corrector:
        rhos_c = torch.tensor([0.5], device=b.device) if order == 1 else torch.linalg.solve(R, b)
    model_t = None
    x_t_ = t / t_0 * x - h_phi_1 * m_0
    pred_res = torch.einsum("k,bkchw->bchw", rhos_p, D1s) if D1s is not None else 0
    x_t = x_t_ - B_h * pred_res
    if use_corrector:
        model_t = threshold(denoise(x_t, t))
        corr_res = torch.einsum("k,bkchw->bchw", rhos_c[:-1], D1s) if D1s is not None else 0
        x_t = x_t_ - B_h * (corr_res + rhos_c[-1] * (model_t - m_0))
    return x_t, model_t


def _unipc(denoise, latents, t_steps, max_order, threshold, variant):
    """unipc_sampler (predict_x0, lower_order_final, no AFS, no denoise_to_zero)."""
    num_steps = len(t_steps)
    x_next = latents * t_steps[0]
    ms = [threshold(denoise(x_next, t_steps[0]))]
    ts = [t_steps[0]]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        if i + 1 < max_order:
            x_next, model_out = _unipc_update(x_cur, ms, ts, t_next, i + 1, denoise, threshold, variant, True)
            ms.append(model_out)
            ts.append(t_next)
        else:
            order = min(max_order, num_steps - i - 1)
            use_corrector = i != num_steps - 2
            x_next, model_out = _unipc_update(x_cur, ms, ts, t_next, order, denoise, threshold, variant, use_corrector)
            for k in range(max_order - 1):
                ms[k] = ms[k + 1]
                ts[k] = ts[k + 1]
            ts[-1] = t_next
            if i < num_steps - 2:
                ms[-1] = model_out
    return x_next


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, info=None):
    """UniPC (bh2): order 3 on the uniform-logSNR schedule; guided flow model: order 2 on its pipeline schedule."""
    text = (info or {}).get("conditioning") == "text"   # guided text-to-image models: own schedule, order 2
    t_steps = grid(nfe, "discrete").to(latents.device) if text else _logsnr_grid(nfe + 1, sigma_min, sigma_max, latents.device)
    threshold = (lambda x0: x0) if _latent_model(grid) else _dynamic_thresholding
    # order <= steps (UniPC's multistep sampler requires steps >= order; with fewer steps the warm-up corrector
    # of the last step costs an extra evaluation): order 2 at nfe 2, order 3 from nfe 3 (unchanged)
    return _unipc(denoise, latents, t_steps, 2 if text else min(3, int(nfe)), threshold, "bh2")
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
