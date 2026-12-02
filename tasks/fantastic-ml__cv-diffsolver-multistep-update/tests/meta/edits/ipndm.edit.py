"""iPNDM (improved pseudo numerical method) baseline.

Liu, Ren, Lin, Zhao, "Pseudo Numerical Methods for Diffusion Models on
Manifolds", ICLR 2022, arXiv:2202.09778 (F-PNDM), in the improved form used by
Zhang & Chen, "Fast Sampling of Diffusion Models with Exponential Integrator",
ICLR 2023, arXiv:2204.13902 (App.: iPNDM). Fourth-order linear multistep with a
lower-order warm start: one evaluation per step, order bought from history.

Ported:278-380 (`ipndm_sampler`, max_order=4, afs=False,
denoise_to_zero=False), including the Adams-Bashforth coefficients 3/2, 23/12,
55/24.

Text-to-image flow model (FLUX.2 [klein] base): iPNDM as the flow-model solver
papers run it -- the Adams-Bashforth combination applied to the
velocity in flow time on the model's own pipeline schedule (DyWeight's FLUX.1
code, Westlake-AGI-Lab/DyWeight @ 620534e3, models/flux/dyweight_pipeline_flux.py
step_mode "ipndm"): x_s = x / (1 + sigma), s = sigma / (1 + sigma),
v = (x_s - D) / s, x_s <- x_s + (s_next - s) sum_j c_j v_j, at the order the flow-model
papers run it, iPNDM(2M) (DyWeight Tab. 2 on FLUX.1-dev, SpanLift Tab. 3 on SANA; the
fourth-order combination is unstable at these step sizes on the guided flow model:
pilot FID-2k to the converged samples 27.7 (order 4) vs 16.7 (order 2) at 8 steps).

Text-to-image latent U-Net (Stable Diffusion v1.5, guided at 7.5): iPNDM(2M) on the
model's own `discrete` (time-uniform) schedule, the configuration the SD v1.5 tables of
the learned-solver papers run it in (LD3 arXiv:2405.15506 Tab. 5 "iPNDM (2M)",
DyWeight arXiv:2603.11607 Tab. 1(f) "iPNDM(2M)").
"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''_AB = {1: [1.0], 2: [3 / 2, -1 / 2], 3: [23 / 12, -16 / 12, 5 / 12], 4: [55 / 24, -59 / 24, 37 / 24, -9 / 24]}


def _ipndm_flow(latents, nfe, grid, denoise, max_order=4):
    """Flow models: AB(max_order) on the velocity in flow time, the pipeline's own schedule."""
    t_steps = grid(nfe, "discrete")
    x_s = latents * t_steps[0] / (1 + t_steps[0])
    hist = []
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        s_cur, s_next = t_cur / (1 + t_cur), t_next / (1 + t_next)
        v = (x_s - denoise(x_s * (1 + t_cur), t_cur)) / s_cur
        hist.append(v)
        order = min(max_order, i + 1)
        v_hat = sum(c * hist[-1 - j] for j, c in enumerate(_AB[order]))
        x_s = x_s + (s_next - s_cur) * v_hat
        hist = hist[-(max_order - 1):]
    return x_s * (1 + t_steps[-1])


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, info):
    """iPNDM: fourth-order linear multistep, one evaluation per step."""
    if info["native"] == "flow":
        return _ipndm_flow(latents, nfe, grid, denoise, max_order=2)
    max_order, t_steps = 4, None
    if info["conditioning"] == "text":       # guided latent U-Net: iPNDM(2M) on the model's own schedule
        max_order, t_steps = 2, grid(nfe, "discrete")
    t_steps = grid(nfe) if t_steps is None else t_steps
    x_next = latents * t_steps[0]
    buffer_model = []
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        d_cur = (x_cur - denoise(x_cur, t_cur)) / t_cur
        order = min(max_order, i + 1)
        if order == 1:
            x_next = x_cur + (t_next - t_cur) * d_cur
        elif order == 2:
            x_next = x_cur + (t_next - t_cur) * (3 * d_cur - buffer_model[-1]) / 2
        elif order == 3:
            x_next = x_cur + (t_next - t_cur) * (23 * d_cur - 16 * buffer_model[-1] + 5 * buffer_model[-2]) / 12
        else:
            x_next = x_cur + (t_next - t_cur) * (
                55 * d_cur - 59 * buffer_model[-1] + 37 * buffer_model[-2] - 9 * buffer_model[-3]) / 24
        if len(buffer_model) == max_order - 1:
            for k in range(max_order - 2):
                buffer_model[k] = buffer_model[k + 1]
            buffer_model[-1] = d_cur
        else:
            buffer_model.append(d_cur)
    return x_next
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
