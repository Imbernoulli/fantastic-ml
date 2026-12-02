"""Heun (second-order, two evaluations per step) baseline.

Karras, Aittala, Aila, Laine, "Elucidating the Design Space of Diffusion-Based
Generative Models", NeurIPS 2022, arXiv:2206.00364, Algorithm 2 with
S_churn = 0. This is the "order from stages" arm: each step costs two
evaluations, so the same budget buys half as many steps.

Ported:101-187 (`heun_sampler`, afs=False, denoise_to_zero=False). Note that
this implementation applies the second-order correction on every step,
including the last, so N steps cost 2N evaluations -- N = nfe // 2.

"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''def sample(latents, nfe, sigma_min, sigma_max, grid, denoise):
    """Heun's method: two evaluations per step (Karras et al., NeurIPS 2022)."""
    n_steps = max(1, nfe // 2)
    t_steps = grid(n_steps)
    x = latents * t_steps[0]
    for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
        x_cur = x
        d_cur = (x_cur - denoise(x_cur, t_cur)) / t_cur
        x = x_cur + (t_next - t_cur) * d_cur
        d_prime = (x - denoise(x, t_next)) / t_next
        x = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)
    return x
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
