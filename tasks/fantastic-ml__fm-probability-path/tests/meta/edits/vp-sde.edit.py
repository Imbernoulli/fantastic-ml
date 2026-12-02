_FILE = "flow-matching-gen100/gen100_fm_probability_path.py"
_CONTENT = '''class ProbabilityPath:
    """Reversed VP diffusion path (Lipman et al. 2023 eq. 19, beta 0.1 -> 20, t in [0, 1 - 1e-5])."""

    def couple(self, x0, x1, generator):
        index = torch.arange(x0.shape[0], device=x0.device)
        return index, index

    def sample(self, x0, x1, t, generator):
        beta_min, beta_max, eps = 0.1, 20.0, 1e-5
        view = (t.shape[0],) + (1,) * (x0.ndim - 1)
        s = (1.0 - (1.0 - eps) * t).view(view)
        big_t = s * beta_min + 0.5 * s * s * (beta_max - beta_min)
        d_big_t = -(1.0 - eps) * (beta_min + s * (beta_max - beta_min))
        alpha = torch.exp(-0.5 * big_t)
        sigma = torch.sqrt(-torch.expm1(-big_t))
        d_alpha = -0.5 * d_big_t * alpha
        d_sigma = 0.5 * d_big_t * torch.exp(-big_t) / sigma
        return alpha * x1 + sigma * x0, d_alpha * x1 + d_sigma * x0
'''
OPS = [{"op": "replace", "file": _FILE, "start_line": 86, "end_line": 98, "content": _CONTENT}]
