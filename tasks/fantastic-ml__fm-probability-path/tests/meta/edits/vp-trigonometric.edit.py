_FILE = "flow-matching-gen100/gen100_fm_probability_path.py"
_CONTENT = '''class ProbabilityPath:
    """Variance-preserving trigonometric path and analytic velocity."""

    def couple(self, x0, x1, generator):
        index = torch.arange(x0.shape[0], device=x0.device)
        return index, index

    def sample(self, x0, x1, t, generator):
        view = (t.shape[0],) + (1,) * (x0.ndim - 1)
        angle = (0.5 * torch.pi * t).view(view)
        noise_weight = torch.cos(angle)
        data_weight = torch.sin(angle)
        x_t = noise_weight * x0 + data_weight * x1
        dx_t = 0.5 * torch.pi * (-data_weight * x0 + noise_weight * x1)
        return x_t, dx_t
'''
OPS = [{"op": "replace", "file": _FILE, "start_line": 86, "end_line": 98, "content": _CONTENT}]
