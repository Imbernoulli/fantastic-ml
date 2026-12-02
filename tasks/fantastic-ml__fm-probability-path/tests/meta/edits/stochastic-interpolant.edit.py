_FILE = "flow-matching-gen100/gen100_fm_probability_path.py"
_CONTENT = '''class ProbabilityPath:
    """Linear stochastic interpolant with latent bridge gamma(t) = t(1 - t)."""

    def couple(self, x0, x1, generator):
        index = torch.arange(x0.shape[0], device=x0.device)
        return index, index

    def sample(self, x0, x1, t, generator):
        view = (t.shape[0],) + (1,) * (x0.ndim - 1)
        weight = t.view(view)
        bridge_noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype).to(x0.device)
        bridge_scale = weight * (1.0 - weight)
        bridge_velocity = 1.0 - 2.0 * weight
        x_t = (1.0 - weight) * x0 + weight * x1 + bridge_scale * bridge_noise
        dx_t = x1 - x0 + bridge_velocity * bridge_noise
        return x_t, dx_t
'''
OPS = [{"op": "replace", "file": _FILE, "start_line": 86, "end_line": 98, "content": _CONTENT}]
