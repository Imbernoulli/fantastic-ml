"""SD3 rf/lognorm(0.00, 1.00) -- rectified flow with logit-normal timestep sampling (Esser et
al., "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis", ICML 2024,
arXiv:2403.03206, Sec. 3.1 eq. (19) and Table 1, where it is the best of the 61 formulations
compared, including at 5 sampling steps).

Port: the linear (rectified-flow) path x_t = (1 - t) x0 + t x1 with target x1 - x0, trained at
times t = sigmoid(m + s * n), n ~ N(0, 1), m = 0, s = 1, obtained from the loop's uniform draw u by
the exact inverse CDF n = sqrt(2) erfinv(2u - 1) (the optional ``time`` hook); sampled on the
evaluator's uniform grid, as SD3's base-resolution formulation (no timestep shift: the shift is
SD3's rule for resolutions above its 256^2 base and has no 32 x 32 value).  The logit-normal
density is symmetric in t, so the paper's t = 1 noise convention needs no change.  u is clamped to
[1e-7, 1 - 1e-7] before the inverse CDF (the uniform draw can be exactly 0; the clamp only keeps
erfinv finite).  Faithful, no deviations.
"""
_FILE = "flow-matching-gen100/gen100_fm_probability_path.py"
_CONTENT = '''class ProbabilityPath:
    """SD3 rf/lognorm(0, 1) (Esser et al., ICML 2024): linear path, logit-normal training times."""

    LOC = 0.0
    SCALE = 1.0

    def time(self, u, generator):
        u = torch.clamp(u, 1e-7, 1.0 - 1e-7)
        normal = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
        return torch.sigmoid(self.LOC + self.SCALE * normal)

    def couple(self, x0, x1, generator):
        index = torch.arange(x0.shape[0], device=x0.device)
        return index, index

    def sample(self, x0, x1, t, generator):
        view = (t.shape[0],) + (1,) * (x0.ndim - 1)
        weight = t.view(view)
        x_t = (1.0 - weight) * x0 + weight * x1
        dx_t = x1 - x0
        return x_t, dx_t
'''
OPS = [{"op": "replace", "file": _FILE, "start_line": 86, "end_line": 98, "content": _CONTENT}]
