_FILE = "flow-matching-gen100/gen100_fm_probability_path.py"
_CONTENT = '''class ProbabilityPath:
    """OT-CFM (Tong et al. 2023): exact minibatch OT coupling + linear path, sigma = 0."""

    def couple(self, x0, x1, generator):
        batch = x0.shape[0]
        cost = torch.cdist(x0.reshape(batch, -1), x1.reshape(batch, -1)) ** 2
        match = solve_assignment(cost)
        rows = torch.randint(0, batch, (batch,), generator=generator).to(x0.device)
        return rows, match[rows]

    def sample(self, x0, x1, t, generator):
        view = (t.shape[0],) + (1,) * (x0.ndim - 1)
        weight = t.view(view)
        x_t = (1.0 - weight) * x0 + weight * x1
        dx_t = x1 - x0
        return x_t, dx_t
'''
OPS = [{"op": "replace", "file": _FILE, "start_line": 86, "end_line": 98, "content": _CONTENT}]
