# DeepSeek LLM hyperparameter law (DeepSeek-AI, 2024).
_CONTENT = '''class TransferRule:
    """DeepSeek LLM hyperparameter law (DeepSeek-AI, 2024)."""

    INIT_STD = 0.02
    EPS = 1e-8
    PRIOR_A = -0.125
    A_RANGE = (-1.0, 0.5)
    WINDOW = 2.0

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    @staticmethod
    def compute(shape):
        L, d = shape["depth"], shape["width"]
        return (72.0 * L * d * d + 12.0 * L * d * shape["seq_len"]) * shape["tokens"]

    @staticmethod
    def vertex(pts):
        """"""
        pts = sorted(pts)
        best = min(pts, key=lambda p: p[1])
        if len(pts) < 3:
            return best[0]
        n = float(len(pts))
        sx = [sum(x ** k for x, _ in pts) for k in range(5)]
        sy = [sum(y * x ** k for x, y in pts) for k in range(3)]
        m = [[sx[4], sx[3], sx[2], sy[2]], [sx[3], sx[2], sx[1], sy[1]], [sx[2], sx[1], n, sy[0]]]
        for c in range(3):
            piv = max(range(c, 3), key=lambda r: abs(m[r][c]))
            if abs(m[piv][c]) < 1e-12:
                return best[0]
            m[c], m[piv] = m[piv], m[c]
            for r in range(3):
                if r != c:
                    f = m[r][c] / m[c][c]
                    m[r] = [m[r][k] - f * m[c][k] for k in range(4)]
        qa, qb = m[0][3] / m[0][0], m[1][3] / m[1][1]
        if qa <= 0.0:
            return best[0]
        return min(pts[-1][0], max(pts[0][0], -qb / (2.0 * qa)))

    def _optimum(self, history, src):
        pts = [(math.log2(h["hp"]["lr"]), h["select_loss"]) for h in history
               if h["source"] == src and not h["diverged"]]
        if not pts:
            return None
        b = min(pts, key=lambda p: p[1])[0]
        return self.vertex([p for p in pts if abs(p[0] - b) <= self.WINDOW + 1e-9])

    def propose(self, default_grid, history):
        budget = getattr(self, "budget", len(default_grid))
        costs = getattr(self, "source_costs", [1.0, 1.0])
        sources = getattr(self, "sources", [self.base, self.base])
        wd0 = default_grid[0]["wd"]
        spent = sum(costs[h["source"]] for h in history)
        n_lr = len(default_grid)
        if not history:
            return [dict(g) for g in default_grid]
        base_pts = [h for h in history if h["source"] == 0]
        if len(history) == n_lr:
            b = math.log2(min(base_pts, key=lambda h: h["select_loss"])["hp"]["lr"])
            return [{"lr": 2.0 ** (b - 0.5), "wd": wd0}, {"lr": 2.0 ** (b + 0.5), "wd": wd0}]
        if any(h["source"] == 1 for h in history):
            return []
        b0 = self._optimum(history, 0)
        c = b0 + self.PRIOR_A * math.log2(self.compute(sources[1]) / self.compute(sources[0]))
        k = 5 if spent + 5 * costs[1] <= budget + 1e-9 else 4
        offs = [-1.0, -0.5, 0.0, 0.5, 1.0] if k == 5 else [-0.75, -0.25, 0.25, 0.75]
        while offs and spent + len(offs) * costs[1] > budget + 1e-9:
            offs = offs[1:-1] if len(offs) > 2 else offs[:-1]
        return [{"lr": 2.0 ** (c + o), "wd": wd0, "source": 1.0} for o in offs]

    def select(self, history):
        sources = getattr(self, "sources", [self.base, self.base])
        b0 = self._optimum(history, 0)
        b1 = self._optimum(history, 1)
        wd0 = min(history, key=lambda h: h["select_loss"])["hp"]["wd"]
        if b0 is None:
            return None
        a = self.PRIOR_A
        if b1 is not None:
            a = (b1 - b0) / math.log2(self.compute(sources[1]) / self.compute(sources[0]))
        a = min(self.A_RANGE[1], max(self.A_RANGE[0], a))
        return {"lr": 2.0 ** b0, "wd": wd0, "law_a": a}

    def spec(self, hp: dict) -> dict:
        lr = float(hp["lr"]) * (self.compute(self.shape) / self.compute(self.base)) ** float(hp.get("law_a", 0.0))
        wd = float(hp["wd"])
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(self.shape):
            if kind == "norm":
                e = dict(init_std=0.0, mult=1.0, lr=lr, wd=0.0, eps=self.EPS)
            else:
                e = dict(init_std=self.INIT_STD, mult=1.0, lr=lr, wd=wd, eps=self.EPS)
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [1.0 / math.sqrt(self.shape["head_dim"])] * self.shape["depth"]}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
