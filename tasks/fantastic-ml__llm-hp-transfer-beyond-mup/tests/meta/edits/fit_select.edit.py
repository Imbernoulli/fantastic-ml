# Fitted LR selection (Bjorck et al., ICLR 2025).
_CONTENT = '''class TransferRule:
    """Fitted LR selection (Bjorck et al., ICLR 2025)."""

    INIT_STD = 0.02
    EPS = 1e-8
    BETA1, BETA2 = 0.9, 0.95
    ALPHA = 1.0
    WINDOW = 2.0

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    def propose(self, default_grid, history):
        budget = int(round(getattr(self, "budget", len(default_grid))))
        wd_grid = list(getattr(self, "wd_grid", [default_grid[0]["wd"]]))
        wd0 = default_grid[0]["wd"]
        remaining = budget - len(history)
        if remaining <= 0:
            return []
        if not history:
            return [dict(g) for g in default_grid][:remaining]
        best = min(history, key=lambda h: h["select_loss"])
        bw = best["hp"]["wd"]
        b = math.log2(best["hp"]["lr"])
        n_lr = len(default_grid)
        n_wd = len(wd_grid) - 1 if len(wd_grid) > 1 else 0
        if n_wd and len(history) == n_lr:
            return [{"lr": 2.0 ** b, "wd": w} for w in wd_grid if w != wd0][:remaining]
        seen = sorted({math.log2(h["hp"]["lr"]) for h in history if h["hp"]["wd"] == bw})
        #
        lower = [x for x in seen if x < b - 1e-9] or [b - 1.0]
        upper = [x for x in seen if x > b + 1e-9] or [b + 1.0]
        if min(b - lower[-1], upper[0] - b) <= 0.25 + 1e-9:   #
            return []
        out = []
        for nb in (lower[-1], upper[0]):
            mid = (b + nb) / 2.0
            if all(abs(mid - x) > 1e-9 for x in seen):
                out.append({"lr": 2.0 ** mid, "wd": bw})
        return out[:remaining]

    def select(self, history):
        best = min(history, key=lambda h: h["select_loss"])
        bw = best["hp"]["wd"]
        b = math.log2(best["hp"]["lr"])
        pts = sorted((math.log2(h["hp"]["lr"]), h["select_loss"]) for h in history
                     if h["hp"]["wd"] == bw and not h["diverged"] and abs(math.log2(h["hp"]["lr"]) - b) <= self.WINDOW + 1e-9)
        if len(pts) < 4:
            return None
        s = [[0.0] * 3 for _ in range(3)]
        t = [0.0] * 3
        for x, y in pts:
            v = [x * x, x, 1.0]
            for i in range(3):
                t[i] += v[i] * y
                for j in range(3):
                    s[i][j] += v[i] * v[j]
        aug = [row[:] + [t[i]] for i, row in enumerate(s)]
        for c in range(3):
            piv = max(range(c, 3), key=lambda r: abs(aug[r][c]))
            if abs(aug[piv][c]) < 1e-12:
                return None
            aug[c], aug[piv] = aug[piv], aug[c]
            for r in range(3):
                if r != c:
                    f = aug[r][c] / aug[c][c]
                    aug[r] = [aug[r][k] - f * aug[c][k] for k in range(4)]
        qa, qb = aug[0][3] / aug[0][0], aug[1][3] / aug[1][1]
        if qa <= 0.0:
            return None
        lo = min(math.log2(h["hp"]["lr"]) for h in history)
        hi = max(math.log2(h["hp"]["lr"]) for h in history)
        v = min(hi, max(lo, -qb / (2.0 * qa)))
        return {"lr": 2.0 ** v, "wd": bw}

    def spec(self, hp: dict) -> dict:
        s, b = self.shape, self.base
        mN, mL = s["width"] / b["width"], s["depth"] / b["depth"]
        mB, mD = s["batch_tokens"] / b["batch_tokens"], s["tokens"] / b["tokens"]
        a = self.ALPHA
        sb, sd = math.sqrt(mB / mD), math.sqrt(mD / mB)
        lr, wd = float(hp["lr"]) * sb, float(hp["wd"]) * sb
        betas = dict(beta1=1.0 - (1.0 - self.BETA1) * mB / mD, beta2=1.0 - (1.0 - self.BETA2) * mB / mD)
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(s):
            if kind == "hidden" or kind == "hidden_out":
                e = dict(init_std=self.INIT_STD / math.sqrt(mN), mult=mL ** (-a) if kind == "hidden_out" else 1.0,
                         lr=lr / mN * mL ** (a - 1.0), wd=wd * mN, eps=self.EPS / mN * mL ** (-a) * sd)
            elif kind == "norm" and name != "ln_f":                     #
                e = dict(init_std=0.0, mult=1.0, lr=lr * mL ** (a - 1.0), wd=0.0, eps=self.EPS / mN * mL ** (-a) * sd)
            elif name == "ln_f":                                        #
                e = dict(init_std=0.0, mult=1.0, lr=lr, wd=0.0, eps=self.EPS * sd)
            elif kind == "readout":                                     #
                e = dict(init_std=self.INIT_STD / mN, mult=1.0, lr=lr / mN, wd=wd * mN, eps=self.EPS * sd)
            else:                                                       #
                e = dict(init_std=self.INIT_STD, mult=1.0, lr=lr, wd=wd, eps=self.EPS / mN * sd)
            e.update(betas)
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [1.0 / s["head_dim"]] * s["depth"]}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
