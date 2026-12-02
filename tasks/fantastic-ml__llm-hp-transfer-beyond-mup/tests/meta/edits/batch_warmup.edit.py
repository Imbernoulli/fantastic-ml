# Critical-batch-size warmup (Merrill et al., NeurIPS 2025).
_CONTENT = '''class TransferRule:
    """Critical-batch-size warmup (Merrill et al., NeurIPS 2025) on Complete(d)P.

    The batch is doubled (learning rate x sqrt 2) only where the doubling leaves the base proxy's loss within
    TOL of the smaller batch; the switch points are measured on the base proxy and applied after the same
    number of training tokens at every shape.
    """

    INIT_STD = 0.02
    EPS = 1e-8
    BETA1, BETA2 = 0.9, 0.95
    ALPHA = 1.0
    TOL = 0.01
    GRID = (0.25, 0.5, 0.75)
    REFINE = (0.5, 0.25)

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    @staticmethod
    def _const(history):
        return [h for h in history if "f1" not in h["hp"]]

    def _lr_round(self, default_grid, const):
        """The next learning-rate round at the constant base batch: the octave grid, the other weight decays
        at the best learning rate, then the best point +- 1/2 and +- 1/4 octave.  None once it is finished."""
        wd_grid = list(getattr(self, "wd_grid", [default_grid[0]["wd"]]))
        wd0 = default_grid[0]["wd"]
        n0, nw = len(default_grid), len(wd_grid) - 1
        n = len(const)
        if n == 0:
            return [dict(g) for g in default_grid]
        best = min(const, key=lambda h: h["select_loss"])
        b, bw = math.log2(best["hp"]["lr"]), best["hp"]["wd"]
        if nw and n == n0:
            return [{"lr": 2.0 ** b, "wd": w} for w in wd_grid if w != wd0]
        k = (n - n0 - nw) // 2
        if (n - n0 - nw) % 2 or not 0 <= k < len(self.REFINE):
            return None
        d = self.REFINE[k]
        return [{"lr": 2.0 ** (b - d), "wd": bw}, {"lr": 2.0 ** (b + d), "wd": bw}]

    def _warmup(self, history):
        """(base point, f1, f2, next switch point to measure or None).  f1 / f2: the fractions of the base
        proxy's tokens after which the batch doubles (1.0 = never), the earliest grid points whose loss stays
        within TOL of every smaller batch schedule's."""
        best = min(self._const(history), key=lambda h: h["select_loss"])
        seen = {(h["hp"]["f1"], h["hp"]["f2"]): (float("inf") if h["diverged"] else h["select_loss"])
                for h in history if "f1" in h["hp"]}
        l0 = best["select_loss"]
        g = self.GRID
        mid = g[len(g) // 2]
        if (mid, 1.0) not in seen:
            return best, 1.0, 1.0, (mid, 1.0)
        if seen[(mid, 1.0)] <= l0 + self.TOL:           # harmless at the middle point: move the switch earlier
            f1 = mid
            for x in [x for x in reversed(g) if x < mid]:
                if (x, 1.0) not in seen:
                    return best, f1, 1.0, (x, 1.0)
                if seen[(x, 1.0)] > l0 + self.TOL:
                    break
                f1 = x
        else:                                           # harmful: the first later point that is harmless, if any
            f1 = 1.0
            for x in [x for x in g if x > mid]:
                if (x, 1.0) not in seen:
                    return best, f1, 1.0, (x, 1.0)
                if seen[(x, 1.0)] <= l0 + self.TOL:
                    f1 = x
                    break
        if f1 >= 1.0:
            return best, 1.0, 1.0, None
        ref = min(l0, seen[(f1, 1.0)])
        for x in [x for x in g if x > f1]:              # the second doubling, after the first
            if (f1, x) not in seen:
                return best, f1, 1.0, (f1, x)
            if seen[(f1, x)] <= ref + self.TOL:
                return best, f1, x, None
        return best, f1, 1.0, None

    def propose(self, default_grid, history):
        budget = float(getattr(self, "budget", len(default_grid)))
        remaining = int(math.floor(budget - len(history) + 1e-9))
        if remaining <= 0:
            return []
        nxt = self._lr_round(default_grid, self._const(history))
        if nxt is not None:
            return nxt[:remaining]
        best, _f1, _f2, test = self._warmup(history)
        if test is None:
            return []
        return [{"lr": best["hp"]["lr"], "wd": best["hp"]["wd"], "f1": test[0], "f2": test[1]}]

    def select(self, history):
        best, f1, f2, _test = self._warmup(history)
        return {"lr": best["hp"]["lr"], "wd": best["hp"]["wd"], "f1": f1, "f2": f2}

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
        out = {"tensors": tensors, "attn_scale": [1.0 / s["head_dim"]] * s["depth"]}
        b0 = float(s["batch_tokens"] // s["seq_len"])
        pieces = [[0.0, b0]]
        for f in (float(hp.get("f1", 1.0)), float(hp.get("f2", 1.0))):
            at = f * b["tokens"] / s["tokens"]          # the same number of training tokens as on the base proxy
            if f >= 1.0 or not pieces[-1][0] < at < 1.0:
                break
            pieces.append([at, 2.0 * pieces[-1][1]])
        if len(pieces) > 1:
            out["batch_schedule"] = pieces
            out["batch_lr_exp"] = 0.5
        return out
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
