# Complete(d)P with proxy search (Mlodozeniec et al., ICLR 2026).
_CONTENT = '''class TransferRule:
    """Complete(d)P with proxy search (Mlodozeniec et al., ICLR 2026)."""

    INIT_STD = 0.02
    EPS = 1e-8
    BETA1, BETA2 = 0.9, 0.95
    ALPHA = 1.0
    KNOBS = ("m_emb", "m_attn", "m_mlp", "m_out", "m_wd")
    ROUND = 4
    R0, SHRINK = 1.0, 0.7
    SEED = 2512

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    #
    def _rng(self, k):
        state = [self.SEED * 1000003 + 7919 * k]

        def uniform():
            state[0] = (6364136223846793005 * state[0] + 1442695040888963407) % (2 ** 64)
            return (state[0] >> 11) / float(2 ** 53)
        return uniform

    def propose(self, default_grid, history):
        budget = int(round(getattr(self, "budget", len(default_grid))))
        wd_grid = list(getattr(self, "wd_grid", [default_grid[0]["wd"]]))
        wd0 = default_grid[0]["wd"]
        zero = {m: 0.0 for m in self.KNOBS}
        remaining = budget - len(history)
        if remaining <= 0:
            return []
        if not history:
            return [dict(g, **zero) for g in default_grid][:remaining]
        n_lr = len(default_grid)
        best = min(history, key=lambda h: h["select_loss"])
        stages = [n_lr]
        if len(wd_grid) > 1:
            stages.append(stages[-1] + len(wd_grid) - 1)
        stages.append(stages[-1] + 2)
        if len(history) < stages[-1]:
            blg, bwd = math.log2(best["hp"]["lr"]), best["hp"]["wd"]
            if len(wd_grid) > 1 and len(history) == n_lr:
                pts = [{"lr": 2.0 ** blg, "wd": w} for w in wd_grid if w != wd0]
            else:
                pts = [{"lr": 2.0 ** (blg - 0.5), "wd": bwd}, {"lr": 2.0 ** (blg + 0.5), "wd": bwd}]
            return [dict(p, **zero) for p in pts][:remaining]
        #
        r = self.R0
        centre = min(history[:stages[-1]], key=lambda h: h["select_loss"])
        pos, rnd = stages[-1], 1
        while pos < len(history):
            chunk = history[pos:pos + self.ROUND]
            cb = min(chunk, key=lambda h: h["select_loss"])
            if cb["select_loss"] < centre["select_loss"]:
                centre = cb
            else:
                r *= self.SHRINK
            pos += len(chunk)
            rnd += 1
        u = self._rng(rnd)
        c_lr = math.log2(centre["hp"]["lr"])
        out = []
        for _ in range(min(self.ROUND, remaining)):
            hp = {"lr": 2.0 ** (c_lr + r * (2.0 * u() - 1.0)), "wd": centre["hp"]["wd"]}
            for m in self.KNOBS:
                hp[m] = centre["hp"][m] + r * (2.0 * u() - 1.0)
            out.append(hp)
        return out

    #
    def spec(self, hp: dict) -> dict:
        s, b = self.shape, self.base
        mN, mL = s["width"] / b["width"], s["depth"] / b["depth"]
        mB, mD = s["batch_tokens"] / b["batch_tokens"], s["tokens"] / b["tokens"]
        a = self.ALPHA
        sb, sd = math.sqrt(mB / mD), math.sqrt(mD / mB)
        k_emb, k_attn, k_mlp, k_out = (2.0 ** float(hp.get(m, 0.0)) for m in ("m_emb", "m_attn", "m_mlp", "m_out"))
        k_wd = 2.0 ** float(hp.get("m_wd", 0.0))
        lr, wd = float(hp["lr"]) * sb, float(hp["wd"]) * sb * k_wd
        betas = dict(beta1=1.0 - (1.0 - self.BETA1) * mB / mD, beta2=1.0 - (1.0 - self.BETA2) * mB / mD)
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(s):
            if kind == "hidden" or kind == "hidden_out":
                k = k_attn if ".attn." in name else k_mlp
                e = dict(init_std=self.INIT_STD / math.sqrt(mN), mult=mL ** (-a) if kind == "hidden_out" else 1.0,
                         lr=k * lr / mN * mL ** (a - 1.0), wd=wd * mN, eps=self.EPS / mN * mL ** (-a) * sd)
            elif kind == "norm" and name != "ln_f":
                e = dict(init_std=0.0, mult=1.0, lr=lr * mL ** (a - 1.0), wd=0.0, eps=self.EPS / mN * mL ** (-a) * sd)
            elif name == "ln_f":
                e = dict(init_std=0.0, mult=1.0, lr=lr, wd=0.0, eps=self.EPS * sd)
            elif kind == "readout":
                e = dict(init_std=self.INIT_STD / mN, mult=1.0, lr=k_out * lr / mN, wd=wd * mN, eps=self.EPS * sd)
            else:
                e = dict(init_std=self.INIT_STD, mult=1.0, lr=k_emb * lr, wd=wd, eps=self.EPS / mN * sd)
            e.update(betas)
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [1.0 / s["head_dim"]] * s["depth"]}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
