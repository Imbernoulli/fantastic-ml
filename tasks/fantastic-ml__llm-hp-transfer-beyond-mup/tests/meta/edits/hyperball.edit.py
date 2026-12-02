# Hyperball (Wen et al., arXiv:2606.16899).
_CONTENT = '''class TransferRule:
    """Hyperball (Wen et al., arXiv:2606.16899)."""

    ADAM_RATIO = 0.000656 / 0.00630
    EPS0 = 1.85e-8
    BETA1, BETA2 = 0.9, 0.9999
    EMB_STD = 0.02
    RATIOS = (-2.0, -1.0, 1.0, 2.0)
    BETA2S = (0.95, 0.99)

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    #
    def propose(self, default_grid, history):
        budget = int(round(getattr(self, "budget", len(default_grid))))
        remaining = budget - len(history)
        if remaining <= 0:
            return []
        z = {"ar": 0.0, "b2": self.BETA2}
        if not history:
            return [dict(lr=g["lr"], wd=0.0, **z) for g in default_grid][:remaining]
        n = len(default_grid)
        best = min(history, key=lambda h: h["select_loss"])["hp"]
        blg = math.log2(best["lr"])
        k = len(history)
        if k == n:
            pts = [dict(best, lr=2.0 ** (blg + d)) for d in (-0.5, 0.5)]
        elif k == n + 2:
            pts = [dict(best, ar=r) for r in self.RATIOS]
        elif k == n + 2 + len(self.RATIOS):
            pts = [dict(best, lr=2.0 ** (blg + d)) for d in (-0.25, 0.25)]
        elif k == n + 4 + len(self.RATIOS):
            pts = [dict(best, b2=b) for b in self.BETA2S]
        else:
            return []
        return pts[:remaining]

    #
    def spec(self, hp: dict) -> dict:
        s, b = self.shape, self.base
        mB = s["batch_tokens"] / b["batch_tokens"]
        mT = s["tokens"] / b["tokens"]
        lr0 = float(hp["lr"])
        ratio = self.ADAM_RATIO * 2.0 ** float(hp.get("ar", 0.0))
        beta2 = min(0.9999, max(0.9, float(hp.get("b2", self.BETA2)) ** mB))
        eta = lr0 * math.sqrt(mB) * mT ** -0.3
        adam_lr = lr0 * ratio * math.sqrt(mB / mT)
        eps = min(1e-6, self.EPS0 * math.sqrt(mT / mB))
        opt = dict(eps=eps, beta1=self.BETA1, beta2=beta2)
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(s):
            if kind in ("hidden", "hidden_out", "readout"):
                e = dict(init_std=1.0 / math.sqrt(fan_in), mult=1.0, lr=eta, wd=0.0, u_norm=1.0, w_norm=1.0, **opt)
            elif kind == "norm":
                e = dict(init_std=0.0, mult=1.0, lr=adam_lr, wd=0.0, **opt)
            else:
                e = dict(init_std=self.EMB_STD, mult=1.0, lr=adam_lr, wd=0.0, **opt)
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [1.0 / math.sqrt(s["head_dim"])] * s["depth"],
                "schedule": {"shape": "wsd", "warmup_frac": 0.1, "decay_frac": 0.2, "final_frac": 0.0},
                "clip": 0.1}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
