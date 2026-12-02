# Complete(d)P (Mlodozeniec et al., ICLR 2026).
_CONTENT = '''class TransferRule:
    """Complete(d)P (Mlodozeniec et al., ICLR 2026)."""

    INIT_STD = 0.02
    EPS = 1e-8
    BETA1, BETA2 = 0.9, 0.95
    ALPHA = 1.0

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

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
