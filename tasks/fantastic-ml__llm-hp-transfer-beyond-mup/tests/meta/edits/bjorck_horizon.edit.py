# Scaling Optimal LR Across Token Horizons (Bjorck et al., ICLR 2025).
_CONTENT = '''class TransferRule:
    """Scaling Optimal LR Across Token Horizons (Bjorck et al., ICLR 2025)."""

    INIT_STD = 0.02
    EPS = 1e-8

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    def spec(self, hp: dict) -> dict:
        s, b = self.shape, self.base
        m = s["width"] / b["width"]                                    #
        lr, wd = float(hp["lr"]), float(hp["wd"])
        wd_scale = 1.0                                                 #
        lr = lr * (b["tokens"] / s["tokens"]) ** 0.32                  #
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(s):
            if kind == "norm":
                e = dict(init_std=0.0, mult=1.0, lr=lr, wd=0.0, eps=self.EPS / m)
            elif kind in ("hidden", "hidden_out"):                     #
                e = dict(init_std=self.INIT_STD / math.sqrt(m), mult=1.0, lr=lr / m, wd=wd, eps=self.EPS / m)
            elif kind == "readout":
                e = dict(init_std=self.INIT_STD, mult=1.0 / m, lr=lr, wd=wd * wd_scale, eps=self.EPS / m)
            else:
                e = dict(init_std=self.INIT_STD, mult=1.0, lr=lr, wd=wd * wd_scale, eps=self.EPS / m)
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [1.0 / s["head_dim"]] * s["depth"]}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
