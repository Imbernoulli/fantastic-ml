# Straight to Zero (Bergsma et al., ICLR 2025).
_CONTENT = '''class TransferRule:
    """Straight to Zero (Bergsma et al., ICLR 2025)."""

    INIT_STD = 0.02
    EPS = 1e-8

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    def spec(self, hp: dict) -> dict:
        m = self.shape["width"] / self.base["width"]               #
        lr, wd = float(hp["lr"]), float(hp["wd"])
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(self.shape):
            if kind == "norm":
                e = dict(init_std=0.0, mult=1.0, lr=lr, wd=0.0, eps=self.EPS / m)
            elif kind in ("hidden", "hidden_out"):
                e = dict(init_std=self.INIT_STD / math.sqrt(m), mult=1.0, lr=lr / m, wd=wd, eps=self.EPS / m)
            elif kind == "readout":                                    #
                e = dict(init_std=self.INIT_STD, mult=1.0 / m, lr=lr, wd=wd, eps=self.EPS / m)
            else:                                                      #
                e = dict(init_std=self.INIT_STD, mult=1.0, lr=lr, wd=wd, eps=self.EPS / m)
            tensors[name] = e
        scale = 1.0 / self.shape["head_dim"]                           #
        return {"tensors": tensors, "attn_scale": [scale] * self.shape["depth"],
                "schedule": {"shape": "linear", "warmup_frac": 0.1, "final_frac": 0.0}}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
