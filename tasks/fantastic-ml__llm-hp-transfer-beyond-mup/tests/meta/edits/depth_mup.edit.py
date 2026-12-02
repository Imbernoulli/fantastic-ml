# Depth-muP (Yang, Yu, Zhu & Hayou, ICLR 2024).
ALPHA = 0.5
_CONTENT = '''class TransferRule:
    """Depth-muP (Yang, Yu, Zhu & Hayou, ICLR 2024)."""

    INIT_STD = 0.02
    EPS = 1e-8
    ALPHA = 0.5

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    def spec(self, hp: dict) -> dict:
        s = self.shape
        m = self.shape["width"] / self.base["width"]               #
        mL = self.shape["depth"] / self.base["depth"]              #
        a = self.ALPHA
        lr, wd = float(hp["lr"]), float(hp["wd"])
        depth_lr = mL ** (a - 1.0)
        emb_eps, hid_eps = self.EPS / m, self.EPS / m * mL ** (-a)
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(self.shape):
            if name == "ln_f":
                e = dict(init_std=0.0, mult=1.0, lr=lr, wd=0.0, eps=emb_eps)
            elif kind == "norm":
                e = dict(init_std=0.0, mult=1.0, lr=lr * depth_lr, wd=0.0, eps=hid_eps)
            elif kind in ("hidden", "hidden_out"):
                mult = mL ** (-a) if kind == "hidden_out" else 1.0      #
                e = dict(init_std=self.INIT_STD / math.sqrt(m), mult=mult, lr=lr / m * depth_lr, wd=wd * m,
                         eps=hid_eps)
            elif kind == "readout":
                e = dict(init_std=self.INIT_STD, mult=1.0 / m, lr=lr, wd=wd, eps=emb_eps)
            else:
                e = dict(init_std=self.INIT_STD, mult=1.0, lr=lr, wd=wd, eps=emb_eps)
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [1.0 / self.shape["head_dim"]] * self.shape["depth"]}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
