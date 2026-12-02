# u-muP (Blake et al., ICLR 2025).
_CONTENT = '''class TransferRule:
    """u-muP (Blake et al., ICLR 2025)."""

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    def spec(self, hp: dict) -> dict:
        s = self.shape
        lr = float(hp["lr"])
        lam = float(hp["wd"]) * lr                                      #
        ab = dict(eps=1e-8, beta1=0.9, beta2=0.999)
        eta = lr * 2.0 ** 10
        depth = s["depth"] ** -0.5
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(s):
            in_stack = name.startswith("h.")
            if kind == "norm":                                          #
                e = dict(init_std=0.0, mult=1.0, lr=0.0, wd=0.0, **ab)
            elif kind == "readout":
                e = dict(init_std=1.0, mult=1.0, lr=eta, **ab)
            else:                                                       #
                width_in = fan_in if kind != "embedding" else fan_out
                e = dict(init_std=1.0, mult=1.0, lr=eta * width_in ** -0.5 * (depth if in_stack else 1.0), **ab)
            if "wd" not in e:
                e["wd"] = lam / e["lr"]
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [1.0 / s["head_dim"]] * s["depth"], "unit_scaled": True}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
