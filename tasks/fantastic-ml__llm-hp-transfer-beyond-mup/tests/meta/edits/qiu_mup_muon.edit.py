# muP for Muon (Qiu et al., NeurIPS 2025).
_CONTENT = '''class TransferRule:
    """muP for Muon (Qiu et al., NeurIPS 2025)."""

    EPS = 1e-6
    EMBED_STD = 0.1

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    def spec(self, hp: dict) -> dict:
        s, b = self.shape, self.base
        m = s["width"] / b["width"]
        lr = float(hp["lr"])
        lam = float(hp["wd"]) * lr / m                                 #
        muon = s["optimizer"] == "muon"
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(s):
            if kind == "norm":                                          #
                e = dict(init_std=0.0, mult=1.0, lr=0.0, wd=0.0, eps=self.EPS)
            elif kind in ("hidden", "hidden_out"):
                std = 0.0 if kind == "hidden_out" else s["width"] ** -0.5
                if muon:                                                #
                    t_lr = lr / math.sqrt(max(1.0, fan_out / fan_in))
                else:                                                   #
                    t_lr = lr / m
                e = dict(init_std=std, mult=1.0, lr=t_lr, wd=lam / t_lr, eps=self.EPS)
            elif kind == "readout":
                e = dict(init_std=0.0, mult=1.0, lr=lr / m, wd=lam / (lr / m), eps=self.EPS)
            else:
                e = dict(init_std=self.EMBED_STD, mult=1.0, lr=lr, wd=lam / lr, eps=self.EPS)
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [s["head_dim"] ** -0.5] * s["depth"]}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
