# Muon is Scalable for LLM Training (Liu et al., 2025).
_CONTENT = '''class TransferRule:
    """Muon is Scalable for LLM Training (Liu et al., 2025)."""

    INIT_STD = 0.02
    EPS = 1e-8

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    def spec(self, hp: dict) -> dict:
        s = self.shape
        lr, wd = float(hp["lr"]), float(hp["wd"])
        muon = s["optimizer"] == "muon"
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(s):
            if kind == "norm":
                e = dict(init_std=0.0, mult=1.0, lr=lr, wd=0.0, eps=self.EPS)
            elif kind in ("hidden", "hidden_out") and muon:
                A, B = fan_out, fan_in                                 #
                t_lr = lr * 0.2 * math.sqrt(max(A, B)) / math.sqrt(max(1.0, A / B))
                e = dict(init_std=self.INIT_STD, mult=1.0, lr=t_lr, wd=wd * lr / t_lr, eps=self.EPS)
            else:
                e = dict(init_std=self.INIT_STD, mult=1.0, lr=lr, wd=wd, eps=self.EPS)
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [s["head_dim"] ** -0.5] * s["depth"]}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
