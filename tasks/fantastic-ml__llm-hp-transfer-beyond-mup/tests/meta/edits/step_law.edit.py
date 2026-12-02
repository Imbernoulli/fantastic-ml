# Step Law (Li et al., 2025).
_CONTENT = '''def _n_nonembed(shape):                                               #
    return sum(fi * fo if k != "norm" else fo for _n, k, fi, fo in tensor_names(shape)
               if k not in ("embedding", "readout"))


class TransferRule:
    """Step Law (Li et al., 2025)."""

    INIT_STD = 0.02
    EPS = 1e-8
    LR_N, LR_D, B_D = -0.713, 0.307, 0.571
    BASE_BATCH = 128

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    def spec(self, hp: dict) -> dict:
        s, b = self.shape, self.base
        rN, rD = _n_nonembed(s) / _n_nonembed(b), s["tokens"] / b["tokens"]
        lr = float(hp["lr"]) * rN ** self.LR_N * rD ** self.LR_D
        wd = float(hp["wd"])
        bs = float(min(1024, max(16, 16 * round(self.BASE_BATCH * rD ** self.B_D / 16))))
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(s):
            if kind == "norm":
                e = dict(init_std=0.0, mult=1.0, lr=lr, wd=0.0, eps=self.EPS)
            else:
                e = dict(init_std=self.INIT_STD, mult=1.0, lr=lr, wd=wd, eps=self.EPS)
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [1.0 / math.sqrt(s["head_dim"])] * s["depth"],
                "batch_seqs": bs}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
