# Power Lines (Bergsma et al., NeurIPS 2025).
_CONTENT = '''def _n_params(shape):                                                  #
    return sum(fi * fo if k != "norm" else fo for _n, k, fi, fo in tensor_names(shape))


class TransferRule:
    """Power Lines (Bergsma et al., NeurIPS 2025).
    """

    INIT_STD = 0.02
    EPS = 1e-8
    B_EXP = 0.383
    TAU_EXP = -0.527
    BASE_BATCH = 128                                                   #

    def __init__(self, shape: dict, base: dict):
        self.shape, self.base = dict(shape), dict(base)

    def batch(self, shape):
        b = self.BASE_BATCH * (shape["tokens"] / self.base["tokens"]) ** self.B_EXP
        return float(min(1024, max(16, 16 * round(b / 16))))

    def spec(self, hp: dict) -> dict:
        s, b = self.shape, self.base
        m = s["width"] / b["width"]                                    #
        lr, wd = float(hp["lr"]), float(hp["wd"])
        bs, bb = self.batch(s), self.batch(b)
        n_s, n_b = _n_params(s), _n_params(b)
        tpp_s, tpp_b = s["tokens"] / n_s, b["tokens"] / n_b
        wd_scale = (bs / bb) * (b["tokens"] / s["tokens"]) * (tpp_s / tpp_b) ** (-self.TAU_EXP)
        tensors = {}
        for name, kind, fan_in, fan_out in tensor_names(s):
            if kind == "norm":
                e = dict(init_std=0.0, mult=1.0, lr=lr, wd=0.0, eps=self.EPS / m)
            elif kind in ("hidden", "hidden_out"):                     #
                e = dict(init_std=self.INIT_STD / math.sqrt(m), mult=1.0, lr=lr / m, wd=wd * m * wd_scale,
                         eps=self.EPS / m)
            elif kind == "readout":
                e = dict(init_std=self.INIT_STD, mult=1.0 / m, lr=lr, wd=wd * wd_scale, eps=self.EPS / m)
            else:
                e = dict(init_std=self.INIT_STD, mult=1.0, lr=lr, wd=wd * wd_scale, eps=self.EPS / m)
            tensors[name] = e
        return {"tensors": tensors, "attn_scale": [1.0 / s["head_dim"]] * s["depth"], "batch_seqs": bs,
                "schedule": {"shape": "linear", "warmup_frac": 0.1, "final_frac": 0.0}}
'''
OPS = [{"op": "replace", "file": "nanoGPT/taskrt_hp_transfer_rule.py", "start_line": 85, "end_line": 110, "content": _CONTENT}]
