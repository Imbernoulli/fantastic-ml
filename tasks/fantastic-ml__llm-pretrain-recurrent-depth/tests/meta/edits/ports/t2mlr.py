"""T2Mlr.
Cai et al., "T2MLR: Transformer with Temporal Middle-Layer Recurrence", arXiv:2607.15178, 2026.




















































"""
import math

import torch
import torch.nn as nn

from moe_lm import routing as R


def clamp_rescale(y, eps=1e-6, clamp=5.0):
    """recurrent_residual_to_recurrent_cache_post_norm: detached 1/RMS, clamped to [1/5, 5]."""
    yf = y.detach().float()
    rms = torch.sqrt(torch.mean(yf * yf, dim=-1, keepdim=True) + eps)
    return y * (1.0 / rms).clamp(min=1.0 / clamp, max=clamp).to(y.dtype)


def shift_reset(c, starts):
    prev = torch.cat([torch.zeros_like(c[:, :1]), c[:, :-1]], dim=1)
    return torch.where(starts[..., None], torch.zeros_like(prev), prev)


class T2MLR(nn.Module):
    D_FORWARD = 16
    D_BACKWARD = 4
    PRELUDE_FRAC = 8.0 / 30.0
    CACHE_RESIDUAL = True
    EVAL = "recurrent"

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        L, D = cfg.num_layers, cfg.hidden_dim
        self.L = L
        p = int(round(self.PRELUDE_FRAC * L))
        self.ls, self.le = p, L - p - 1                     # mixer before block ls; cache after block le
        b = 1.0 / math.sqrt(D)
        self.w_rec = R.tag(nn.Parameter(torch.empty(D, D).uniform_(-b, b)), "mechanism_matrix")
        xs = math.sqrt(2.0 / (2 * D + D))                    # xavier normal, gain 1, Linear(2D -> D)
        bb_ = 1.0 / math.sqrt(2 * D)
        self.f_cur = R.tag(nn.Parameter(torch.randn(2 * D, D) * xs), "mechanism_matrix")
        self.f_rec = R.tag(nn.Parameter(torch.randn(2 * D, D) * xs), "mechanism_matrix")
        self.b_cur = R.tag(nn.Parameter(torch.empty(D).uniform_(-bb_, bb_)), "mechanism_vector")
        self.b_rec = R.tag(nn.Parameter(torch.empty(D).uniform_(-bb_, bb_)), "mechanism_vector")
        self.g_cur = R.tag(nn.Parameter(torch.zeros(1)), "mechanism_vector")
        self.g_rec = R.tag(nn.Parameter(torch.zeros(1)), "mechanism_vector")

    def mix(self, x, c):
        r = c @ R.cdt(self.w_rec)
        feats = torch.cat([x, r], dim=-1)
        gr = torch.sigmoid(feats @ R.cdt(self.f_rec) + R.cdt(self.b_rec))
        gc = torch.sigmoid(feats @ R.cdt(self.f_cur) + R.cdt(self.b_cur))
        tr = torch.tanh(self.g_rec.float()).to(x.dtype)
        tc = torch.tanh(self.g_cur.float()).to(x.dtype)
        return x + r * gr * tr + x * gc * tc

    def _mid(self):
        return range(self.ls, self.le + 1)

    def _jacobi(self, tokens, seq, d_forward, d_backward):
        bb = self.backbone
        starts = R.segment_start_mask(seq)
        xs = R.stack(bb, R.embed(bb, tokens), seq, range(self.ls))
        with torch.no_grad():                                 # seed: no mixer; detached (d_backward < d_forward)
            c = shift_reset(R.stack(bb, xs, seq, self._mid()), starts)
        for d in range(d_forward - 1):
            grad = (d_forward - 1 - d) <= d_backward and torch.is_grad_enabled()
            with torch.set_grad_enabled(grad):
                out = R.stack(bb, self.mix(xs, c), seq, self._mid())
                if self.CACHE_RESIDUAL:
                    out = clamp_rescale(out + c)
            if not grad:
                out = out.detach()
            c = shift_reset(out, starts)
        return R.stack(bb, self.mix(xs, c), seq, range(self.ls, self.L))

    def hidden(self, tokens, seq, d_forward=None):
        return self._jacobi(tokens, seq, d_forward or self.D_FORWARD, self.D_BACKWARD)

    def loss(self, tokens, loss_weight, seq, ctx):
        h = self._jacobi(tokens, seq, self.D_FORWARD, self.D_BACKWARD)
        return R.lm_loss_sum(self.backbone, h, tokens, loss_weight)

    # ---- exact recurrence ----
    def decode_init(self, batch, max_len, device):
        bb = self.backbone
        return {"kv": R.new_caches(bb, range(self.L), batch, max_len, device), "c": None}

    def decode_step(self, tok, pos, seg_start, state):
        bb = self.backbone
        x = R.embed(bb, tok[:, None])
        for i in range(self.ls):
            x = R.block_step(bb, i, x, pos, seg_start, state["kv"][i])
        if state["c"] is None:
            c = torch.zeros_like(x)
        else:
            c = torch.where((seg_start == pos)[:, None, None], torch.zeros_like(state["c"]), state["c"])
        x = self.mix(x, c)
        for i in self._mid():
            x = R.block_step(bb, i, x, pos, seg_start, state["kv"][i])
        state["c"] = clamp_rescale(x + c) if self.CACHE_RESIDUAL else x
        for i in range(self.le + 1, self.L):
            x = R.block_step(bb, i, x, pos, seg_start, state["kv"][i])
        return x[:, 0], state


def make_model(cfg, backbone):
    return T2MLR(cfg, backbone)
