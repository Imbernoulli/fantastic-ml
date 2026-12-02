"""Attention Residuals — Kimi Team, arXiv:2603.15031 (2026).
































"""
import torch
import torch.nn as nn

from moe_lm import routing as R


class AttnRes(nn.Module):
    # Pseudo-query step size: the pseudo-query is w = QUERY_SCALE * w', with w' the zero-initialised
    # parameter. Adam moves w' by a scale-free amount, so this multiplies the pseudo-queries' effective
    # learning rate by QUERY_SCALE and changes nothing else (same optimizer, schedule and other rates).
    # The paper sets no separate rate for them (its variants share the baseline's hyperparameters,
    # Sec. 5.1); 0.03 is the best of x3 / x1 / x0.1 / x0.03 on held-out loss.
    QUERY_SCALE = 0.03

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        D, L = cfg.hidden_dim, cfg.num_layers
        self.eps = cfg.layer_norm_eps
        n_sites = 2 * L + 1
        self.query = R.tag(nn.Parameter(torch.zeros(n_sites, D)), "mechanism_vector")
        self.norm_weight = R.tag(nn.Parameter(torch.ones(n_sites, D)), "mechanism_vector")

    def _mix(self, site, vals, rinv):
        """sum_i softmax_i(w_site^T RMSNorm_site(v_i)) v_i over the sources so far."""
        w = (self.QUERY_SCALE * self.query[site] * self.norm_weight[site]).to(vals[0].dtype)
        logits = torch.stack([(v @ w).float() * r for v, r in zip(vals, rinv)], 0)     # [n, B, S]
        a = torch.softmax(logits, 0).to(vals[0].dtype)
        out = a[0][..., None] * vals[0]
        for i in range(1, len(vals)):
            out = out + a[i][..., None] * vals[i]
        return out

    def _add(self, vals, rinv, v):
        vals.append(v)
        rinv.append(torch.rsqrt(v.float().pow(2).mean(-1) + self.eps))

    def hidden(self, tokens, seq):
        bb = self.backbone
        vals, rinv = [], []
        self._add(vals, rinv, R.embed(bb, tokens))
        site = 0
        for blk in bb.blocks:
            self._add(vals, rinv, R.attn_delta(blk, self._mix(site, vals, rinv), seq))
            site += 1
            self._add(vals, rinv, R.mlp_delta(blk, self._mix(site, vals, rinv))[0])
            site += 1
        return self._mix(site, vals, rinv)

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)


def make_model(cfg, backbone):
    return AttnRes(cfg, backbone)
