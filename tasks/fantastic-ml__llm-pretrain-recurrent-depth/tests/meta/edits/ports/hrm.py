"""Hrm.
HRM-Text, arXiv:2605.20613, 2026.


















"""
import torch
import torch.nn as nn

from moe_lm import routing as R


class HRM(nn.Module):
    H_CYCLES, L_CYCLES = 2, 3
    BP_MIN, BP_MAX, BP_WARMUP = 2, 5, 0.2

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        L = cfg.num_layers
        self.h_blocks, self.l_blocks = range(0, L // 2), range(L // 2, L)
        z = torch.empty(cfg.hidden_dim).normal_().fmod_(3.0).mul_(1.014762601732121)   # trunc_normal_init_(std=1)
        self.register_buffer("zL_init", z.to(torch.bfloat16), persistent=True)        # bf16, as the repo

    def bp_steps(self, ctx):
        if ctx is None or not self.training:
            return self.BP_MAX
        warm = ctx.num_steps * self.BP_WARMUP
        progress = min(1.0, ctx.step / warm) if warm > 0 else 1.0
        return self.BP_MIN + int(progress * (self.BP_MAX - self.BP_MIN))

    def _module(self, blocks, x, seq):
        return R.rms_norm_np(R.stack(self.backbone, x, seq, blocks))

    def _forward(self, tokens, seq, bp):
        zH = R.embed(self.backbone, tokens)
        zL = self.zL_init.to(zH.dtype).expand_as(zH)
        h_bp = min(self.H_CYCLES, bp - 1)
        l_bp = bp - h_bp
        n_l = self.H_CYCLES * self.L_CYCLES
        grad = torch.is_grad_enabled()
        for i in range(self.H_CYCLES):
            for k in range(i * self.L_CYCLES, (i + 1) * self.L_CYCLES):
                with torch.set_grad_enabled(grad and k >= n_l - l_bp):
                    zL = self._module(self.l_blocks, zL + zH, seq)
            with torch.set_grad_enabled(grad and i >= self.H_CYCLES - h_bp):
                zH = self._module(self.h_blocks, zH + zL, seq)
        return zH

    def hidden(self, tokens, seq):
        return self._forward(tokens, seq, self.BP_MAX)

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self._forward(tokens, seq, self.bp_steps(ctx)), tokens, loss_weight)


def make_model(cfg, backbone):
    return HRM(cfg, backbone)
