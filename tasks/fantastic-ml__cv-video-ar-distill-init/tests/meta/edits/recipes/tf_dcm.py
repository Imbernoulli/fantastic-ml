"""Teacher-forcing discrete-time consistency distillation (TF-dCM) -- Causal-rCM
(Zheng, He, Zhao et al., arXiv:2606.25473).

Port of NVlabs/rcm rcm/models/t2v_model_causal.py:_tf_dcm_step with the
causal_wan2pt1_1pt3B_res480p_t2v_tf_dcm config (rcm/configs/experiments/causal_rcm/
wan2pt1_t2v.py) and the T2VCausalConfig defaults:
  * continuous position on a 48-interval grid: u ~ U[0, 1 - du), du = 1/48,
    s_k = 1 - (u + k du), t_k = shift_3(s_k) (RF time, sample_timestep_shift 3);
  * x_t0 = (1 - t0) x0 + t0 eps from the GT clip; the causal teacher (teacher forcing
    on the GT clip, CFG 3.0 on the velocity) takes ONE Euler step t0 -> t1
    (dcm_skipping_interval_steps 1);
  * x0 predictions from the velocity, x0 = x_t - t v; the target is the CURRENT student
    at (x_t1, t1) without gradient (no EMA target), both with the clean GT context;
  * loss = 100 * sum over frames of the per-frame mean squared error (loss_scale 100);
  * AdamW lr 2e-6, betas (0.0, 0.999), weight decay 0.01, no gradient clipping
    (grad_clip False);
  * power-function EMA with rate 0.1 (EMAConfig, ema_beta()), the EMA is exported.
The network sees time as t * 1000 (rectified_flow_t_scaling_factor), the same scale
the Causal-Forcing model uses.  Teacher: the task's frozen Stage-1 model (the paper
distils from a 14B causal teacher; the teacher is fixed by the task).
Budget adaptation (the only deviation): the paper runs 10K iterations at batch 32
(Table 3); here the batch is set so the budget is spent in 10K optimizer steps
(at least 1 clip per step).
"""
import numpy as np
import torch

OFFICIAL_STEPS = 10000
LR, BETAS, WD = 2e-6, (0.0, 0.999), 0.01
CFG, TOTAL, SHIFT, LOSS_SCALE, EMA_RATE = 3.0, 48, 3.0, 100.0, 0.1
UNITS_PER_SAMPLE = 6.0      # teacher CFG (2) + student target (1) + student fwd/bwd (3)


def _clean(n):
    return (n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", ""))


def _shift(u, s):
    return s * u / (1 + (s - 1) * u)


class InitializationRecipe:
    def __init__(self, ctx):
        self.ctx = ctx
        self.student = ctx.student
        self.opt = torch.optim.AdamW([p for p in self.student.parameters() if p.requires_grad],
                                     lr=LR, betas=BETAS, weight_decay=WD)
        self.batch = max(1, int(round(ctx.meter.budget / (UNITS_PER_SAMPLE * OFFICIAL_STEPS))))
        self.template = ctx.stage1_state_dict()
        trainable = {_clean(n) for n, p in self.student.named_parameters() if p.requires_grad}
        self.ema = {k: v.to(ctx.device, torch.float32) for k, v in self.template.items() if k in trainable}
        s = EMA_RATE
        self.gamma = float(np.roots([1, 7, 16 - s ** -2, 12 - s ** -2]).real.max())
        self.it = 0

    def setup(self):
        print(f"TF-dCM batch {self.batch}", flush=True)

    def finished(self):
        return False

    def _v(self, net, x, t_bt, cond, clean):
        flow, _ = net(x, cond, t_bt * 1000.0, clean_x=clean)
        return flow.float()

    def step(self, it):
        ctx = self.ctx
        self.opt.zero_grad(set_to_none=True)
        du = 1.0 / TOTAL
        tot = 0.0
        for _ in range(self.batch):
            di = ctx.data.next_indices(1)
            x0 = ctx.data.latents(di)
            cond, uncond = ctx.data.cond(di), ctx.data.uncond(1)
            B, Fn = x0.shape[:2]
            u = torch.rand(B, 1, device=ctx.device, dtype=torch.float64) * (1.0 - du)
            t0 = _shift(1.0 - u, SHIFT).float()
            t1 = _shift(1.0 - (u + du), SHIFT).float()
            t0_bt, t1_bt = t0.expand(B, Fn), t1.expand(B, Fn)
            eps = torch.randn_like(x0)
            xt = (1 - t0[:, :, None, None, None]) * x0 + t0[:, :, None, None, None] * eps
            clean = x0.to(torch.bfloat16)
            v = self._v(self.student, xt.to(torch.bfloat16), t0_bt, cond, clean)
            x0_pred = xt - t0[:, :, None, None, None] * v
            with torch.no_grad():
                vc = self._v(ctx.teacher, xt.to(torch.bfloat16), t0_bt, cond, clean)
                vu = self._v(ctx.teacher, xt.to(torch.bfloat16), t0_bt, uncond, clean)
                vt = vu + CFG * (vc - vu)
                x1 = xt - (t0 - t1)[:, :, None, None, None] * vt
                v1 = self._v(self.student, x1.to(torch.bfloat16), t1_bt, cond, clean)
                x0_prev = x1 - t1[:, :, None, None, None] * v1
            loss = LOSS_SCALE * ((x0_pred - x0_prev) ** 2).mean(dim=(2, 3, 4)).sum(dim=1).mean()
            (loss / self.batch).backward()
            tot += loss.item()
        self.opt.step()
        # rcm ema_beta(iteration): 0 at iteration 0, then (1 - 1/(i+1))^(gamma+1)
        beta = (1 - 1 / (self.it + 1)) ** (self.gamma + 1) if self.it >= 1 else 0.0
        self.it += 1
        with torch.no_grad():
            for n, p in self.student.named_parameters():
                self.ema[_clean(n)].mul_(beta).add_(p.detach().float(), alpha=1.0 - beta)
        return {"loss": tot / self.batch, "ema_beta": beta}

    def export(self):
        out = dict(self.template)
        out.update({k: v.detach().cpu() for k, v in self.ema.items()})
        return out
