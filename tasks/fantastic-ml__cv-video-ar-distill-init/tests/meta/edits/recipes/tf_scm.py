"""Teacher-forcing continuous-time consistency distillation (TF-sCM) -- Causal-rCM
(Zheng, He, Zhao et al., arXiv:2606.25473).

Port of NVlabs/rcm rcm/models/t2v_model_causal.py:_tf_scm_step with the
causal_wan2pt1_1pt3B_res480p_t2v_tf_scm config and the T2VCausalConfig defaults:
  * t ~ LogNormal(p_mean -0.8, p_std 1.6) in sigma, mapped to RF time t = s / (s + 1);
  * x_t = (1 - t) x0 + t eps from the GT clip; F_teacher = the causal teacher's CFG 3.0
    velocity at (x_t, t), teacher forcing on the clean GT clip;
  * the tangent dF_theta/dt along (dx/dt = F_teacher, dt/dt = 1), clean context held
    fixed, by forward-mode JVP through the student (no gradient);
  * g = -(F_theta_sg - F_teacher) - r(it) * t * dF_theta/dt, r(it) = min(1, it / 1000)
    (tangent_warmup 1000), NaN rows zeroed, g <- g / (||g||_2 + 0.1) per clip;
  * loss = 100 * ||F_theta - F_theta_sg - g||^2 summed over the clip;
  * AdamW lr 2e-6, betas (0.0, 0.999), weight decay 0.01, no gradient clipping;
  * power-function EMA with rate 0.1, the EMA is exported.
The JVP runs on a bf16 copy of the current student weights (refreshed every step)
with the attention routed through taskrt_vidinit.jvp_attention (flex attention has no
forward-mode derivative); time enters the network as t * 1000.
Teacher: the task's frozen Stage-1 model (the paper uses a 14B causal teacher).
Budget adaptation (the only deviation): the paper runs 1K iterations at batch 32
(Table 3); here the batch is set so the budget is spent in 1K optimizer steps.
"""
import numpy as np
import torch

from taskrt_vidinit import jvp_attention as J

OFFICIAL_STEPS = 1000
LR, BETAS, WD = 2e-6, (0.0, 0.999), 0.01
CFG, P_MEAN, P_STD, WARMUP, LOSS_SCALE, EMA_RATE = 3.0, -0.8, 1.6, 1000, 100.0, 0.1
UNITS_PER_SAMPLE = 7.0      # teacher CFG (2) + JVP (2) + student fwd/bwd (3)


def _clean(n):
    return (n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", ""))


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
        self.jvp_net = ctx.make_model("stage1", causal=True, dtype=torch.bfloat16)
        self.jvp_params = dict(self.jvp_net.named_parameters())
        self.it = 0

    def setup(self):
        print(f"TF-sCM batch {self.batch}", flush=True)

    def finished(self):
        return False

    def _refresh_jvp_net(self):
        with torch.no_grad():
            for n, p in self.student.named_parameters():
                self.jvp_params[_clean(n)].copy_(p.detach().to(torch.bfloat16))

    def step(self, it):
        ctx = self.ctx
        self._refresh_jvp_net()
        self.opt.zero_grad(set_to_none=True)
        warm = 1.0 if WARMUP == 0 else min(1.0, self.it / WARMUP)
        net = self.jvp_net
        tot = 0.0
        for _ in range(self.batch):
            di = ctx.data.next_indices(1)
            x0 = ctx.data.latents(di)
            cond, uncond = ctx.data.cond(di), ctx.data.uncond(1)
            B, Fn = x0.shape[:2]
            sigma = torch.exp(torch.randn(B, 1, device=ctx.device, dtype=torch.float64) * P_STD + P_MEAN)
            t = (sigma / (sigma + 1)).clamp(0.0, 1.0).float()
            t_bt = t.expand(B, Fn)
            t5 = t[:, :, None, None, None]
            xt = (1 - t5) * x0 + t5 * torch.randn_like(x0)
            clean = x0.to(torch.bfloat16)
            with torch.no_grad():
                vc, _ = ctx.teacher(xt.to(torch.bfloat16), cond, t_bt * 1000.0, clean_x=clean)
                vu, _ = ctx.teacher(xt.to(torch.bfloat16), uncond, t_bt * 1000.0, clean_x=clean)
                f_teacher = vu.float() + CFG * (vc.float() - vu.float())
                emb = cond["prompt_embeds"]
                clean_p = clean.permute(0, 2, 1, 3, 4)

                def v_of(x, tau):
                    return net.model(x.permute(0, 2, 1, 3, 4), t=tau, context=emb, seq_len=net.seq_len,
                                     clean_x=clean_p).permute(0, 2, 1, 3, 4)

                with J.exact_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
                    _, t_v = torch.func.jvp(v_of, (xt.to(torch.bfloat16), (t_bt * 1000.0).to(torch.bfloat16)),
                                            (f_teacher.to(torch.bfloat16),
                                             torch.full_like(t_bt, 1000.0, dtype=torch.bfloat16)))
                t_v = t_v.float()
            f_theta, _ = self.student(xt.to(torch.bfloat16), cond, t_bt * 1000.0, clean_x=clean)
            f_theta = f_theta.float()
            f_sg = f_theta.detach().clone()
            g = -(f_sg - f_teacher) - warm * t5 * t_v
            bad = torch.isnan(g).flatten(1).any(1) | torch.isnan(f_theta).flatten(1).any(1)
            if bad.any():
                m = bad.view(B, 1, 1, 1, 1).expand_as(g)
                g = torch.where(m, torch.zeros_like(g), g)
                f_theta = torch.where(m, torch.zeros_like(f_theta), f_theta)
                f_sg = torch.where(m, torch.zeros_like(f_sg), f_sg)
            g = g.double() / (g.double().norm(p=2, dim=(1, 2, 3, 4), keepdim=True) + 0.1)
            loss = LOSS_SCALE * ((f_theta - f_sg - g) ** 2).sum(dim=(1, 2, 3, 4)).mean()
            (loss / self.batch).backward()
            tot += loss.item()
        self.opt.step()
        beta = (1 - 1 / (self.it + 1)) ** (self.gamma + 1) if self.it >= 1 else 0.0
        self.it += 1
        with torch.no_grad():
            for n, p in self.student.named_parameters():
                self.ema[_clean(n)].mul_(beta).add_(p.detach().float(), alpha=1.0 - beta)
        return {"loss": tot / self.batch, "warm": warm}

    def export(self):
        out = dict(self.template)
        out.update({k: v.detach().cpu() for k, v in self.ema.items()})
        return out
