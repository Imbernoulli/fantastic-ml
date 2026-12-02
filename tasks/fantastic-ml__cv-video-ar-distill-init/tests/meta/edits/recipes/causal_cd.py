"""Causal consistency distillation -- Causal Forcing++ (Zhao et al., arXiv:2605.15141).

Port of thu-ml/Causal-Forcing @8202903 model/naive_consistency.py +
trainer/naive_cd.py + configs/causal_cd_framewise.yaml:
  * discrete CD on the 48-step shift-5 grid; one index n in [0, 47) per clip;
  * x_t = the GT clip noised to t_n (no trajectory data); the multi-step AR teacher
    (teacher forcing on the GT clip, CFG 3.0 with the Wan negative prompt) takes one
    Euler step to t_{n+1};
  * loss = MSE(student x0(x_t, t_n), EMA x0(x_{t_{n+1}}, t_{n+1})), both with the GT
    clip as clean context;
  * AdamW lr 2e-6, betas (0.0, 0.999), weight decay 0.01, grad-norm clip 10; EMA decay
    0.99 updated after every step (fp32 shadow, bf16 forward copy, as EMA_FSDP +
    FSDP mixed precision); the EMA is exported once step > ema_start_step = 200,
    the raw student before that (official save()).
Budget adaptation (the only deviation): the official run is 3K steps (Causal
Forcing App. D; README ">= 3K") at global batch 64; here the batch is set so the
budget is spent in the official 3K optimizer steps.
"""
import random

import torch
import torch.nn.functional as F

from utils.scheduler import FlowMatchScheduler

OFFICIAL_STEPS = 3000
LR, BETAS, WD, CLIP = 2e-6, (0.0, 0.999), 0.01, 10.0
CFG, N, EMA, EMA_START = 3.0, 48, 0.99, 200
UNITS_PER_SAMPLE = 6.0      # 2 teacher forwards (CFG) + EMA forward + student fwd/bwd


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
        self.sch = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        self.sch.set_timesteps(num_inference_steps=N, denoising_strength=1.0)
        self.sch.sigmas = self.sch.sigmas.to(ctx.device)
        self.sch.timesteps = self.sch.timesteps.to(ctx.device)
        self.template = ctx.stage1_state_dict()
        trainable = {_clean(n) for n, p in self.student.named_parameters() if p.requires_grad}
        self.shadow = {k: v.to(ctx.device, torch.float32) for k, v in self.template.items() if k in trainable}
        assert len(self.shadow) == len(trainable)
        self.ema_net = ctx.make_model("stage1", causal=True, dtype=torch.bfloat16)
        self.ema_params = dict(self.ema_net.named_parameters())
        self.n_steps = 0

    def setup(self):
        print(f"causal CD batch {self.batch}", flush=True)

    def finished(self):
        return False

    @torch.no_grad()
    def _ema_update(self):
        for n, p in self.student.named_parameters():
            self.shadow[_clean(n)].mul_(EMA).add_(p.detach().float(), alpha=1.0 - EMA)

    def step(self, it):
        ctx = self.ctx
        with torch.no_grad():
            for n, v in self.shadow.items():
                self.ema_params[n].copy_(v.to(torch.bfloat16))
        self.opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(self.batch):
            di = ctx.data.next_indices(1)
            clean = ctx.data.latents(di).to(torch.bfloat16)
            cond, uncond = ctx.data.cond(di), ctx.data.uncond(1)
            B, Fn = clean.shape[:2]
            n = random.randrange(N - 1)
            t, t_next = self.sch.timesteps[n], self.sch.timesteps[n + 1]
            ts = t * torch.ones([B, Fn], device=ctx.device, dtype=torch.bfloat16)
            ts_next = t_next * torch.ones([B, Fn], device=ctx.device, dtype=torch.bfloat16)
            x_t = self.sch.add_noise(clean, noise=torch.randn_like(clean),
                                     timestep=t * torch.ones([1], device=ctx.device)).to(torch.bfloat16)
            with torch.no_grad():
                v_c, _ = ctx.teacher(x_t, cond, ts, clean_x=clean)
                v_u, _ = ctx.teacher(x_t, uncond, ts, clean_x=clean)
                v = v_u + CFG * (v_c - v_u)
                x_next = x_t - ((ts - ts_next).reshape(B, Fn, 1, 1, 1) / 1000) * v
                _, tgt = self.ema_net(x_next, cond, ts_next, clean_x=clean)
            _, pred = self.student(x_t, cond, ts, clean_x=clean)
            loss = F.mse_loss(pred, tgt)
            (loss / self.batch).backward()
            tot += loss.item()
        gn = self.student.clip_grad_norm_(CLIP)
        self.opt.step()
        self._ema_update()
        self.n_steps += 1
        return {"loss": tot / self.batch, "grad_norm": float(gn)}

    def export(self):
        if self.n_steps > EMA_START:
            out = dict(self.template)
            out.update({k: v.detach().cpu() for k, v in self.shadow.items()})
            return out
        return self.ctx.student_state_dict()
