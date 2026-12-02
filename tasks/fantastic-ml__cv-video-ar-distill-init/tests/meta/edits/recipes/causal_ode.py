"""Causal ODE initialization -- Causal Forcing (Zhu et al., ICML 2026, arXiv:2602.02214).

Port of thu-ml/Causal-Forcing @8202903:
  trajectories  get_causal_ode_data_kv_optimized.py + utils/ode_generation.py
                (`blockwise_kv` mode): the multi-step AR teacher denoises each latent
                frame with teacher forcing on the GT clip as context, 48 Euler steps on
                the shift-5 grid, CFG 6.0 with the Wan negative prompt; the states at
                steps [0, 12, 24, 36], the ODE endpoint and the GT clip are kept.
  regression    model/ode_regression.py + trainer/ode.py + configs/causal_ode_framewise.yaml:
                one index per clip into denoising_step_list [1000, 750, 500, 250]
                (warped, the official list for every frame-wise model), the student sees
                that trajectory state with the GT clip as clean context and regresses
                the ODE endpoint (MSE); AdamW lr 2e-6, betas (0.9, 0.999), weight decay
                0.01, grad-norm clip 10, bf16 mixed precision.
Budget adaptation (the only deviation): the official run is 3K trajectories and 1K
steps at global batch 64.  Here the trajectory share of the budget keeps the
official data:compute ratio (3000 x 49 units of trajectories vs 64000 x 3 units of
regression -> 43 %), and the batch is set so the remaining budget is spent in the
official 1K optimizer steps.
"""
import random

import torch
import torch.nn.functional as F

from utils.ode_generation import CausalODETrajectoryGenerator, merge_cfg_prompt_embeds
from utils.scheduler import FlowMatchScheduler

TRAJ_SHARE = 0.43
OFFICIAL_STEPS = 1000
LR, BETAS, WD, CLIP = 2e-6, (0.9, 0.999), 0.01, 10.0
CFG, ODE_STEPS, SHIFT = 6.0, 48, 5.0
KEEP = [0, 12, 24, 36, -2, -1]
UNITS_PER_SAMPLE = 3.0      # one teacher-forcing forward + backward of the student


class InitializationRecipe:
    def __init__(self, ctx):
        self.ctx = ctx
        self.student = ctx.student
        self.opt = torch.optim.AdamW([p for p in self.student.parameters() if p.requires_grad],
                                     lr=LR, betas=BETAS, weight_decay=WD)
        self.step_list = ctx.samplers["fw4"]["rest"]          # [1000, 750, 500, 250] warped
        train_units = (1.0 - TRAJ_SHARE) * ctx.meter.budget
        self.batch = max(1, int(round(train_units / (UNITS_PER_SAMPLE * OFFICIAL_STEPS))))
        self.pairs = []

    @torch.no_grad()
    def setup(self):
        ctx = self.ctx
        sch = FlowMatchScheduler(shift=SHIFT, sigma_min=0.0, extra_one_step=True)
        sch.set_timesteps(num_inference_steps=ODE_STEPS, denoising_strength=1.0)
        sch.sigmas = sch.sigmas.to(ctx.device)
        gen = CausalODETrajectoryGenerator(ctx.teacher, sch, num_frame_per_block=1,
                                           num_inference_steps=ODE_STEPS, guidance_scale=CFG)
        target = TRAJ_SHARE * ctx.meter.budget
        order = ctx.data.next_indices(ctx.data.n)
        k = 0
        while ctx.meter.units < target and k < len(order):
            i = order[k]
            clean = ctx.data.latents([i])
            paired = merge_cfg_prompt_embeds(ctx.data.cond([i]), ctx.data.uncond(1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                traj = gen.generate(clean_latent=clean, paired_conditional_dict=paired,
                                    trajectory_indices=KEEP, generation_mode="blockwise_kv",
                                    initial_noise=torch.randn_like(clean))
            self.pairs.append((i, traj[0].to(torch.float16).cpu()))
            k += 1
        print(f"causal ODE trajectories: {len(self.pairs)}  batch {self.batch}", flush=True)

    def finished(self):
        return False

    def step(self, it):
        ctx = self.ctx
        self.opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(self.batch):
            di, traj = random.choice(self.pairs)
            ode = traj[None].to(ctx.device, torch.bfloat16)          # [1, 6, F, C, H, W]
            clean, target = ode[:, -1], ode[:, -2]
            j = random.randrange(len(self.step_list))
            noisy = ode[:, j]
            t = self.step_list[j] * torch.ones([1, noisy.shape[1]], device=ctx.device)
            _, pred = self.student(noisy_image_or_video=noisy, conditional_dict=ctx.data.cond([di]),
                                   timestep=t, clean_x=clean)
            loss = F.mse_loss(pred.float(), target.float())
            (loss / self.batch).backward()
            tot += loss.item()
        gn = self.student.clip_grad_norm_(CLIP)
        self.opt.step()
        return {"loss": tot / self.batch, "grad_norm": float(gn)}

    def export(self):
        return self.ctx.student_state_dict()
