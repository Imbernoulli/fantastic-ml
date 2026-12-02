"""
Causal ODE initialization with rectified intermediate states -- One-Forcing
(Feng, Cui, Ban, Hsieh, arXiv:2605.23458, Sec. 3 "Trajectory geometry challenges
consistency distillation", Table 1 and App. B "Four-step rectification evaluation").

One-Forcing keeps the teacher trajectory's noise and output endpoints and replaces only its three intermediate states
with time-aware linear interpolation, x_t = (1 - sigma_t) x_out + sigma_t x_noise, then trains the four-step student on
those states with everything else fixed (their Table 1, 300 steps). The authors did not release code for this experiment,
so it is built from the paper's description on exactly the causal ODE arm of this task: identical trajectories (Causal
Forcing's causal teacher, teacher forcing, 48 Euler steps, CFG 6.0), regression, optimizer and budget adaptation (43 % of
the budget on trajectories, batch set for the official 1K steps); only the student's input at the three intermediate
timesteps changes. At t = 1000 the state is the trajectory's own noise, so that endpoint is unchanged.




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
        print(f"rectified causal ODE trajectories: {len(self.pairs)}  batch {self.batch}", flush=True)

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
            sigma = (self.step_list[j] / 1000.0).to(torch.float32)
            noisy = ((1.0 - sigma) * ode[:, -2].float() + sigma * ode[:, 0].float()).to(torch.bfloat16)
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
