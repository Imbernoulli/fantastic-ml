"""Bidirectional ODE initialization -- CausVid (Yin et al., CVPR 2025, arXiv:2412.07772,
Sec. 4.3) as used by Self Forcing (Huang et al., NeurIPS 2025, arXiv:2506.08009).

Port of guandeh17/Self-Forcing @33593df:
  trajectories  scripts/generate_ode_pairs.py: the BIDIRECTIONAL Wan2.1-T2V-1.3B
                denoises all frames jointly from noise, 48 Euler steps on the shift-8
                grid, CFG 6.0 in x0 space with the Wan negative prompt; the states at
                steps [0, 12, 24, 36] and the endpoint are kept.  No GT video is used.
  regression    model/ode_regression.py: an independent index per frame into
                denoising_step_list [1000, 750, 500, 250] (uniform_timestep=False),
                no clean context (the causal student sees the noisy trajectory under its
                block-causal mask), MSE to the endpoint; AdamW lr 2e-6, betas
                (0.9, 0.999), weight decay 0.01, grad-norm clip 10.
The student starts from the Stage-1 checkpoint like every arm (the task fixes the
starting point; Self Forcing starts its ODE init from the bidirectional weights).
Budget adaptation (the only deviation): Causal Forcing's budget-matched Self
Forcing ODE baseline (3K trajectories, global batch 64) is scaled the same way as
the causal ODE arm: 43 % of the budget on trajectories, the batch set so the rest
is spent in 1K optimizer steps.
"""
import random

import torch
import torch.nn.functional as F

from utils.scheduler import FlowMatchScheduler

TRAJ_SHARE = 0.43
OFFICIAL_STEPS = 1000
LR, BETAS, WD, CLIP = 2e-6, (0.9, 0.999), 0.01, 10.0
CFG, ODE_STEPS, SHIFT = 6.0, 48, 8.0
UNITS_PER_SAMPLE = 1.5      # forward + backward without a clean context (half the tokens)


class InitializationRecipe:
    def __init__(self, ctx):
        self.ctx = ctx
        self.student = ctx.student
        self.opt = torch.optim.AdamW([p for p in self.student.parameters() if p.requires_grad],
                                     lr=LR, betas=BETAS, weight_decay=WD)
        self.step_list = ctx.samplers["fw4"]["rest"]
        train_units = (1.0 - TRAJ_SHARE) * ctx.meter.budget
        self.batch = max(1, int(round(train_units / (UNITS_PER_SAMPLE * OFFICIAL_STEPS))))
        self.pairs = []

    @torch.no_grad()
    def setup(self):
        ctx = self.ctx
        model = ctx.bidir
        sch = FlowMatchScheduler(shift=SHIFT, sigma_min=0.0, extra_one_step=True)
        sch.set_timesteps(num_inference_steps=ODE_STEPS, denoising_strength=1.0)
        sch.sigmas = sch.sigmas.to(ctx.device)
        Fn, (H, W) = ctx.num_frames, ctx.latent_hw
        target = TRAJ_SHARE * ctx.meter.budget
        order = ctx.data.next_indices(ctx.data.n)
        k = 0
        while ctx.meter.units < target and k < len(order):
            i = order[k]
            cond, uncond = ctx.data.cond([i]), ctx.data.uncond(1)
            lat = torch.randn([1, Fn, 16, H, W], dtype=torch.float32, device=ctx.device)
            keep = []
            for s, t in enumerate(sch.timesteps):
                ts = t * torch.ones([1, Fn], device=ctx.device, dtype=torch.float32)
                if s in (0, 12, 24, 36):
                    keep.append(lat.clone())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, x0c = model(lat, cond, ts)
                    _, x0u = model(lat, uncond, ts)
                x0 = x0u.float() + CFG * (x0c.float() - x0u.float())
                flow = model._convert_x0_to_flow_pred(scheduler=sch, x0_pred=x0.flatten(0, 1),
                                                      xt=lat.flatten(0, 1),
                                                      timestep=ts.flatten(0, 1)).unflatten(0, x0.shape[:2])
                lat = sch.step(flow.flatten(0, 1),
                               sch.timesteps[s] * torch.ones([Fn], device=ctx.device, dtype=torch.long),
                               lat.flatten(0, 1)).unflatten(0, flow.shape[:2])
            keep.append(lat)
            self.pairs.append((i, torch.stack(keep, 1)[0].to(torch.float16).cpu()))
            k += 1
        print(f"bidirectional ODE trajectories: {len(self.pairs)}  batch {self.batch}", flush=True)

    def finished(self):
        return False

    def step(self, it):
        ctx = self.ctx
        self.opt.zero_grad(set_to_none=True)
        tot = 0.0
        L = len(self.step_list)
        for _ in range(self.batch):
            di, traj = random.choice(self.pairs)
            ode = traj[None].to(ctx.device, torch.bfloat16)          # [1, 5, F, C, H, W]
            Fn = ode.shape[2]
            index = torch.randint(0, L, [1, Fn], device=ctx.device)
            noisy = torch.gather(ode[:, :L], 1, index.reshape(1, 1, Fn, 1, 1, 1).expand(
                -1, -1, -1, *ode.shape[3:])).squeeze(1)
            _, pred = self.student(noisy_image_or_video=noisy, conditional_dict=ctx.data.cond([di]),
                                   timestep=self.step_list[index])
            loss = F.mse_loss(pred.float(), ode[:, -1].float())
            (loss / self.batch).backward()
            tot += loss.item()
        gn = self.student.clip_grad_norm_(CLIP)
        self.opt.step()
        return {"loss": tot / self.batch, "grad_norm": float(gn)}

    def export(self):
        return self.ctx.student_state_dict()
