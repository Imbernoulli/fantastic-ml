"""Causal DMD initialization -- Causal Forcing++ (Zhao et al., arXiv:2605.15141, Sec. 3.4.1, Eq. 7).

Teacher-forcing distribution matching: every network is autoregressive and sees the
GT clip as clean history.  s_real = the frozen Stage-1 AR model (the task's teacher),
s_fake = an online AR critic initialized from the Stage-1 checkpoint, student = the
Stage-1 checkpoint.  Port of thu-ml/Causal-Forcing @8202903:
  * model/dmd.py (DMD._compute_kl_grad, compute_distribution_matching_loss,
    critic_loss) with real_score / fake_score switched from the bidirectional Wan to
    causal teacher-forcing networks (clean_x = GT), as Eq. 7 prescribes;
  * the generator rollout of model/base.py TeacherForcingModel._run_generator +
    pipeline/teacher_forcing_training.py (the repo's SF -> TF modification,
    spatial_self=True): the student denoises all frames with clean GT history along
    denoising_step_list [1000, 750, 500, 250] (warped), re-noising between steps
    without gradient, and keeps the gradient at one random exit step (same step for
    every frame);
  * trainer/distillation.py (generator every dfake_gen_update_ratio = 5 iterations,
    critic every iteration, separate batches; EMA created at ema_start_step and
    updated after generator steps; the EMA is exported once step > ema_start_step);
  * configs/causal_forcing_dmd_framewise.yaml ("all other hyperparameters as Causal
    Forcing"): lr 2e-6 / lr_critic 4e-7, betas (0.0, 0.999) for both, weight decay
    0.01, grad-norm clip 10 for both, guidance_scale 3.0 for the real score
    (real = cond + 3.0 (cond - uncond), the official formula), fake guidance 0,
    timestep ~ U{0..999} shifted by 5 and clamped to [20, 980], same timestep for every
    frame, DMD gradient normalised by mean |x - real x0|, flow-matching critic loss,
    EMA 0.99 from step 200, critic initialised from the same checkpoint as the real
    score (the official real/fake both load the base model).
Deviations: the clip is the task's 9 latent frames (21 officially), so every frame
carries gradient (the official gradient_mask is None at 21 frames as well); the
critic is the Stage-1 1.3B causal model (the official Stage-3 critic is the
bidirectional 1.3B; Eq. 7 requires a causal critic).  Budget adaptation (as every
port): CF++ trains Stage 2 for 5K iterations at batch 64; here the batch is set so
the budget is spent in the official 5K iterations.
"""
import random

import torch
import torch.nn.functional as F

from utils.distributed import fsdp_wrap
from utils.wan_wrapper import WanDiffusionWrapper

OFFICIAL_STEPS = 5000
LR, LR_CRITIC, BETAS, WD, CLIP = 2e-6, 4e-7, (0.0, 0.999), 0.01, 10.0
CFG, RATIO, EMA, EMA_START = 3.0, 5, 0.99, 200
SHIFT, MIN_STEP, MAX_STEP = 5.0, 20, 980
# per sample and iteration: critic step = rollout (2.5 no-grad forwards on average) +
# critic fwd/bwd (3); generator step every 5th = rollout (1.5 + 3) + real CFG (2) + fake (1)
UNITS_PER_SAMPLE = 5.5 + 7.5 / RATIO


def _clean(n):
    return (n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", ""))


class InitializationRecipe:
    def __init__(self, ctx):
        self.ctx = ctx
        self.student = ctx.student
        self.opt = torch.optim.AdamW([p for p in self.student.parameters() if p.requires_grad],
                                     lr=LR, betas=BETAS, weight_decay=WD)
        critic = ctx.make_model("stage1", causal=True, dtype=torch.float32, trainable=True)
        critic.model.requires_grad_(True)
        critic.enable_gradient_checkpointing()
        self.critic = fsdp_wrap(critic, sharding_strategy="full", mixed_precision=True, wrap_strategy="size")
        self.opt_c = torch.optim.AdamW([p for p in self.critic.parameters() if p.requires_grad],
                                       lr=LR_CRITIC, betas=BETAS, weight_decay=WD)
        self.batch = max(1, int(round(ctx.meter.budget / (UNITS_PER_SAMPLE * OFFICIAL_STEPS))))
        self.steps = ctx.samplers["fw4"]["rest"]           # [1000, 750, 500, 250] warped
        self.sch = ctx.scheduler
        self.template = ctx.stage1_state_dict()
        self.shadow = None
        self.step_n = 0

    def setup(self):
        print(f"causal DMD batch {self.batch}", flush=True)

    def finished(self):
        return False

    def _rollout(self, clean, cond, grad):
        """TeacherForcingTrainingPipeline.inference_with_trajectory (spatial_self=True)."""
        ctx = self.ctx
        B, Fn = clean.shape[:2]
        noisy = torch.randn_like(clean)
        exit_i = random.randrange(len(self.steps))
        for i, t in enumerate(self.steps):
            ts = t * torch.ones([B, Fn], device=ctx.device)
            if i < exit_i:
                with torch.no_grad():
                    _, x0 = self.student(noisy, cond, ts, clean_x=clean)
                    nt = self.steps[i + 1] * torch.ones([B * Fn], device=ctx.device)
                    noisy = self.sch.add_noise(x0.flatten(0, 1), torch.randn_like(x0.flatten(0, 1)),
                                               nt).unflatten(0, (B, Fn))
            else:
                with torch.set_grad_enabled(grad):
                    _, x0 = self.student(noisy, cond, ts, clean_x=clean)
                return x0

    def _timestep(self, B, Fn):
        t = torch.randint(0, 1000, [B, 1], device=self.ctx.device, dtype=torch.long).repeat(1, Fn).float()
        t = SHIFT * (t / 1000) / (1 + (SHIFT - 1) * (t / 1000)) * 1000
        return t.clamp(MIN_STEP, MAX_STEP)

    def _sample(self):
        ctx = self.ctx
        di = ctx.data.next_indices(1)
        clean = ctx.data.latents(di).to(torch.bfloat16)
        return clean, ctx.data.cond(di), ctx.data.uncond(1)

    def _generator_loss(self):
        ctx = self.ctx
        clean, cond, uncond = self._sample()
        x = self._rollout(clean, cond, grad=True)
        B, Fn = x.shape[:2]
        with torch.no_grad():
            t = self._timestep(B, Fn)
            noisy = self.sch.add_noise(x.flatten(0, 1), torch.randn_like(x.flatten(0, 1)),
                                       t.flatten(0, 1)).detach().unflatten(0, (B, Fn))
            _, fake = self.critic(noisy, cond, t, clean_x=clean)
            _, real_c = ctx.teacher(noisy, cond, t, clean_x=clean)
            _, real_u = ctx.teacher(noisy, uncond, t, clean_x=clean)
            real = real_c + (real_c - real_u) * CFG
            grad = fake - real
            normalizer = torch.abs(x - real).mean(dim=[1, 2, 3, 4], keepdim=True)
            grad = torch.nan_to_num(grad / normalizer)
        return 0.5 * F.mse_loss(x.double(), (x.double() - grad.double()).detach(), reduction="mean")

    def _critic_loss(self):
        clean, cond, _ = self._sample()
        with torch.no_grad():
            x = self._rollout(clean, cond, grad=False)
        B, Fn = x.shape[:2]
        t = self._timestep(B, Fn)
        noise = torch.randn_like(x)
        noisy = self.sch.add_noise(x.flatten(0, 1), noise.flatten(0, 1), t.flatten(0, 1)).unflatten(0, (B, Fn))
        _, fake_x0 = self.critic(noisy, cond, t, clean_x=clean)
        flow = WanDiffusionWrapper._convert_x0_to_flow_pred(
            scheduler=self.sch, x0_pred=fake_x0.flatten(0, 1), xt=noisy.flatten(0, 1), timestep=t.flatten(0, 1))
        return torch.mean((flow - (noise.flatten(0, 1) - x.flatten(0, 1))) ** 2)

    @torch.no_grad()
    def _ema_init(self):
        self.shadow = {_clean(n): p.detach().float().clone() for n, p in self.student.named_parameters()}

    @torch.no_grad()
    def _ema_update(self):
        for n, p in self.student.named_parameters():
            self.shadow[_clean(n)].mul_(EMA).add_(p.detach().float(), alpha=1.0 - EMA)

    def step(self, it):
        info = {}
        if self.step_n % RATIO == 0:
            self.opt.zero_grad(set_to_none=True)
            tot = 0.0
            for _ in range(self.batch):
                loss = self._generator_loss()
                (loss / self.batch).backward()
                tot += loss.item()
            info["gen_grad_norm"] = float(self.student.clip_grad_norm_(CLIP))
            self.opt.step()
            if self.shadow is not None:
                self._ema_update()
            info["gen_loss"] = tot / self.batch
        self.opt_c.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(self.batch):
            loss = self._critic_loss()
            (loss / self.batch).backward()
            tot += loss.item()
        info["critic_grad_norm"] = float(self.critic.clip_grad_norm_(CLIP))
        self.opt_c.step()
        info["critic_loss"] = tot / self.batch
        self.step_n += 1
        if self.step_n >= EMA_START and self.shadow is None:
            self._ema_init()
        return info

    def export(self):
        if self.shadow is not None and self.step_n > EMA_START:
            out = dict(self.template)
            out.update({k: v.detach().cpu() for k, v in self.shadow.items()})
            return out
        return self.ctx.student_state_dict()
