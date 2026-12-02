"""AnyFlow forward flow-map training -- Gu et al., arXiv:2605.13724 (Sec. 4.2.1, Alg. 1).

Port of NVlabs/AnyFlow, causal (FAR) pretraining stage:
far/trainers/trainer_far_wan_anyflow_pretrain.py (train_causal, sample_timestep,
compute_central_difference), far/models/transformer_far_wan_model.py (WanTwoTimeTextImageEmbedding,
setup_flowmap_model), far/schedulers/ scheduling_flowmap_euler_discrete.py (apply_shift, beta08 train
weights) and
options/train/anyflow/farwan_causal/pretrain/train_farwan1b_student_shift5_81f_480p_lr5e-5_6k_b32.yml:
  * the network predicts the average velocity u(z_t, t, r); the second time enters as
    rt_emb = (1 - gate) emb(t) + gate emb'(r), gate 0.25, emb' a copy of the
    pretrained time embedding (deltatime_type r) -- taskrt_vidinit/two_time.py with
    init="copy", t_weight 0.75, r_weight 0.25; clean teacher-forcing context at
    t = r = 0, as the FAR clean_timestep;
  * t, r ~ U(0, 1), t = max, r = min; per global batch 50 % r = t (diffusion),
    25 % r = 0 (consistency), the rest general; both shifted by 5
    (5x / (1 + 4x)), x 1000; z_t = (1 - t) x + t e;
  * guidance-fused prediction u = (u_c - (1 - g) sg(u_null)) / g, g = 3.0, null = the
    Wan negative-prompt embedding; caption dropout 0.1 to the negative prompt;
  * target = (e - x) - (t - r) du/dt, du/dt by the central difference
    (u_c(z + eps v, t + eps, r) - u_c(z - eps v, t - eps, r)) / (2 eps g), eps = 5
    timestep units, no gradient;
  * per-sample MSE x beta08 weight w(t) = t (1 - t)^0.5 (normalised over the shifted
    1000-step grid); non-diffusion samples rescaled by mean(diffusion loss) /
    (loss + 1e-5) (adaptive reweighting, Eq. 7);
  * LoRA rank 256, alpha 256 on the self-attention q/k/v/o, the FFN linears and both
    time embedders (base weights frozen; PEFT init: A kaiming-uniform(a=sqrt(5)),
    B zero); AdamW lr 5e-5, betas (0.9, 0.95), weight decay 0, constant LR with 1000
    warm-up iterations, grad-norm clip 1.0, EMA 0.999 after 1000 iterations (the
    EMA is exported, as AnyFlow samples with it); LoRA merged into the weights and
    the r-embedding folded at r = 0 on export (the fixed samplers' clean-data
    prediction is the flow map to r = 0).
Not ported (FAR-architecture specific): the compressed long-context frames
(chunk_partition / far_patch_embedding) and the 10 % bidirectional-mode updates --
the task's student is the frame-wise causal model, whose teacher-forcing path is
FAR's full-frame causal path.  The global-batch type split cannot hold per step at
the budget's batch of 2: sample 0 of every step is a diffusion sample (so the
reweighting reference exists in every step, as in the official per-batch rule) and
sample 1 alternates r = 0 / general, which keeps 50 / 25 / 25 over every 2 steps.
The on-policy flow-map DMD stage (AnyFlow Sec. 4.2.2) is the analogue of the
excluded Stage 3.  Budget adaptation (as every port): official 6K iterations at
global batch 32; here the batch is set so the budget is spent in the official 6K.
The recipe also leaves the unfolded r-embedding in its scratch dir (flowmap_state.pt,
used only by an unscored flow-map-sampler diagnostic).
"""
import math
import os
import random

import torch
import torch.nn as nn

from taskrt_vidinit.two_time import TwoTimeEmbedding

OFFICIAL_STEPS = 6000
LR, BETAS, WD, CLIP = 5e-5, (0.9, 0.95), 0.0, 1.0
WARMUP, EMA, EMA_WARMUP = 1000, 0.999, 1000
GATE, CFG, EPS, SHIFT, DROP_TEXT = 0.25, 3.0, 5.0, 5.0, 0.1
RANK, ALPHA = 256, 256
UNITS_PER_SAMPLE = 6.0     # u_c fwd/bwd 3 + u_null 1 + two central-difference forwards 2


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        out = self.base(x)
        lora = (x.to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()
        return out + (lora * self.scale).to(out.dtype)

    def merged(self, w):
        return (w.double() + self.scale * (self.lora_B.double() @ self.lora_A.double()).cpu()).to(w.dtype)


def _shift(x):
    return SHIFT * x / (1 + (SHIFT - 1) * x)


class InitializationRecipe:
    def __init__(self, ctx):
        self.ctx = ctx
        net = ctx.make_model("stage1", causal=True, dtype=torch.bfloat16, trainable=False)
        net.enable_gradient_checkpointing()
        self.tt = TwoTimeEmbedding(ctx, init="copy", t_weight=1.0 - GATE, r_weight=GATE)
        self.tt.attach(net)
        self.lora = {}                              # state-dict key prefix -> LoRALinear
        m = net.model
        for i, blk in enumerate(m.blocks):
            for name in ("q", "k", "v", "o"):
                lin = LoRALinear(getattr(blk.self_attn, name), RANK, ALPHA)
                setattr(blk.self_attn, name, lin)
                self.lora[f"model.blocks.{i}.self_attn.{name}"] = lin
            for j in (0, 2):
                lin = LoRALinear(blk.ffn[j], RANK, ALPHA)
                blk.ffn[j] = lin
                self.lora[f"model.blocks.{i}.ffn.{j}"] = lin
        for j in (0, 2):
            lin = LoRALinear(m.time_embedding[j], RANK, ALPHA)
            m.time_embedding[j] = lin
            self.lora[f"model.time_embedding.{j}"] = lin
        self.r_lora = {}
        for j in (0, 2):
            lin = LoRALinear(self.tt.module[j], RANK, ALPHA)
            self.tt.module[j] = lin
            self.r_lora[str(j)] = lin
        self.net = net
        self.params = [p for l in list(self.lora.values()) + list(self.r_lora.values())
                       for p in (l.lora_A, l.lora_B)]
        self.opt = torch.optim.AdamW(self.params, lr=LR, betas=BETAS, weight_decay=WD)
        self.ema = [p.detach().clone() for p in self.params]
        self.batch = max(1, int(round(ctx.meter.budget / (UNITS_PER_SAMPLE * OFFICIAL_STEPS))))
        grid = _shift(torch.linspace(1.0, 0.0, 1001, dtype=torch.float64)[:-1]) * 1000
        y = (grid / 1000) * (1 - grid / 1000) ** 0.5
        self.w_grid, self.w_val = grid.to(ctx.device), (y * (1000 / y.sum())).to(ctx.device)
        self.n_steps = 0
        self.n_samples = 0
        self.last_diff = None

    def setup(self):
        n = sum(p.numel() for p in self.params)
        print(f"AnyFlow batch {self.batch}, LoRA params {n / 1e6:.1f}M", flush=True)

    def finished(self):
        return False

    def _u(self, z, cond, t, r, clean):
        with self.tt.r(r):
            u, _ = self.net(z.to(torch.bfloat16), cond, t, clean_x=clean)
        return u.float()

    def _weight(self, t):
        idx = torch.argmin((self.w_grid[None, :] - t.flatten()[:, None].double()).abs(), dim=1)
        return self.w_val[idx].float().reshape(t.shape)

    def _sample_loss(self, kind):
        ctx = self.ctx
        di = ctx.data.next_indices(1)
        x = ctx.data.latents(di)
        cond = ctx.data.cond(di)
        uncond = ctx.data.uncond(1)
        if random.random() < DROP_TEXT:
            cond = uncond
        clean = x.to(torch.bfloat16)
        B, Fn = x.shape[:2]
        t1, t2 = random.random(), random.random()
        t_u, r_u = max(t1, t2), min(t1, t2)
        if kind == "diffusion":
            r_u = t_u
        elif kind == "consistency":
            r_u = 0.0
        t = torch.full([B, Fn], _shift(t_u) * 1000.0, device=ctx.device)
        r = torch.full([B, Fn], _shift(r_u) * 1000.0, device=ctx.device)
        e = torch.randn_like(x)
        sig = (t / 1000.0)[:, :, None, None, None]
        z = (1 - sig) * x + sig * e
        u = self._u(z, cond, t, r, clean)
        with torch.no_grad():
            u_null = self._u(z, uncond, t, r, clean)
        u = (u - (1 - CFG) * u_null) / CFG
        with torch.no_grad():
            v = e - x
            u_p = self._u(z + v * (EPS / 1000.0), cond, t + EPS, r, clean)
            u_m = self._u(z - v * (EPS / 1000.0), cond, t - EPS, r, clean)
            du_dt = (u_p - u_m) / (2 * EPS * CFG)
            target = v - (t - r)[:, :, None, None, None] * du_dt
        loss = ((u - target) ** 2).reshape(B, -1).mean(-1)
        loss = (loss.unsqueeze(-1) * self._weight(t)).mean(-1)
        return loss.mean()

    def step(self, it):
        lr = LR * min(1.0, self.n_steps / WARMUP)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        kinds = []
        for _ in range(self.batch):             # D, C, D, G, ... over the sample stream
            kinds.append(("diffusion", "consistency", "diffusion", "general")[self.n_samples % 4])
            self.n_samples += 1
        tot, diff_losses = 0.0, []
        for k in sorted(kinds, key=lambda kind: kind != "diffusion"):
            loss = self._sample_loss(k)
            if k == "diffusion":
                diff_losses.append(loss.detach())
                self.last_diff = torch.stack(diff_losses).mean()
            else:
                loss = loss * (self.last_diff / (loss.detach() + 1e-5))
            (loss / len(kinds)).backward()
            tot += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(self.params, CLIP)
        self.opt.step()
        self.n_steps += 1
        d = EMA if self.n_steps >= EMA_WARMUP else 0.0
        with torch.no_grad():
            for e, p in zip(self.ema, self.params):
                e.mul_(d).add_(p.detach(), alpha=1.0 - d)
        return {"loss": tot / len(kinds), "grad_norm": float(gn), "lr": lr}

    @torch.no_grad()
    def export(self):
        ctx = self.ctx
        for e, p in zip(self.ema, self.params):        # evaluate the EMA, as AnyFlow does
            p.copy_(e)
        sd = ctx.stage1_state_dict()
        for key, lin in self.lora.items():
            sd[key + ".weight"] = lin.merged(sd[key + ".weight"])
        r_sd = {}
        for j, lin in self.r_lora.items():
            r_sd[f"{j}.weight"] = lin.merged(lin.base.weight.detach().cpu()).float()
            r_sd[f"{j}.bias"] = lin.base.bias.detach().cpu().float()
        scratch = os.environ.get("TASKRT_SCRATCH")
        if scratch:
            torch.save({"time_embedding.2.weight": sd["model.time_embedding.2.weight"].clone(),
                        "time_embedding.2.bias": sd["model.time_embedding.2.bias"].clone(),
                        "r_embedding": r_sd, "t_weight": 1.0 - GATE, "r_weight": GATE},
                       os.path.join(scratch, "flowmap_state.pt"))
        return self.tt.fold(sd, r0=0.0, module_state=r_sd)
