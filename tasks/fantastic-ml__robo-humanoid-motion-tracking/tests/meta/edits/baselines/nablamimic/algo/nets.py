"""Actor and critic networks, observation normalization, TD(lambda) targets and the per-sample gradient clip."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

ACTOR_HIDDEN, ACTOR_LATENT, CRITIC_HIDDEN = (2048, 1024, 512, 256), 32, (256, 128)


def mlp(sizes: list[int], out_scale: float = 1.0) -> nn.Sequential:
    """ELU MLP with orthogonal(sqrt 2) weights and zero biases; the last layer's weights times ``out_scale``."""
    layers: list[nn.Module] = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        linear = nn.Linear(n_in, n_out)
        nn.init.orthogonal_(linear.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(linear.bias)
        last = i == len(sizes) - 2
        if last:
            with torch.no_grad():
                linear.weight.mul_(out_scale)
        layers.append(linear)
        if not last:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Encoder-decoder actor: the goal encoder maps the future reference frames to z = tanh(.) of width
    ``ACTOR_LATENT``; the decoder maps [z, proprioception history, anchor orientation] to the action."""

    def __init__(self, goal_ref_dim: int, hist_dim: int, anchor_dim: int, action_dim: int):
        super().__init__()
        self.enc = mlp([goal_ref_dim, *ACTOR_HIDDEN, ACTOR_LATENT])
        self.dec = mlp([ACTOR_LATENT + hist_dim + anchor_dim, *ACTOR_HIDDEN, action_dim], out_scale=0.01)

    def encode(self, goal_ref: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.enc(goal_ref))

    def decode(self, z: torch.Tensor, hist: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return self.dec(torch.cat([z, hist, anchor], -1))

    def forward(self, hist: torch.Tensor, goal_ref: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(goal_ref), hist, anchor)


def normalize(norm: tuple[torch.Tensor, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    mean, var = norm
    return torch.clamp((x - mean) / torch.sqrt(var + 1e-5), -10.0, 10.0)


def td_lambda(r: torch.Tensor, term: torch.Tensor, done: torch.Tensor, v2: torch.Tensor, gamma: float,
              lam: float) -> torch.Tensor:
    """TD(lambda) targets of the states the transitions start from. r, term, done, v2: [H, N]; v2 is the value of
    the pre-reset next state."""
    out = torch.empty_like(r)
    g_next = v2[-1]
    not_term = 1.0 - term.to(r.dtype)
    for t in range(r.shape[0] - 1, -1, -1):
        boot = (1.0 - lam) * v2[t] + lam * torch.where(done[t], v2[t], g_next)
        g_next = r[t] + gamma * not_term[t] * boot
        out[t] = g_next
    return out


class _ClipRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kappa, stats):
        ctx.kappa, ctx.stats = kappa, stats
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        nrm = g.norm(dim=-1)
        # median over rows that carry gradient: rows masked out of the objective are exactly zero and would
        # otherwise pull the threshold down
        live = nrm > 0
        if bool(live.any()):
            thr = ctx.kappa * torch.quantile(nrm[live], 0.5)
            if not bool(torch.isfinite(thr)):
                thr = torch.full_like(thr, float("inf"))
        else:
            thr = torch.full((), float("inf"), device=g.device)
        s = torch.clamp(thr / (nrm + 1e-30), max=1.0)
        if ctx.stats is not None:
            clipped = (live & (s < 1.0)).sum() / live.sum().clamp(min=1)
            removed = 1.0 - (nrm * s).sum() / (nrm.sum() + 1e-30)
            ctx.stats.append(torch.stack([clipped.to(g.dtype), removed]))
        return g * s[:, None], None, None


def clip_rows_to_median(x: torch.Tensor, kappa: float, stats: list | None = None) -> torch.Tensor:
    """Identity on x [n, d]; the backward pass clips each row's cotangent norm to ``kappa`` x the median row norm of
    the batch (per-sample clipping that adapts to the gradient scale). ``stats`` collects, per call, [fraction of
    live rows clipped, fraction of the summed row norm removed]."""
    return _ClipRows.apply(x, kappa, stats)


class Schedule:
    """Linear warm-up from 0 to ``lr`` over ``warmup`` steps, cosine decay to ``lr * decay_to`` at ``decay`` steps,
    constant afterwards (steps are optimizer steps)."""

    def __init__(self, lr: float, warmup: int, decay: int, decay_to: float):
        self.lr, self.warmup, self.decay, self.end = lr, warmup, decay, lr * decay_to

    def __call__(self, step: int) -> float:
        if step < self.warmup:
            return self.lr * step / self.warmup
        if step >= self.decay:
            return self.end
        frac = (step - self.warmup) / (self.decay - self.warmup)
        return self.end + (self.lr - self.end) * 0.5 * (1.0 + math.cos(math.pi * frac))


class ClippedAdam:
    """Adam behind global-norm clipping and, optionally, element-wise clipping of the gradient, with a step-indexed
    learning-rate schedule."""

    def __init__(self, params, schedule: Schedule, betas: tuple[float, float], eps: float = 1e-8,
                 max_norm: float = 1.0, max_abs: float | None = None):
        self.params = [p for p in params if p.requires_grad]
        self.schedule, self.max_norm, self.max_abs = schedule, max_norm, max_abs
        self.opt = torch.optim.Adam(self.params, lr=schedule(0), betas=betas, eps=eps)
        self.steps = 0

    def step(self, grads: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Apply one update from ``grads``; returns the gradient norm before clipping."""
        norm = torch.sqrt(sum((g * g).sum() for g in grads))
        scale = torch.clamp(self.max_norm / (norm + 1e-30), max=1.0)
        for p, g in zip(self.params, grads, strict=True):
            g = g * scale
            p.grad = g.clamp(-self.max_abs, self.max_abs) if self.max_abs is not None else g
        for group in self.opt.param_groups:
            group["lr"] = self.schedule(self.steps)
        self.opt.step()
        self.steps += 1
        return norm
