"""The default optimizer recipe (MuonH + AdamH + Adam), the parameter groups
it uses, its learning-rate schedule, and the optimizer HOOK.

The optimizer hook
------------------
A task may replace the update rule by providing

    build_optimizer(groups: dict[str, list[ParamInfo]], ctx: OptimContext) -> PluginOptimizer

where ``groups`` is the default assignment:

    "muonh":  every 2-D / 3-D weight matrix (attention q/k/v/o, routed experts
              stacked [E, in, out], shared expert) and every GatedNorm matrix
    "adamh":  the output head (output_proj)
    "adam":   token embedding, router, attn_gate, 1-D norm gains

Each ParamInfo also carries a finer ``kind`` (attn_matrix, expert_matrix,
shared_matrix, gated_norm, lm_head, embedding, router, attn_gate, norm_gain, or
whatever a plugin module tagged), so a method can treat groups differently.
The QB router bias is a buffer managed by the trainer, never an optimizer
parameter.  The trainer calls ``opt.step(step)`` once per optimizer step with
gradients already averaged over the global batch, then ``opt.zero_grad()``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import torch

from .config import OptimConfig

NEWTON_SCHULZ_COEFFICIENTS = {
    "simple": [(3.4445, -4.7750, 2.0315)],
    "quintic": [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ],
    "polar_express": [
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
        (1.8726, -1.2307, 0.3585),
        (1.8564, -1.2132, 0.3568),
        (1.8750, -1.2500, 0.3750),
    ],
}

GROUP_OF_KIND = {
    "attn_matrix": "muonh", "expert_matrix": "muonh", "shared_matrix": "muonh", "gated_norm": "muonh",
    "lm_head": "adamh",
    "embedding": "adam", "router": "adam", "attn_gate": "adam", "norm_gain": "adam",
    # parameters a routed model adds (moe_lm/routing.py): matrices of the residual width -> MuonH,
    # gates / vectors / scalars -> Adam.  Untagged parameters follow default_group's shape rule.
    "mechanism_matrix": "muonh", "mechanism_vector": "adam",
}


@dataclass
class ParamInfo:
    name: str
    param: torch.nn.Parameter
    kind: str
    group: str          # default group: muonh | adamh | adam


@dataclass
class OptimContext:
    """What an optimizer hook may read.  Everything here is fixed by the
    framework for the ladder level being trained."""

    level: str
    num_steps: int
    batch_size: int             # sequences per optimizer step (global)
    seq_len: int
    hidden_dim: int
    tokens: int
    defaults: OptimConfig          # the default recipe's hyperparameters for this level
    world_size: int = 1
    rank: int = 0
    process_group: Any = None
    extra: dict = field(default_factory=dict)

    def lr_schedule(self, peak: float, min_lr_ratio: float | None = None, warmup: float | None = None) -> Callable[[int], float]:
        mr = self.defaults.min_lr_ratio if min_lr_ratio is None else min_lr_ratio
        wu = self.defaults.warmup if warmup is None else warmup
        return warmup_linear_schedule(peak, self.num_steps, warmup=wu, min_lr_ratio=mr)


def default_group(name: str, p: torch.Tensor, kind: str | None) -> str:
    """Default group of a parameter from its path, the kind tag taking
    precedence when present."""
    if kind in GROUP_OF_KIND:
        return GROUP_OF_KIND[kind]
    low = name.lower()
    if "token_embed" in low or "router_bias" in low or low.endswith(".attn_gate") or ".router" in low:
        return "adam"
    if "output_proj" in low or "lm_head" in low:
        return "adamh"
    if "gated_norm" in low:
        return "muonh"
    if p.ndim in (2, 3):
        return "muonh"
    return "adam"


def param_groups(model: torch.nn.Module) -> dict[str, list[ParamInfo]]:
    return param_groups_from(model.named_parameters())


def param_groups_from(named) -> dict[str, list[ParamInfo]]:
    """Groups for (name, parameter) pairs -- the trainer passes its fp32 master
    weights, which carry the module parameters' kind tags."""
    groups: dict[str, list[ParamInfo]] = {"muonh": [], "adamh": [], "adam": []}
    for name, p in named:
        if not p.requires_grad:
            continue
        kind = getattr(p, "_param_kind", None)
        g = default_group(name, p, kind)
        groups[g].append(ParamInfo(name=name, param=p, kind=kind or ("matrix" if p.ndim in (2, 3) else "vector"),
                                   group=g))
    return groups


def warmup_linear_schedule(peak: float, num_steps: int, warmup: float = 0.01, min_lr_ratio: float = 0.05,
                      kind: str = "linear") -> Callable[[int], float]:
    """Linear warmup 0 -> peak over int(warmup*N) steps, then linear decay
    peak -> peak*min_lr_ratio over the remaining steps, evaluated at the number
    of updates already applied (the first update uses lr(0) = 0)."""
    W = int(warmup * num_steps) if warmup <= 1.0 else int(warmup)
    W = min(W, num_steps)
    D = max(num_steps - W, 0)
    min_lr = peak * min_lr_ratio
    assert kind == "linear"

    def lr(count: int) -> float:
        if W > 0 and count < W:
            return peak * count / W
        if D == 0:
            return peak
        t = min(max(count - W, 0), D)
        return peak + (min_lr - peak) * t / D

    return lr


class PluginOptimizer:
    """Minimal optimizer protocol used by the trainer."""

    def step(self, step: int) -> dict:  # returns scalars to log
        raise NotImplementedError

    def zero_grad(self) -> None:
        for p in self.params():
            p.grad = None

    def params(self) -> list[torch.nn.Parameter]:
        raise NotImplementedError

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, sd: dict) -> None:
        pass


# ----------------------------------------------------------------------------
# Newton-Schulz and the hyperball step
# ----------------------------------------------------------------------------

def zeropower_ns(X: torch.Tensor, steps: int = 5, eps: float = 1e-8, coefficient_type: str = "quintic",
                 dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """_zeropower_via_newtonschulz_replicated (2-D) / _batched_stack_sharded
    (3-D, per leading index): run in bf16, normalise by the Frobenius norm
    (+eps), transpose so rows <= cols, apply the polynomial steps, cast back."""
    orig = X.dtype
    X = X.to(dtype)
    coeffs = NEWTON_SCHULZ_COEFFICIENTS[coefficient_type]
    X = X / (torch.linalg.vector_norm(X, dim=(-2, -1), keepdim=True) + eps)
    transpose = X.shape[-2] > X.shape[-1]
    if transpose:
        X = X.transpose(-1, -2)
    batched = X.ndim == 3
    for i in range(steps):
        a, b, c = coeffs[i % len(coeffs)]
        A = X @ X.transpose(-1, -2)
        # B = b*A + c*A@A ; X = a*X + B@X  (fused multiply-adds; XLA fuses these too)
        if batched:
            B = torch.baddbmm(A, A, A, beta=b, alpha=c)
            X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
        else:
            B = torch.addmm(A, A, A, beta=b, alpha=c)
            X = torch.addmm(X, B, X, beta=a, alpha=1.0)
    if transpose:
        X = X.transpose(-1, -2)
    return X.to(orig)


def hyperball_(p: torch.Tensor, u: torch.Tensor, lr: float, per_leading: bool, clamp_new: bool = True) -> None:
    if p.is_cuda:
        lr_t = torch.tensor(float(lr), dtype=torch.float32, device=p.device)   # a tensor: no recompiles
        p.copy_(_maybe_compile(_hyperball)(p, u, lr_t, per_leading, clamp_new))
    else:
        p.copy_(_hyperball(p, u, lr, per_leading, clamp_new))


def _hyperball(p: torch.Tensor, u: torch.Tensor, lr: float, per_leading: bool, clamp_new: bool = True) -> torch.Tensor:
    """Frobenius-hyperball step: move along the
    normalised update by lr * ||p|| and project back to the sphere of radius
    ||p|| (Frobenius over the whole matrix for 2-D, per leading index for 3-D)."""
    dims = tuple(range(1, p.ndim)) if per_leading else tuple(range(p.ndim))
    pn = torch.linalg.vector_norm(p, dim=dims, keepdim=True)
    un = torch.linalg.vector_norm(u, dim=dims, keepdim=True)
    new = p - lr * u * pn / un.clamp_min(1e-10)
    nn_ = torch.linalg.vector_norm(new, dim=dims, keepdim=True)
    if clamp_new:
        nn_ = nn_.clamp_min(1e-10)
    return new / nn_ * pn


def _nesterov(buf, g, mu: float):
    buf.mul_(mu).add_(g)
    return mu * buf + g


def _adam_dir(m, v, g, b1: float, b2: float, eps: float, c1: float, c2: float):
    m.mul_(b1).add_(g, alpha=1 - b1)
    v.mul_(b2).addcmul_(g, g, value=1 - b2)
    return (m / c1) / ((v / c2).sqrt() + eps)


_COMPILED: dict = {}
try:  # one specialisation per parameter shape (about a dozen per model)
    import torch._dynamo  # noqa: E402
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 512)
except Exception:  # noqa: BLE001
    pass


def _maybe_compile(fn):
    """torch.compile small elementwise update pieces on CUDA (same math, fewer
    kernels); eager elsewhere."""
    if fn not in _COMPILED:
        try:
            _COMPILED[fn] = torch.compile(fn, dynamic=False)
        except Exception:  # noqa: BLE001
            _COMPILED[fn] = fn
    return _COMPILED[fn]


class MuonHRecipe(PluginOptimizer):
    """Default recipe: three LR groups, no clipping, no weight decay.

      muonh:  SGD-Nesterov momentum (buf = mu*buf + g; u = mu*buf + g),
              Newton-Schulz (quintic, 5 steps, bf16), sqrt(max(1, out/in))
              scale, Frobenius-hyperball step at lr(t)
      adamh:  Adam moments with bias correction, m/(sqrt(v)+eps), then the
              hyperball step at lr(t) (lm head)
      adam:   Adam(b1, b2, eps), step -adam_lr(t)
    """

    def __init__(self, groups: dict[str, list[ParamInfo]], ctx: OptimContext, cfg: OptimConfig | None = None):
        self.cfg = cfg or ctx.defaults
        self.groups = groups
        self.lr = warmup_linear_schedule(self.cfg.learning_rate, ctx.num_steps, self.cfg.warmup, self.cfg.min_lr_ratio)
        self.adam_lr = warmup_linear_schedule(self.cfg.adam_lr, ctx.num_steps, self.cfg.warmup, self.cfg.min_lr_ratio)
        self.state: dict[torch.nn.Parameter, dict] = {}
        self.count = 0
        assert self.cfg.max_grad_norm is None, "the default recipe has no clipping"

    def params(self):
        return [pi.param for g in self.groups.values() for pi in g]

    @torch.no_grad()
    def step(self, step: int) -> dict:
        c = self.cfg
        lr = self.lr(self.count)
        alr = self.adam_lr(self.count)
        t = self.count + 1
        for pi in self.groups["muonh"]:
            p, g = pi.param, pi.param.grad
            if g is None:
                continue
            st = self.state.setdefault(p, {"buf": torch.zeros_like(p)})
            buf = st["buf"]
            if c.nesterov:
                u = (_maybe_compile(_nesterov) if p.is_cuda else _nesterov)(buf, g, c.momentum)
            else:
                buf.mul_(c.momentum).add_(g)
                u = buf
            if u.ndim in (2, 3):
                u = zeropower_ns(u, c.backend_steps, c.muon_epsilon, c.coefficient_type,
                                     dtype=getattr(torch, c.ns_dtype))
                fan_in, fan_out = u.shape[-2:]
                u = u * math.sqrt(max(1.0, fan_out / fan_in))
            hyperball_(p, u, lr, per_leading=(p.ndim > 2))
        for name, lr_g in (("adamh", lr), ("adam", alr)):
            for pi in self.groups[name]:
                p, g = pi.param, pi.param.grad
                if g is None:
                    continue
                st = self.state.setdefault(p, {"mu": torch.zeros_like(p), "nu": torch.zeros_like(p)})
                if p.is_cuda:
                    cc = torch.tensor([1 - c.beta1 ** t, 1 - c.beta2 ** t], dtype=torch.float32, device=p.device)
                    u = _maybe_compile(_adam_dir)(st["mu"], st["nu"], g, c.beta1, c.beta2, c.epsilon, cc[0], cc[1])
                else:
                    u = _adam_dir(st["mu"], st["nu"], g, c.beta1, c.beta2, c.epsilon, 1 - c.beta1 ** t, 1 - c.beta2 ** t)
                if name == "adamh":
                    if p.ndim <= 2:
                        hyperball_(p, u, lr_g, per_leading=False, clamp_new=False)
                    else:
                        hyperball_(p, u, lr_g, per_leading=True, clamp_new=False)
                else:
                    p.add_(u, alpha=-lr_g)
        self.count += 1
        return {"lr": lr, "adam_lr": alr}

    def state_dict(self):
        names = {pi.param: pi.name for g in self.groups.values() for pi in g}
        return {"count": self.count, "state": {names[p]: v for p, v in self.state.items()}}

    def load_state_dict(self, sd):
        by_name = {pi.name: pi.param for g in self.groups.values() for pi in g}
        self.count = sd["count"]
        self.state = {by_name[n]: v for n, v in sd["state"].items()}


PER_PARAMETER = True   # MuonHRecipe updates every tensor independently (see train.py sharding)


# Keys an ``lr_config`` hook may return.  The hook opens ONLY THE LEARNING-RATE VALUE
# (one number: the MuonH peak LR, or a factor on both peaks) to the method.  Everything
# else of the recipe stays fixed: the MuonH / Adam-by-shape groups and their fixed
# relative LR, the betas / epsilon / momentum, the no-clipping rule, and the whole
# learning-rate schedule -- its type and shape (warmup-linear), the warmup length, the
# decay length and the final-LR ratio.  The schedule is still built unconditionally by
# ``warmup_linear_schedule`` from the level's warmup / min_lr_ratio, and the method may
# not define ``build_optimizer`` (that hook stays refused), so neither the optimizer nor
# the schedule can change.
_LR_CONFIG_KEYS = frozenset({"peak_lr", "scale"})
_LR_PEAK_CAP = 1.0          # numerical-sanity ceiling on the MuonH peak LR (~100x the
                            # per-level formula value); only guards against NaN-inducing
                            # values, not a tuning limit.
_LR_SCALE_CAP = 1.0e3


def apply_lr_config(defaults: OptimConfig, overrides) -> OptimConfig:
    """Return a new :class:`OptimConfig` with the method's peak LR substituted in.

    ``overrides`` is what the plugin's ``lr_config(ctx)`` hook returned: exactly one of
    ``{"peak_lr": v}`` -- the MuonH (matrix / norm / lm-head) peak LR, v in (0, 1.0]; the
    Adam peak then follows by the recipe's FIXED muonh:adam ratio -- or ``{"scale": s}``,
    s in (0, 1000], which multiplies both default peaks (the MuonH peak must stay <= 1.0).
    Every other field of ``defaults`` is kept, the schedule's warmup and final-LR ratio
    included.  Any other key (``warmup``, ``min_lr_ratio`` or any schedule knob), a
    non-dict return, a non-finite or out-of-range value, or both keys at once is refused
    with ``ValueError`` (the trainer turns that into a run-ending error)."""
    if not isinstance(overrides, dict):
        raise ValueError(f"lr_config must return a dict, got {type(overrides).__name__}")
    bad = sorted(map(repr, set(overrides) - _LR_CONFIG_KEYS))
    if bad:
        raise ValueError("lr_config may set only the learning-rate value ('peak_lr' or 'scale'); the "
                         "learning-rate schedule (its type and shape, warmup, minimum-LR ratio and "
                         f"decay length) is fixed, so {', '.join(bad)} cannot be set")

    def _finite(name, v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"lr_config[{name!r}] must be a number, got {v!r}")
        v = float(v)
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError(f"lr_config[{name!r}] must be finite, got {v}")
        return v

    if "peak_lr" in overrides and "scale" in overrides:
        raise ValueError("lr_config may set peak_lr OR scale, not both")

    new_lr, new_adam = defaults.learning_rate, defaults.adam_lr
    ratio = defaults.adam_lr / defaults.learning_rate      # fixed muonh:adam LR ratio
    if "peak_lr" in overrides:
        peak = _finite("peak_lr", overrides["peak_lr"])
        if not 0.0 < peak <= _LR_PEAK_CAP:
            raise ValueError(f"lr_config['peak_lr'] must be in (0, {_LR_PEAK_CAP}], got {peak}")
        new_lr, new_adam = peak, peak * ratio
    elif "scale" in overrides:
        scale = _finite("scale", overrides["scale"])
        if not 0.0 < scale <= _LR_SCALE_CAP:
            raise ValueError(f"lr_config['scale'] must be in (0, {_LR_SCALE_CAP}], got {scale}")
        new_lr, new_adam = defaults.learning_rate * scale, defaults.adam_lr * scale
        if new_lr > _LR_PEAK_CAP:
            raise ValueError(f"lr_config['scale'] drives the MuonH peak LR to {new_lr} > {_LR_PEAK_CAP}")

    return replace(defaults, learning_rate=new_lr, adam_lr=new_adam)


def run_lr_config(hook, octx: OptimContext) -> OptimConfig:
    """Call a plugin's ``lr_config`` hook on a COPY of ``octx`` and return the validated
    :class:`OptimConfig` (only the two peak LRs differ from ``octx.defaults``).  The hook
    never sees the trainer's own context, so it cannot change the step count or anything
    else the fixed schedule is built from."""
    defaults = octx.defaults
    view = replace(octx, extra=dict(octx.extra))
    effective = apply_lr_config(defaults, hook(view))
    if replace(effective, learning_rate=defaults.learning_rate, adam_lr=defaults.adam_lr) != defaults:
        raise ValueError("lr_config may change only the learning-rate value")
    return effective


def build_optimizer(groups: dict[str, list[ParamInfo]], ctx: OptimContext) -> PluginOptimizer:
    """The default hook: the MuonH recipe."""
    return MuonHRecipe(groups, ctx)


__all__ = ["ParamInfo", "OptimContext", "PluginOptimizer", "MuonHRecipe", "build_optimizer", "apply_lr_config", "run_lr_config",
           "param_groups", "param_groups_from",
           "warmup_linear_schedule", "zeropower_ns", "hyperball_", "NEWTON_SCHULZ_COEFFICIENTS", "GROUP_OF_KIND"]
