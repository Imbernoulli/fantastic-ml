"""Export of a quantized model in the procedure's output format (read-only).

A procedure ends by calling ONE of

    export(ctx, codes, scales, remainder=None)
    export_from_model(ctx, model)

which writes, into ctx.out_dir,

    codes.safetensors      "<module>.codes"  int8  [out, in]       values in [qmin, qmax]
                           "<module>.scales" bf16  [out, in/128]   nonzero
                           for every quantized module (ctx.targets), checkpoint naming
    remainder.safetensors  BF16-side tensors you CHANGED (only those), original names,
                           dtypes and shapes (e.g. norm weights after folding a scale)
    export.json            bookkeeping

If you change any remainder tensor (a smoothing or rotation folded into a norm, the
embeddings or the LM head), you must also have written the TRANSFORMED dense
weights of every quantized module before rounding them, with
`ctx.save_transformed(...)` / `save_transformed_from_model(ctx, model)`
-> transformed.safetensors ("<module>.weight", bf16 [out, in]). The verifier checks
that the model made of (original remainder, overridden by yours) + those dense
weights reproduces the original model's next-token distributions; that is what
makes the change a function-preserving transform rather than training of a BF16
tensor. Remainder changes without transformed weights are refused.

The verifier, not this file, builds the served checkpoint: it range-checks the
codes, packs them in the fixed format and writes the configuration itself.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

CODES_FILE = "codes.safetensors"
REMAINDER_FILE = "remainder.safetensors"
TRANSFORMED_FILE = "transformed.safetensors"
EXPORT_JSON = "export.json"


def _check_codes(name, c, s, shape, fmt):
    """-> (int8 codes, bf16 scales, nonfinite).  Non-finite scales (or non-finite float codes,
    exported as code 0 with that module's scales set to NaN) are written as they are: the
    setting then receives its worst value.  Zero scales and the other checks still raise."""
    if tuple(c.shape) != tuple(shape):
        raise ValueError(f"{name}: codes shape {tuple(c.shape)} != weight shape {tuple(shape)}")
    bad_codes = False
    if c.dtype.is_floating_point:
        if not torch.isfinite(c).all():
            bad_codes = True
            c = torch.where(torch.isfinite(c), c, torch.zeros_like(c))
        if not torch.equal(c, torch.round(c)):
            raise ValueError(f"{name}: codes are not integers")
    c = c.to(torch.int16)
    lo, hi = int(c.min()), int(c.max())
    if lo < fmt.qmin or hi > fmt.qmax:
        raise ValueError(f"{name}: codes in [{lo}, {hi}] outside [{fmt.qmin}, {fmt.qmax}]")
    exp = (shape[0], shape[1] // fmt.group_size)
    if tuple(s.shape) != exp:
        raise ValueError(f"{name}: scales shape {tuple(s.shape)} != {exp}")
    sb = s.to(torch.bfloat16)
    if (sb == 0).any():
        raise ValueError(f"{name}: scales must be nonzero in BF16")
    if bad_codes:
        sb = torch.full_like(sb, float("nan"))
    return c.to(torch.int8).contiguous(), sb.contiguous(), not bool(torch.isfinite(sb.float()).all())


def export(ctx, codes: dict, scales: dict, remainder: dict | None = None) -> None:
    """Write the quantized model. codes/scales keyed by module name (ctx.targets)."""
    fmt = ctx.fmt
    missing = sorted(set(ctx.targets) - set(codes))
    extra = sorted(set(codes) - set(ctx.targets))
    if missing or extra:
        raise ValueError(f"codes must cover exactly ctx.targets; missing={missing[:3]}.. extra={extra[:3]}..")
    out = {}
    n_nonfinite = 0
    for name in ctx.targets:
        shape = ctx.target_shapes[name]
        c, s, nf = _check_codes(name, codes[name].detach().cpu(), scales[name].detach().cpu(), shape, fmt)
        n_nonfinite += nf
        out[f"{name}.codes"] = c
        out[f"{name}.scales"] = s
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(ctx.out_dir / CODES_FILE))
    del out

    rem = {}
    for k, v in (remainder or {}).items():
        if k not in ctx.remainder_meta:
            raise ValueError(f"remainder tensor {k!r} is not a BF16-side tensor of the text model")
        dt, shape = ctx.remainder_meta[k]
        v = v.detach().cpu()
        if tuple(v.shape) != tuple(shape):
            raise ValueError(f"remainder {k}: shape {tuple(v.shape)} != {tuple(shape)}")
        rem[k] = v.to(dt).contiguous()
        n_nonfinite += not bool(torch.isfinite(rem[k].float()).all())
    if n_nonfinite:
        print(f"WARNING: non-finite value (NaN/Inf) in {n_nonfinite} exported scale / remainder tensor(s); "
              "at evaluation this setting would receive its worst value.", flush=True)
    if rem:
        if not (ctx.out_dir / TRANSFORMED_FILE).exists():
            raise ValueError("remainder tensors changed but no transformed weights were saved "
                             "(call ctx.save_transformed(...) before rounding)")
        save_file(rem, str(ctx.out_dir / REMAINDER_FILE))
    elif (ctx.out_dir / REMAINDER_FILE).exists():
        os.unlink(ctx.out_dir / REMAINDER_FILE)
    (ctx.out_dir / EXPORT_JSON).write_text(json.dumps({
        "setting": ctx.setting, "n_targets": len(ctx.targets), "n_remainder_changed": len(rem),
        "transformed": (ctx.out_dir / TRANSFORMED_FILE).exists(), "time": time.time(),
    }, indent=1))
    ctx.log(f"exported {len(ctx.targets)} quantized modules, {len(rem)} changed remainder tensors")


def save_transformed(ctx, weights: dict) -> None:
    """Dense transformed weights of EVERY quantized module ({module: [out, in]}), before rounding."""
    missing = sorted(set(ctx.targets) - set(weights))
    if missing:
        raise ValueError(f"transformed weights missing for {missing[:3]}..")
    out = {}
    for name in ctx.targets:
        w = weights[name].detach().cpu()
        if tuple(w.shape) != tuple(ctx.target_shapes[name]):
            raise ValueError(f"{name}: transformed shape {tuple(w.shape)} != {ctx.target_shapes[name]}")
        out[f"{name}.weight"] = w.to(torch.bfloat16).contiguous()
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(ctx.out_dir / TRANSFORMED_FILE))


def _module_map(model):
    return dict(model.named_modules())


def save_transformed_from_model(ctx, model) -> None:
    """Snapshot the current dense weights of every quantized module of an HF model
    (loaded with ctx.load_model)."""
    mods = _module_map(model)
    save_transformed(ctx, {n: mods[ctx.to_hf(n)].weight.data for n in ctx.targets})


def changed_remainder(ctx, model, atol: float = 0.0) -> dict:
    """Remainder tensors of `model` that differ from the original checkpoint."""
    params = {ctx.to_ckpt(n): p for n, p in model.named_parameters()}
    params.update({ctx.to_ckpt(n): b for n, b in model.named_buffers()})
    changed = {}
    for k in ctx.remainder_meta:
        if k not in params:
            continue
        orig = ctx.load_original_tensor(k)
        live = params[k].detach().cpu()
        if live.dtype != orig.dtype and torch.equal(live, orig.to(live.dtype)):
            continue            # only the load-time cast (e.g. an F32 tensor held in BF16)
        cur = live.to(orig.dtype)
        if cur.shape != orig.shape:
            raise ValueError(f"{k}: shape changed {tuple(orig.shape)} -> {tuple(cur.shape)}")
        if atol == 0.0:
            # an offset norm (x * (1 + w)) that a library temporarily converted to w + 1 and
            # back comes home as bf16(bf16(1 + w) - 1): numerically the same tensor
            same = torch.equal(cur, orig) or (
                orig.dtype == torch.bfloat16
                and torch.equal(cur, ((orig + 1).to(torch.bfloat16) - 1).to(torch.bfloat16)))
        else:
            same = torch.allclose(cur.float(), orig.float(), atol=atol, rtol=0)
        if not same:
            changed[k] = cur
    if changed:
        ex = sorted(changed)[:4]
        ctx.log("changed BF16-side tensors: %d, e.g. %s" % (len(changed), ", ".join(
            f"{k} (max |delta| {float((changed[k].float() - ctx.load_original_tensor(k).float()).abs().max()):.3g})"
            for k in ex)))
    return changed


def export_from_model(ctx, model) -> None:
    """Export an HF model whose quantized modules carry `weight_scale` (llm-compressor style).

    For each quantized module: scales = module.weight_scale ([out, in/128]); codes =
    round(module.weight / scale) clamped to the grid (for a GPTQ/AutoRound-updated
    module the weight already lies on the grid; for an RTN module this is the rounding).
    A nonzero `weight_zero_point` is refused (the formats are symmetric).
    Remainder tensors that differ from the original are exported as well (and then
    transformed weights must have been saved before rounding).
    """
    from formats import rtn_codes  # noqa: E402  (ptq_task on sys.path)

    mods = _module_map(model)
    codes, scales = {}, {}
    offgrid, total = 0, 0
    for name in ctx.targets:
        m = mods.get(ctx.to_hf(name))
        if m is None:
            raise ValueError(f"module {name} not found in the model")
        s = getattr(m, "weight_scale", None)
        if s is None:
            raise ValueError(f"module {name} has no weight_scale")
        zp = getattr(m, "weight_zero_point", None)
        if zp is not None and torch.count_nonzero(zp.detach()).item() != 0:
            raise ValueError(f"module {name}: nonzero zero point (formats are symmetric)")
        s = s.detach().cpu().to(torch.bfloat16).float()   # the stored scale precision
        if s.dim() == 1:
            s = s[:, None]
        w = m.weight.detach().float().cpu()
        if s.shape[1] != w.shape[1] // ctx.fmt.group_size:
            raise ValueError(f"module {name}: scale shape {tuple(s.shape)} is not group-{ctx.fmt.group_size}")
        c = rtn_codes(w, s, ctx.fmt)
        resid = (w - c.float() * s.repeat_interleave(ctx.fmt.group_size, dim=1)).abs()
        offgrid += int((resid > 0.1 * s.abs().repeat_interleave(ctx.fmt.group_size, dim=1)).sum())
        total += w.numel()
        codes[name] = c
        scales[name] = s.to(torch.bfloat16)
    # diagnostic only: a GPTQ / AutoRound-updated module lies on its grid (off-grid ~ 0);
    # an RTN-style module (dense weight + scale) is rounded here
    ctx.log(f"export_from_model: {offgrid / max(total, 1):.4%} of weights were >0.1 step off their grid and rounded here")
    export(ctx, codes, scales, remainder=changed_remainder(ctx, model))
