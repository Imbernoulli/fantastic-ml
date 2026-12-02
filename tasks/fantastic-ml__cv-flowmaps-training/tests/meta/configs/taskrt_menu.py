"""Validated menu of objective-selectable harness options (verifier-side, fixed).

The editable objective file may set three constants; anything outside the menu
is rejected (the run fails rather than silently falling back):

  NOISE_STD         float in [0.25, 2.0]: std of the Gaussian base x0 = NOISE_STD * N(0, I)
  PARAMETERIZATION  "euler" | "sedm" | "efm"
  SAMPLER           {"rule": "compose" | "pushforward" | "renoise",
                     "t_eps": float in [0, 0.02],
                     "mid_eta": float in [0.05, 20]   (pushforward only, 2-step midpoint;
                     ignored by the other rules)}
  OPTIMIZER         optional; {"type": "radam" | "adam" | "adamw", "lr": [1e-5, 2e-2],
                     "b1": [0, 0.999], "b2": [0.9, 0.9999], "eps": [1e-12, 1e-3],
                     "weight_decay": [0, 0.1] (adamw only), "warmup_steps": [0, 20000],
                     "schedule": "constant" | "sqrt" | "cosine" | "linear" | "wsd" | "piecewise",
                     "sqrt_start": (0, 1] (sqrt: decay from this fraction of the run;
                     absent = half the run, min 100 steps), "final_ratio": [0, 1]
                     (cosine / linear / wsd: final lr / lr), "decay_frac": [0.01, 1]
                     (wsd: the last fraction of the run decays), "knots": [[f, m], ...]
                     (piecewise: 2..32 points, f from 0 to 1 strictly increasing, lr
                     multiplier m in [0, 1], linear in between), "clip": [0, 20]
                     (0 = no clipping)}; absent = the backbone's recipe. When OPTIMIZER
                     is given, "lr" is required; other absent keys take type radam,
                     schedule constant, b1 0.9, b2 0.999, eps 1e-8, weight_decay 0,
                     warmup_steps 0, clip 0; schedule keys the chosen schedule does not
                     use are ignored. The step count is never part of it.
  EMA_DECAY         optional; float in [0.9, 0.99999]: decay of the per-step EMA whose
                     parameters the evaluator samples. Absent = 0.9999.
  BATCH_SIZE        optional; int in [32, 1024]. The budget is a fixed number of training
                     samples (the default batch x the default step count); the step count
                     becomes floor(samples / BATCH_SIZE). Absent = the default batch.
  DROPOUT           optional; float in [0, 0.5]: rate of the backbone's dropout layers
                     (U-Nets; the transformer backbone has none, so only 0 there).
                     Absent = the backbone's preset rate.
  AUX_HEAD          optional; {"dit_depth": int in [1, 8]}: the network gets an
                     auxiliary output head (DiT: own copy of the last dit_depth blocks
                     and final layer; U-Nets: own copy of the decoder), reachable as
                     net.apply(..., method="calc_phi_aux"); trained by the objective,
                     never used by the evaluator. Absent = the plain network.
  AUGMENT           optional; EDM's AugmentPipe settings (keys of taskrt_augment.DEFAULTS:
                     p in [0, 1], probability multipliers in [0, 1e8], stds in [0, 2],
                     ranges in [0, 1]); the trainer augments the data batch and the
                     network is conditioned on the augmentation labels, which arrive
                     as the `label` argument of the loss (zeros at sampling).
                     Absent = no augmentation.
  Every constant above may also be given per backbone, as a dict keyed by
  "edm2" / "songunet" / "dit" (a method's published recipe can differ between a
  U-Net and a transformer); the setting's backbone picks the entry.
  sampling_plan(n)  optional FUNCTION (or sampling_plan(n, backbone)) in the objective: returns, for each evaluator step
                     count n, a program over trusted operations, executed by the evaluator:
                       {"ops": [...], "out": r}; register 0 starts as NOISE_STD * N(0, I);
                       ["map", dst, src, s, t]  reg[dst] = X_{s,t}(reg[src])  (one NFE)
                       ["lin", dst, [[c, src], ...], c_noise]
                                                reg[dst] = sum c * reg[src] + c_noise * NOISE_STD * N(0, I)
                     exactly n "map" ops (otherwise refused); at most 16 registers and 128
                     ops, s, t in [0, 1], |c| <= 1e3 are record-only bounds (a plan outside
                     them runs and is flagged for review). Overrides SAMPLER when present. The program is built at the
                     end of training and stored in the checkpoint; the evaluator never runs
                     objective code. Numbers may be numpy / jax scalars (or 0-d arrays):
                     the plan is converted to plain Python values before it is validated
                     and stored. The backbone may also be a keyword(-only) parameter.

menu_from_objective / build_plans are the code the trainer runs on the editable
module; check_objective runs the same code plus validate_plan (the dev self-check).
"""

import math
import numbers

NOISE_STD_RANGE = (0.25, 2.0)
PARAM_TYPES = ("euler", "sedm", "efm")
SAMPLER_RULES = ("compose", "pushforward", "renoise")
T_EPS_RANGE = (0.0, 0.02)
MID_ETA_RANGE = (0.05, 20.0)

OPT_TYPES = ("radam", "adam", "adamw")
OPT_SCHEDULES = ("constant", "sqrt", "cosine", "linear", "wsd", "piecewise")
OPT_RANGES = {"lr": (1e-5, 2e-2), "b1": (0.0, 0.999), "b2": (0.9, 0.9999), "eps": (1e-12, 1e-3),
              "weight_decay": (0.0, 0.1), "warmup_steps": (0, 20000), "clip": (0.0, 20.0),
              "sqrt_start": (0.0, 1.0), "final_ratio": (0.0, 1.0), "decay_frac": (0.01, 1.0)}
OPT_KNOTS_MAX = 32
# per-schedule extra keys (the other schedules' keys are ignored for that schedule)
OPT_SCHEDULE_KEYS = {"constant": (), "sqrt": ("sqrt_start",), "cosine": ("final_ratio",),
                     "linear": ("final_ratio",), "wsd": ("final_ratio", "decay_frac"),
                     "piecewise": ("knots",)}
EMA_DECAY_RANGE = (0.9, 0.99999)
EMA_DECAY_DEFAULT = 0.9999
BATCH_RANGE = (32, 1024)
DROPOUT_RANGE = (0.0, 0.5)
# AUX_HEAD depth cap: the reference's own head depth, imfDiT aux_head_depth = 8 for every
# model size (Lyy-iiis/imeanflow@bf60cd7c models/imfDiT.py:149 and :393-427)
AUX_DEPTH_MAX = 8

DEFAULTS = {
    "noise_std": 0.5,
    "param_type": "euler",
    "sampler": {"rule": "compose", "t_eps": 0.0},
}


def _num(name, v, lo, hi):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"TaskKit menu: {name}={v!r} is not a number")
    if not math.isfinite(f) or f < lo or f > hi:
        raise ValueError(f"TaskKit menu: {name}={f} outside [{lo}, {hi}]")
    return f


def validate(noise_std, param_type, sampler):
    out = {}
    out["noise_std"] = _num("NOISE_STD", noise_std, *NOISE_STD_RANGE)
    if param_type not in PARAM_TYPES:
        raise ValueError(f"TaskKit menu: PARAMETERIZATION={param_type!r} not in {PARAM_TYPES}")
    out["param_type"] = str(param_type)
    if not isinstance(sampler, dict):
        raise ValueError(f"TaskKit menu: SAMPLER must be a dict, got {type(sampler).__name__}")
    unknown = set(sampler) - {"rule", "t_eps", "mid_eta"}
    if unknown:
        raise ValueError(f"TaskKit menu: unknown SAMPLER keys {sorted(unknown)}")
    rule = sampler.get("rule")
    if rule not in SAMPLER_RULES:
        raise ValueError(f"TaskKit menu: SAMPLER rule {rule!r} not in {SAMPLER_RULES}")
    s = {"rule": str(rule), "t_eps": _num("t_eps", sampler.get("t_eps", 0.0), *T_EPS_RANGE)}
    if rule == "pushforward":
        s["mid_eta"] = _num("mid_eta", sampler.get("mid_eta", 1.4), *MID_ETA_RANGE)
    # mid_eta with another rule is unused and ignored (not part of the validated sampler)
    out["sampler"] = s
    return out


def validate_optimizer(opt):
    """None -> None (backbone recipe). Otherwise a fully specified, validated dict."""
    if opt is None:
        return None
    if not isinstance(opt, dict):
        raise ValueError("TaskKit menu: OPTIMIZER must be a dict or None")
    extra_keys = {k for ks in OPT_SCHEDULE_KEYS.values() for k in ks}
    unknown = set(opt) - {"type", "lr", "b1", "b2", "eps", "weight_decay", "warmup_steps",
                          "schedule", "clip"} - extra_keys
    if unknown:
        raise ValueError(f"TaskKit menu: unknown OPTIMIZER keys {sorted(unknown)}")
    kind = opt.get("type", "radam")
    if kind not in OPT_TYPES:
        raise ValueError(f"TaskKit menu: OPTIMIZER type {kind!r} not in {OPT_TYPES}")
    sched = opt.get("schedule", "constant")
    if sched not in OPT_SCHEDULES:
        raise ValueError(f"TaskKit menu: OPTIMIZER schedule {sched!r} not in {OPT_SCHEDULES}")
    # keys of other schedules (e.g. final_ratio with "constant") are unused: ignored, never
    # read below and absent from the validated dict
    out = {"type": kind, "schedule": sched}
    for k, default in (("lr", None), ("b1", 0.9), ("b2", 0.999), ("eps", 1e-8), ("weight_decay", 0.0),
                       ("warmup_steps", 0), ("clip", 0.0)):
        if k == "lr" and "lr" not in opt:
            raise ValueError("TaskKit menu: OPTIMIZER needs lr (required whenever OPTIMIZER is given)")
        out[k] = _num(f"OPTIMIZER.{k}", opt.get(k, default), *OPT_RANGES[k])
    out["warmup_steps"] = int(out["warmup_steps"])
    if kind != "adamw" and out["weight_decay"] != 0.0:
        raise ValueError("TaskKit menu: weight_decay is only used by adamw")
    if sched == "sqrt" and "sqrt_start" in opt:
        out["sqrt_start"] = _num("OPTIMIZER.sqrt_start", opt["sqrt_start"], *OPT_RANGES["sqrt_start"])
        if out["sqrt_start"] <= 0.0:
            raise ValueError("TaskKit menu: OPTIMIZER.sqrt_start must be > 0")
    if sched in ("cosine", "linear", "wsd"):
        out["final_ratio"] = _num("OPTIMIZER.final_ratio", opt.get("final_ratio", 0.0),
                                  *OPT_RANGES["final_ratio"])
    if sched == "wsd":
        out["decay_frac"] = _num("OPTIMIZER.decay_frac", opt.get("decay_frac", 0.2), *OPT_RANGES["decay_frac"])
    if sched == "piecewise":
        knots = opt.get("knots")
        if not isinstance(knots, (list, tuple)) or not 2 <= len(knots) <= OPT_KNOTS_MAX:
            raise ValueError(f"TaskKit menu: OPTIMIZER.knots must be a list of 2..{OPT_KNOTS_MAX} [f, m] pairs")
        kk = []
        for kn in knots:
            if not isinstance(kn, (list, tuple)) or len(kn) != 2:
                raise ValueError("TaskKit menu: each OPTIMIZER knot is [fraction, multiplier]")
            kk.append([_num("OPTIMIZER.knots f", kn[0], 0.0, 1.0), _num("OPTIMIZER.knots m", kn[1], 0.0, 1.0)])
        fs = [f for f, _ in kk]
        if fs[0] != 0.0 or fs[-1] != 1.0 or any(b <= a for a, b in zip(fs, fs[1:])):
            raise ValueError("TaskKit menu: OPTIMIZER knot fractions must run from 0 to 1, strictly increasing")
        out["knots"] = kk
    return out


def validate_ema_decay(d):
    """None -> None (the harness decay 0.9999)."""
    if d is None:
        return None
    if isinstance(d, bool):
        raise ValueError("TaskKit menu: EMA_DECAY must be a number")
    return _num("EMA_DECAY", d, *EMA_DECAY_RANGE)


def validate_batch_size(b):
    """None -> None (the default batch). The step count follows from the sample budget."""
    if b is None:
        return None
    if isinstance(b, bool) or not isinstance(b, int) or not BATCH_RANGE[0] <= b <= BATCH_RANGE[1]:
        raise ValueError(f"TaskKit menu: BATCH_SIZE must be an int in [{BATCH_RANGE[0]}, {BATCH_RANGE[1]}]")
    return int(b)


def validate_dropout(r, backbone):
    """None -> None (the backbone's preset rate)."""
    if r is None:
        return None
    if isinstance(r, bool):
        raise ValueError("TaskKit menu: DROPOUT must be a number")
    r = _num("DROPOUT", r, *DROPOUT_RANGE)
    if backbone == "dit" and r != 0.0:
        raise ValueError("TaskKit menu: the transformer backbone has no dropout layers (DROPOUT must be 0 there)")
    return r


def step_budget(base_bs, base_steps, batch):
    """Steps for a batch under the fixed sample budget base_bs * base_steps."""
    b = int(batch if batch is not None else base_bs)
    return (int(base_bs) * int(base_steps)) // b


def validate_aux_head(aux):
    if aux is None:
        return None
    if not isinstance(aux, dict) or set(aux) != {"dit_depth"}:
        raise ValueError('TaskKit menu: AUX_HEAD must be None or {"dit_depth": int}')
    d = aux["dit_depth"]
    if isinstance(d, bool) or not isinstance(d, int) or not 1 <= d <= AUX_DEPTH_MAX:
        raise ValueError(f"TaskKit menu: AUX_HEAD dit_depth must be an int in [1, {AUX_DEPTH_MAX}]")
    return {"dit_depth": int(d)}


_AUG_PROB = ("xflip", "yflip", "rotate_int", "translate_int", "scale", "rotate_frac", "aniso",
             "translate_frac", "brightness", "contrast", "lumaflip", "hue", "saturation")
_AUG_STD = ("scale_std", "aniso_std", "translate_frac_std", "brightness_std", "contrast_std", "saturation_std")
_AUG_RANGE = ("translate_int_max", "rotate_frac_max", "aniso_rotate_prob", "hue_max")


def validate_augment(aug):
    if aug is None:
        return None
    if not isinstance(aug, dict):
        raise ValueError("TaskKit menu: AUGMENT must be None or a dict")
    allowed = {"p", *_AUG_PROB, *_AUG_STD, *_AUG_RANGE}
    unknown = set(aug) - allowed
    if unknown:
        raise ValueError(f"TaskKit menu: unknown AUGMENT keys {sorted(unknown)}")
    out = {}
    for k, v in aug.items():
        lo, hi = (0.0, 1.0) if k == "p" or k in _AUG_RANGE else (0.0, 1e8) if k in _AUG_PROB else (0.0, 2.0)
        out[k] = _num(f"AUGMENT.{k}", v, lo, hi)
    if not any(out.get(k, 0.0) > 0 for k in _AUG_PROB) or out.get("p", 1.0) == 0.0:
        raise ValueError("TaskKit menu: AUGMENT enables no transform")
    return out


BACKBONES = ("edm2", "songunet", "dit")


def per_backbone(value, backbone):
    if isinstance(value, dict) and value and set(value) <= set(BACKBONES):
        if backbone not in value:
            raise ValueError(f"TaskKit menu: per-backbone value has no entry for {backbone!r}")
        return value[backbone]
    return value


PLAN_MAX_REGS = 16
PLAN_MAX_OPS = 128
PLAN_MAX_COEF = 1e3


def _plan_num(name, v, lo, hi, notes):
    """A plan number: not a number / not finite -> refused (ValueError); outside [lo, hi]
    -> accepted and noted for review (record-only bound)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"TaskKit plan: {name}={v!r} is not a number")
    if not math.isfinite(f):
        raise ValueError(f"TaskKit plan: {name}={f} is not finite")
    if f < lo or f > hi:
        notes.append(f"{name}={f:g} outside [{lo:g}, {hi:g}]")
    return f


def _plan_review(notes, n_steps, review):
    """Record-only plan bounds: append the notes to ``review`` (the dev self-check), or print
    one REVIEW_FLAG line (the evaluator); the plan is used either way. A failure while
    reporting prints a HARNESS_ALERT line and never stops the run."""
    try:
        if not notes:
            return
        uniq = list(dict.fromkeys(notes))
        if review is not None:
            review.extend(uniq)
            return
        evidence = f"n={int(n_steps)}: " + "; ".join(uniq)
        if len(evidence) > 250:
            evidence = evidence[:247] + "..."
        print("\nREVIEW_FLAG: sampling_plan bounds: " + evidence.replace("\n", " "), flush=True)
    except Exception as exc:  # noqa: BLE001 - R6: a record-only check never stops the run
        print(f"\nHARNESS_ALERT: check unavailable: sampling_plan bounds: {type(exc).__name__}: {exc}"[:300],
              flush=True)


def validate_plan(plan, n_steps, review=None):
    """The evaluator's validation of a stored plan. Refused (ValueError): a malformed plan,
    an unknown op, a register read before it is written, a non-numeric / non-finite number,
    or a number of map ops other than n_steps. Record-only (noted, the plan still runs): more
    than PLAN_MAX_OPS ops, a register index >= PLAN_MAX_REGS, more than PLAN_MAX_REGS terms in
    a lin, times outside [0, 1], coefficients outside [-PLAN_MAX_COEF, PLAN_MAX_COEF]."""
    if not isinstance(plan, dict) or set(plan) != {"ops", "out"}:
        raise ValueError('TaskKit plan: must be {"ops": [...], "out": register}')
    ops = plan["ops"]
    if not isinstance(ops, list) or not ops:
        raise ValueError("TaskKit plan: ops must be a non-empty list")
    notes = []
    if len(ops) > PLAN_MAX_OPS:
        notes.append(f"{len(ops)} ops > {PLAN_MAX_OPS}")

    def reg(r, written=None):
        if isinstance(r, bool) or not isinstance(r, int) or r < 0:
            raise ValueError(f"TaskKit plan: bad register {r!r}")
        if written is not None and r not in written:
            raise ValueError(f"TaskKit plan: register {r} read before written")
        if r >= PLAN_MAX_REGS:
            notes.append(f"register {r} >= {PLAN_MAX_REGS}")
        return r

    written = {0}
    out_ops = []
    n_map = 0
    for op in ops:
        if not isinstance(op, (list, tuple)) or not op:
            raise ValueError("TaskKit plan: each op is a list")
        if op[0] == "map" and len(op) == 5:
            dst, src = reg(op[1]), reg(op[2], written)
            s_ = _plan_num("plan s", op[3], 0.0, 1.0, notes)
            t_ = _plan_num("plan t", op[4], 0.0, 1.0, notes)
            out_ops.append(["map", dst, src, s_, t_])
            written.add(dst)
            n_map += 1
        elif op[0] == "lin" and len(op) == 4:
            dst = reg(op[1])
            terms = op[2]
            if not isinstance(terms, (list, tuple)):
                raise ValueError("TaskKit plan: lin terms must be a list")
            if len(terms) > PLAN_MAX_REGS:
                notes.append(f"lin with {len(terms)} terms > {PLAN_MAX_REGS}")
            tt = [[_plan_num("plan coef", c, -PLAN_MAX_COEF, PLAN_MAX_COEF, notes), reg(r, written)]
                  for c, r in terms]
            cn = _plan_num("plan noise coef", op[3], -PLAN_MAX_COEF, PLAN_MAX_COEF, notes)
            out_ops.append(["lin", dst, tt, cn])
            written.add(dst)
        else:
            raise ValueError(f"TaskKit plan: unknown op {op!r}")
    if n_map != int(n_steps):
        raise ValueError(f"TaskKit plan: {n_map} network evaluations for a {n_steps}-step budget")
    out = {"ops": out_ops, "out": reg(plan["out"], written)}
    _plan_review(notes, n_steps, review)
    return out


def plain(value):
    """numpy / jax scalars and arrays -> plain Python numbers and lists (recursively,
    through lists, tuples and dict values); everything else unchanged. Plain Python
    input comes back equal, with the same types (tuples become lists, as in JSON)."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist") and hasattr(value, "shape"):
        return plain(value.tolist())
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return value


def call_plan(plan_fn, n, backbone):
    """sampling_plan(n), sampling_plan(n, backbone) or sampling_plan(n, *, backbone=...)."""
    import inspect

    try:
        params = list(inspect.signature(plan_fn).parameters.values())
    except (TypeError, ValueError):
        return plan_fn(n)
    P = inspect.Parameter
    positional = [p for p in params if p.kind in (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD)]
    if len(positional) >= 2 or any(p.kind == P.VAR_POSITIONAL for p in params):
        return plan_fn(n, backbone)
    if any(p.kind == P.KEYWORD_ONLY and p.name == "backbone" for p in params) or any(
        p.kind == P.VAR_KEYWORD for p in params
    ):
        return plan_fn(n, backbone=backbone)
    return plan_fn(n)


def build_plans(plan_fn, nfes, backbone):
    """The plans the trainer stores in the checkpoint: {str(n): plan} as plain Python data."""
    return {str(int(n)): plain(call_plan(plan_fn, int(n), backbone)) for n in nfes}


def menu_from_objective(obj, backbone):
    """The validated menu of an imported objective module for one backbone (the trainer's
    bench config calls exactly this)."""
    pick = lambda name, default: per_backbone(getattr(obj, name, default), backbone)
    menu = validate(
        pick("NOISE_STD", DEFAULTS["noise_std"]),
        pick("PARAMETERIZATION", DEFAULTS["param_type"]),
        pick("SAMPLER", DEFAULTS["sampler"]),
    )
    menu["optimizer"] = validate_optimizer(pick("OPTIMIZER", None))
    menu["aux_head"] = validate_aux_head(pick("AUX_HEAD", None))
    menu["augment"] = validate_augment(pick("AUGMENT", None))
    menu["ema_decay"] = validate_ema_decay(pick("EMA_DECAY", None))
    menu["batch_size"] = validate_batch_size(pick("BATCH_SIZE", None))
    menu["dropout"] = validate_dropout(pick("DROPOUT", None), backbone)
    return menu


def check_objective(obj, backbone, nfes, review=None):
    """Dev self-check: the menu as the trainer validates it, and every sampling_plan as the
    trainer builds it and the evaluator validates it. Raises ValueError on a refusal; the
    record-only plan bounds go to ``review`` (a list) when one is given."""
    menu = menu_from_objective(obj, backbone)
    plan_fn = getattr(obj, "sampling_plan", None)
    plans = None
    if callable(plan_fn):
        import json

        plans = {}
        for k, plan in build_plans(plan_fn, nfes, backbone).items():
            try:
                json.dumps(plan)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"sampling_plan({k}): the checkpoint cannot store it ({exc})") from None
            try:
                notes = None if review is None else []
                plans[k] = validate_plan(plan, int(k), notes)
                if notes:
                    review.extend(f"sampling_plan({k}): {x}" for x in notes)
            except ValueError as exc:
                raise ValueError(f"sampling_plan({k}): {exc}") from None
    return menu, plans


def time_grid(sampler, n_steps):
    """Flow-map times (0 = noise, 1 = data) visited by the multistep rule.

    compose / pushforward: x <- X_{g[k], g[k+1]}(x) for k = 0..N-1.
    renoise: SoFlow's rule; see taskrt_eval.sample().
    """
    e = float(sampler["t_eps"])
    n = int(n_steps)
    if sampler["rule"] == "pushforward" and n == 2:
        # IMM generate_images.pushforward_generator_fn with mid_nt = [mid_eta]:
        # IMM times [T, nt_to_t(mid_eta), eps], T = 1 - e, eps = e (fm schedule).
        mid_t = sampler["mid_eta"] / (1.0 + sampler["mid_eta"])
        mid_t = min(max(mid_t, e), 1.0 - e)
        return [e, 1.0 - mid_t, 1.0 - e]
    # compose, renoise, and IMM's 'uniform' discretization for N != 2
    return [e + (1.0 - 2.0 * e) * k / n for k in range(n + 1)]
