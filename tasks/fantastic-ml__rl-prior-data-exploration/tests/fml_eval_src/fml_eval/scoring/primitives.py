"""Pure math primitives for score normalization.

Normalization functions:
- bounded_power: metrics with a theoretical bound (accuracy, loss, FID, ...)
- sigmoid_score: metrics without a theoretical bound (reward, throughput, ...)
- log_gap_score: fixed start and end, scored by how many times the remaining
  gap to the end has shrunk (scoring rule; parameters in the spec, no
  baseline anchors)
- best_anchored_score: opt-in modifier for any of the above with an end; below the
  best baseline the term is scored from the best's own score and the gap ratio

Plus constraint penalty functions for hard requirements (e.g., cost <= 25).
"""

from __future__ import annotations

import math
import warnings

GAMMA_MIN = 0.1
GAMMA_MAX = 10.0


# ---------------------------------------------------------------------------
# bounded_power
# ---------------------------------------------------------------------------

def bounded_power(x: float, floor: float, bound: float, gamma: float) -> float:
    """Normalize *x* into [0, 1] via a power curve between *floor* and *bound*.

    After direction unification (higher-is-better):

    * When ``bound`` is on the "better" side of ``floor`` (``bound > floor``) —
      the standard case used for metrics with a well-defined theoretical
      ceiling such as loss (``bound=0``) — the curve is::

          r = clip((x - floor) / (bound - floor), 0, 1)
          score = r ** gamma

      i.e. ``floor`` maps to score 0 and ``bound`` maps to score 1.

    * When ``bound`` is on the "worse" side of ``floor`` (``bound < floor``) —
      the pattern used for higher-is-better metrics where the spec anchors
      ``bound`` at a hard sanity floor such as random-guessing accuracy
      (``bound=25`` for arc_easy / hellaswag) — the score is inverted so that
      ``floor`` (best-baseline reference) still maps to 1 and ``bound``
      (random floor) maps to 0. Values worse than ``bound`` clip to 0
      instead of being silently inverted to 1.

    * Degenerate case ``bound == floor``: the baseline set is saturated at
      the theoretical bound (worst baseline == best baseline == bound), so
      the normalization interval has vanished. This is the limit of the
      standard formula as ``floor -> bound``: a step at the saturated point.
      Submissions that reach the bound score 1, anything strictly below
      scores 0 — NOT a free 1.0 for failing submissions (which an
      unconditional ``return 1.0`` would grant, e.g. a 0% success rate on a
      saturated success-rate term).
    """
    if math.isnan(x):
        return 0.0
    if bound == floor:
        return 1.0 if x >= bound else 0.0
    if bound > floor:
        # Standard orientation: floor=worst, bound=best.
        r = (x - floor) / (bound - floor)
    else:
        # Inverted spec convention: bound is a hard sanity floor (worse side),
        # floor anchors the baseline reference.
        r = (x - bound) / (floor - bound)
    r = max(0.0, min(1.0, r))
    return r ** gamma


def solve_gamma(floor: float, bound: float, ref: float, ref_score: float) -> float:
    """Solve gamma such that ``bounded_power(ref, floor, bound, gamma) == ref_score``.

    Returns gamma clamped to [GAMMA_MIN, GAMMA_MAX].
    """
    if bound == floor:
        return 1.0
    # Mirror the inverted-spec convention used in ``bounded_power``.
    if bound > floor:
        r_ref = (ref - floor) / (bound - floor)
    else:
        r_ref = (ref - bound) / (floor - bound)
    r_ref = max(0.0, min(1.0, r_ref))
    # Degenerate: ref at floor or at bound
    if r_ref <= 0.0 or r_ref >= 1.0:
        warnings.warn(
            f"solve_gamma: r(ref)={r_ref:.4f} is degenerate (ref={ref}, "
            f"floor={floor}, bound={bound}). Falling back to gamma=1.",
            stacklevel=2,
        )
        return 1.0
    ref_score = max(1e-9, min(1.0 - 1e-9, ref_score))
    gamma = math.log(ref_score) / math.log(r_ref)
    gamma = max(GAMMA_MIN, min(GAMMA_MAX, gamma))
    return gamma


# ---------------------------------------------------------------------------
# sigmoid_score
# ---------------------------------------------------------------------------

def sigmoid_score(y: float, floor: float, scale: float) -> float:
    """Normalize *y* into [0, 1) via a shifted sigmoid.

    score(y) = 2 * sigma((y - floor) / scale) - 1   for y >= floor
    score(y) = 0                                      for y < floor

    Maps floor -> 0, approaches 1 as y -> +inf.
    """
    if math.isnan(y):
        return 0.0
    if y <= floor:
        return 0.0
    if scale <= 0:
        return 0.0
    z = (y - floor) / scale
    # Prevent overflow in exp
    if z > 30:
        return 1.0
    sig = 1.0 / (1.0 + math.exp(-z))
    return 2.0 * sig - 1.0


def solve_scale(floor: float, ref: float, ref_score: float) -> float:
    """Solve *scale* such that ``sigmoid_score(ref, floor, scale) == ref_score``.

    From: ref_score = 2 * sigma((ref - floor) / scale) - 1
    =>    sigma(z) = (ref_score + 1) / 2
    =>    z = logit((ref_score + 1) / 2)
    =>    scale = (ref - floor) / z
    """
    if ref <= floor:
        warnings.warn(
            f"solve_scale: ref={ref} <= floor={floor}. Using scale=1.0.",
            stacklevel=2,
        )
        return 1.0
    ref_score = max(0.05, min(0.95, ref_score))
    p = (ref_score + 1.0) / 2.0
    # logit(p) = log(p / (1-p))
    z = math.log(p / (1.0 - p))
    if z <= 0:
        return 1.0
    return (ref - floor) / z


# ---------------------------------------------------------------------------
# log_gap: progress as the log of the factor by which the remaining gap shrank
# ---------------------------------------------------------------------------

# Scale transforms phi for log_gap terms.  The gap, the end and the floor all
# live on this scale.
#   raw  : phi(x) = x
#   log  : phi(x) = ln x            (perplexity: the gap is a loss gap)
#   psnr : phi(x) = -10^(-x/10)     (= -MSE; the natural end is MSE 0, phi_end 0)
#   cost : phi(x) = -1/x            (a rate-type efficiency metric scored on its
#                                    cost scale, cost per unit = 1/x)
PHI = {
    "raw": lambda x: float(x),
    "log": lambda x: math.log(x),
    "psnr": lambda x: -(10.0 ** (-float(x) / 10.0)),
    "cost": lambda x: -1.0 / float(x),
}


def phi_value(x: float, phi: str) -> float | None:
    """phi(x), or None when x is outside phi's domain or the result is not finite."""
    fn = PHI.get(phi)
    if fn is None:
        raise ValueError(f"Unknown phi: {phi!r}")
    try:
        y = fn(x)
    except (ValueError, OverflowError, TypeError, ZeroDivisionError):
        return None
    return y if math.isfinite(y) else None


def log_gap_score(x: float | None, phi: str, sign: float, phi_end: float,
                  g0: float, floor: float) -> float:
    """Score one term on the log-gap ruler.

        g(x)  = max(0, sign * (phi_end - phi(x)))         remaining gap
        score = clip(ln((g0 + f) / (g(x) + f)) / ln((g0 + f) / f), 0, 1)

    *g0* is the start's gap and *floor* (f) the measurement floor, both on the
    phi scale; the denominator is the term's own span.  The start scores 0, the
    end (to within f) scores 1, and every equal-factor cut of the remaining gap
    adds the same amount.  A missing value, or one outside phi's domain, scores 0.
    """
    if x is None:
        return 0.0
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(xf):
        return 0.0
    y = phi_value(xf, phi)
    if y is None:
        return 0.0
    if not (floor > 0 and g0 > 0):
        raise ValueError(f"log_gap needs g0 > 0 and floor > 0 (got g0={g0}, floor={floor})")
    g = max(0.0, sign * (phi_end - y))
    v = math.log((g0 + floor) / (g + floor)) / math.log((g0 + floor) / floor)
    return min(1.0, max(0.0, v))


# ---------------------------------------------------------------------------
# best_anchored: below the best baseline, score from the best's own term score
# ---------------------------------------------------------------------------

# lam = 1 / (K * delta0), K = 5.3, delta0 = 0.0767: the smooth best-anchored rule
# (a factor e^delta0 of extra remaining gap costs 1/K of the best's score, in log)
BEST_ANCHORED_LAMBDA = 1.0 / (5.3 * 0.0767)


def best_anchored_score(s_best: float, g: float, g_best: float, lam: float,
                        guard: float, gap_floor: float = 0.0) -> float:
    """Score of a record whose remaining gap to the end is *g*, worse than the best
    baseline's gap *g_best*, anchored on the best baseline's term score *s_best*:

        g, g_best floored at gap_floor
        score = s_best                                  if g <= g_best + guard
        score = s_best * (g_best / (g - guard)) ** lam  otherwise

    *guard* is the tie band (two noise sigmas, on the gap's scale): a record within it
    of the best is not told apart from it, and the decay starts from the band's edge,
    so the curve is continuous.  The result is in (0, s_best]; it never exceeds the
    best baseline's own score.  Records at or above the best are not scored here (the
    caller keeps the term's own curve there).
    """
    if not (lam > 0 and math.isfinite(lam)):
        raise ValueError(f"best_anchored needs lam > 0 (got {lam})")
    if not (guard >= 0 and math.isfinite(guard)):
        raise ValueError(f"best_anchored needs guard >= 0 (got {guard})")
    gf = max(float(gap_floor), 0.0)
    g = max(float(g), gf)
    g_best = max(float(g_best), gf)
    if g <= g_best + guard:
        return float(s_best)
    if g_best <= 0.0:
        return 0.0
    return float(s_best) * (g_best / (g - guard)) ** lam


def arithmetic_mean(values: list[float]) -> float:
    """Plain mean of setting scores; an empty list (no settings) is 0.0."""
    return sum(values) / len(values) if values else 0.0


# ---------------------------------------------------------------------------
# Constraint penalties
# ---------------------------------------------------------------------------

def penalty_upper(x: float, target: float, sharpness: float = 0.15) -> float:
    """Penalty for upper-bound constraint ``x <= target``.

    Returns 1.0 if satisfied, exponential decay otherwise.
    """
    if math.isnan(x):
        return 0.0
    if x <= target:
        return 1.0
    return math.exp(-sharpness * (x - target))


def penalty_lower(x: float, target: float, sharpness: float = 0.15) -> float:
    """Penalty for lower-bound constraint ``x >= target``.

    Returns 1.0 if satisfied, exponential decay otherwise.
    """
    if math.isnan(x):
        return 0.0
    if x >= target:
        return 1.0
    return math.exp(-sharpness * (target - x))


# ---------------------------------------------------------------------------
# Direction + transform helpers
# ---------------------------------------------------------------------------

TRANSFORMS = {
    "id": lambda x: x,
    "log": lambda x: math.log(max(x, 1e-30)),
    "log1p": lambda x: math.log1p(max(x, 0.0)),
}


def apply_direction_and_transform(
    x: float, direction: str, transform: str,
) -> float:
    """Unify raw metric to higher-is-better internal space.

    y = sign * transform(x)
    """
    if math.isnan(x):
        return float("nan")
    tfn = TRANSFORMS.get(transform)
    if tfn is None:
        raise ValueError(f"Unknown transform: {transform!r}")
    val = tfn(x)
    if direction == "lower":
        val = -val
    elif direction != "higher":
        raise ValueError(f"Unknown direction: {direction!r}")
    return val
