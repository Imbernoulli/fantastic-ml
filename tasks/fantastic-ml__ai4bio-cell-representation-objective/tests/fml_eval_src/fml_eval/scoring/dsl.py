"""DSL for writing score_spec.py files.

Usage in a score_spec.py::

    from fml_eval.scoring.dsl import *

    term("my_metric",
        col("leaderboard_column")
        .lower()
        .log()
        .bounded_power(bound=0.0)
    )

    setting("env1", weighted_mean(("my_metric", 1.0)))
    task(gmean("env1"))

Specs use fixed-endpoint log-gap terms and an arithmetic mean::

    term("acc", col("acc").higher().log_gap(phi="raw", end=1.0, g0=0.75, floor=0.0066))
    setting("env1", weighted_mean(("acc", 1.0)))
    task(arithmetic_mean("env1"))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fml_eval.scoring.spec import (
    AnchorRef,
    BestAnchoredSpec,
    DEFAULT_REF_SCORE,
    SettingSpec,
    TaskScoreSpec,
    TermSpec,
)

__all__ = [
    "col",
    "derived",
    "term",
    "setting",
    "task",
    "weighted_mean",
    "gmean",
    "arithmetic_mean",
    "penalty_upper",
    "penalty_lower",
    "bl_worst",
    "bl_best",
    "const",
    "quick_spec",
    "best_anchored",
    "BestAnchoredSpec",
]


# ---------------------------------------------------------------------------
# Registry (collects declarations during score_spec.py execution)
# ---------------------------------------------------------------------------

class _Registry:
    def __init__(self) -> None:
        self.terms: dict[str, TermSpec] = {}
        self.settings: dict[str, SettingSpec] = {}
        self.task_agg: str = "gmean"
        self.score_scale: float = 1.0
        self.derived: dict = {}

    def to_task_spec(self) -> TaskScoreSpec:
        return TaskScoreSpec(
            terms=dict(self.terms),
            settings=dict(self.settings),
            task_agg=self.task_agg,
            score_scale=self.score_scale,
            derived=dict(self.derived),
        )


_REGISTRY: _Registry = _Registry()


def _new_registry() -> _Registry:
    return _Registry()


# ---------------------------------------------------------------------------
# Anchor references
# ---------------------------------------------------------------------------

def bl_worst(metric: str) -> AnchorRef:
    """Symbolic reference to the worst baseline value for *metric*."""
    return AnchorRef(kind="bl_worst", metric=metric)


def bl_best(metric: str) -> AnchorRef:
    """Symbolic reference to the best baseline value for *metric*."""
    return AnchorRef(kind="bl_best", metric=metric)


def const(value: float) -> AnchorRef:
    """Concrete constant value."""
    return AnchorRef(kind="const", value=value)


# ---------------------------------------------------------------------------
# Column expression builder
# ---------------------------------------------------------------------------

class ColExpr:
    """Fluent builder for a metric term."""

    def __init__(self, metric: str) -> None:
        self._metric = metric
        self._direction: str = "higher"
        self._transform: str = "id"

    def higher(self) -> ColExpr:
        self._direction = "higher"
        return self

    def lower(self) -> ColExpr:
        self._direction = "lower"
        return self

    def id(self) -> ColExpr:
        self._transform = "id"
        return self

    def log(self) -> ColExpr:
        self._transform = "log"
        return self

    def log1p(self) -> ColExpr:
        self._transform = "log1p"
        return self

    def bounded_power(
        self,
        bound: float | AnchorRef,
        ref: float | AnchorRef | None = None,
        ref_score: float = DEFAULT_REF_SCORE,
    ) -> TermSpec:
        """Create a bounded_power term spec."""
        bound_val = bound.value if isinstance(bound, AnchorRef) and bound.kind == "const" else bound
        return TermSpec(
            name="",  # filled by term()
            metric=self._metric,
            role="objective",
            direction=self._direction,
            transform=self._transform,
            norm_type="bounded_power",
            bound=float(bound_val) if isinstance(bound_val, (int, float)) else None,
            ref=ref,
            ref_score=ref_score,
        )

    def log_gap(
        self,
        phi: str,
        end: float,
        g0: float,
        floor: float,
        crash_bound: float | None = None,
    ) -> TermSpec:
        """Create a log_gap term: score = clip(ln((g0+f)/(g+f)) / ln((g0+f)/f), 0, 1),
        g = max(0, s * (end - phi(x))), with every parameter fixed here on the phi
        scale (*end* is phi(x_e); *floor* is f).  The direction comes from
        .higher() / .lower(); the transform (.log() etc.) is not used, phi is.

        *crash_bound* only feeds the crash-default validator (a raw-space
        theoretical bound, as bounded_power's ``bound``); it never moves the score.
        """
        from fml_eval.scoring.primitives import PHI
        if phi not in PHI:
            raise ValueError(f"log_gap: unknown phi {phi!r}")
        if not (float(g0) > 0 and float(floor) > 0):
            raise ValueError(f"log_gap: g0 and floor must be > 0 (got {g0}, {floor})")
        return TermSpec(
            name="",  # filled by term()
            metric=self._metric,
            role="objective",
            direction=self._direction,
            transform=self._transform,
            norm_type="log_gap",
            bound=float(crash_bound) if crash_bound is not None else None,
            phi=phi,
            phi_end=float(end),
            g0=float(g0),
            floor=float(floor),
        )

    def sigmoid(
        self,
        ref: float | AnchorRef | None = None,
        ref_score: float = DEFAULT_REF_SCORE,
        scale: float | None = None,
    ) -> TermSpec:
        """Create a sigmoid term spec."""
        return TermSpec(
            name="",  # filled by term()
            metric=self._metric,
            role="objective",
            direction=self._direction,
            transform=self._transform,
            norm_type="sigmoid",
            ref=ref,
            ref_score=ref_score,
            scale=scale,
        )


def col(metric: str) -> ColExpr:
    """Start building a term from leaderboard column *metric*."""
    return ColExpr(metric)


# ---------------------------------------------------------------------------
# best_anchored (opt-in modifier of an objective term)
# ---------------------------------------------------------------------------

def best_anchored(
    spec: TermSpec | str,
    guard: float,
    lam: float | None = None,
    end: float | None = None,
    gap_floor: float | None = None,
    scale: float = 1.0,
) -> TermSpec:
    """Score *spec* below the best baseline from the best's own term score and the
    gap ratio: ``s_best * (g_best / (g - guard)) ** lam`` (``s_best`` within *guard*
    of the best).  At or above the best the term keeps its own curve, so the best
    baseline's score is unchanged.  *guard* is on the gap's scale (phi for log_gap,
    direction+transform otherwise); *end* (raw units) overrides the term's bound and
    is required for a sigmoid term.  *scale* in (0, 1] multiplies the whole term
    (above and below the best): the calibration that keeps every baseline at or
    below the old best task score when term-bests differ.  Usage::

        term("acc", best_anchored(col("acc").higher().log_gap(...), guard=0.01))
        best_anchored("acc", guard=0.01)    # same, on a term registered above

    Returns the (modified) TermSpec.
    """
    import math
    if isinstance(spec, str):
        if spec not in _REGISTRY.terms:
            raise ValueError(f"best_anchored: no term {spec!r} registered yet")
        spec = _REGISTRY.terms[spec]
    if not isinstance(spec, TermSpec) or spec.role != "objective":
        raise ValueError("best_anchored wraps an objective term (not a constraint)")
    if not (float(guard) >= 0 and math.isfinite(float(guard))):
        raise ValueError(f"best_anchored: guard must be finite and >= 0 (got {guard})")
    if lam is not None and not (float(lam) > 0 and math.isfinite(float(lam))):
        raise ValueError(f"best_anchored: lam must be finite and > 0 (got {lam})")
    if not (0.0 < float(scale) <= 1.0):
        raise ValueError(f"best_anchored: scale must be in (0, 1] (got {scale})")
    if spec.norm_type != "log_gap" and end is None and spec.bound is None:
        raise ValueError(f"best_anchored: a {spec.norm_type} term without a bound needs end=")
    spec.best_anchored = BestAnchoredSpec(
        guard=float(guard),
        lam=None if lam is None else float(lam),
        end=None if end is None else float(end),
        gap_floor=None if gap_floor is None else float(gap_floor),
        scale=float(scale),
    )
    return spec


# ---------------------------------------------------------------------------
# Constraint helpers
# ---------------------------------------------------------------------------

def penalty_upper(
    col_expr: ColExpr,
    target: float,
    sharpness: float = 0.15,
) -> TermSpec:
    """Create an upper-bound constraint term (x <= target)."""
    return TermSpec(
        name="",
        metric=col_expr._metric,
        role="constraint",
        direction=col_expr._direction,
        transform=col_expr._transform,
        norm_type="penalty_upper",
        constraint_target=target,
        constraint_sharpness=sharpness,
    )


def penalty_lower(
    col_expr: ColExpr,
    target: float,
    sharpness: float = 0.15,
) -> TermSpec:
    """Create a lower-bound constraint term (x >= target)."""
    return TermSpec(
        name="",
        metric=col_expr._metric,
        role="constraint",
        direction=col_expr._direction,
        transform=col_expr._transform,
        norm_type="penalty_lower",
        constraint_target=target,
        constraint_sharpness=sharpness,
    )


# ---------------------------------------------------------------------------
# Registration functions
# ---------------------------------------------------------------------------

def derived(name: str, fn) -> None:
    """Register a derived column: ``fn(record) -> float | None`` computed from the record's other columns
    before scoring (a term can then reference *name*).  Baseline anchors get the same column.  ``None``
    (e.g. a missing input) leaves the column missing, which invalidates the setting as any missing metric does."""
    _REGISTRY.derived[name] = fn


def term(name: str, spec: TermSpec) -> None:
    """Register a named term in the current score spec."""
    spec.name = name
    _REGISTRY.terms[name] = spec


# ---------------------------------------------------------------------------
# Aggregation expressions
# ---------------------------------------------------------------------------

@dataclass
class _WeightedMeanExpr:
    items: list[tuple[str, float]]


@dataclass
class _GmeanExpr:
    setting_names: list[str]
    kind: str = "gmean"


def weighted_mean(*term_weights: tuple[str, float]) -> _WeightedMeanExpr:
    """Weighted average of objective terms within a setting."""
    return _WeightedMeanExpr(items=list(term_weights))


def gmean(*setting_names: str) -> _GmeanExpr:
    """Geometric mean across settings (each floored at GMEAN_EPS)."""
    return _GmeanExpr(setting_names=list(setting_names))


def arithmetic_mean(*setting_names: str) -> _GmeanExpr:
    """Arithmetic mean across settings (no floor: a valid setting at its start scores 0
    and costs only its own share).  An invalid setting still zeroes the whole record."""
    return _GmeanExpr(setting_names=list(setting_names), kind="mean")


def setting(
    name: str,
    agg: _WeightedMeanExpr,
    constraints: list[str] | None = None,
    weight: float = 1.0,
) -> None:
    """Register a named setting in the current score spec.  ``weight`` is the setting's
    share of the task aggregation (task score = sum_s w_s S_s / sum_s w_s for
    arithmetic_mean, the weighted geometric mean for gmean); 1.0 for every setting is
    the plain mean."""
    w = float(weight)
    if not (w > 0.0 and w < float("inf")):
        raise ValueError(f"setting {name!r}: weight must be a positive finite number, not {weight!r}")
    _REGISTRY.settings[name] = SettingSpec(
        name=name,
        terms=agg.items,
        constraints=constraints or [],
        weight=w,
    )


def task(agg: _GmeanExpr, *, score_scale: float = 1.0) -> None:
    """Register task aggregation and optional uniform downward calibration.

    The default leaves every score unchanged. A scale in (0, 1] multiplies
    only the final valid task score; term and setting scores stay unchanged.
    """
    scale = float(score_scale)
    if not 0.0 < scale <= 1.0:
        raise ValueError("score_scale must be finite and in (0, 1]")
    _REGISTRY.score_scale = scale
    _REGISTRY.task_agg = getattr(agg, "kind", "gmean")
    # Ensure all referenced settings exist
    for sn in agg.setting_names:
        if sn not in _REGISTRY.settings:
            raise ValueError(f"task() references undefined setting '{sn}'")
    if _REGISTRY.task_agg == "mean" and set(agg.setting_names) != set(_REGISTRY.settings):
        # the mean is taken over spec.settings; a setting registered but left out of
        # task() would still be averaged in, so the two must agree
        raise ValueError("arithmetic_mean() must name every registered setting")


# ---------------------------------------------------------------------------
# quick_spec: shortcut for common patterns
# ---------------------------------------------------------------------------

def quick_spec(
    metrics: dict[str, dict[str, Any]],
    settings_from: str = "labels",
    task_agg: str = "gmean",
) -> None:
    """Generate a full spec from a compact declaration.

    *metrics* maps a pattern (possibly with ``*`` wildcard) to a dict with:
      - direction: "higher" | "lower"
      - norm: "bounded" | "sigmoid"
      - bound: float (for bounded)
      - ref: float (optional, auto from current best baseline if omitted)
      - ref_score: float (default 0.1)
      - weight: float (default 1.0)
      - role: "objective" | "constraint" | "drop" (default "objective")

    When ``settings_from="labels"``, the wildcard ``*`` in the metric key
    is expanded at evaluation time against actual leaderboard columns,
    and the matched suffix is used as the setting name.

    This function is expanded by the evaluator, not at spec load time.
    It stores the raw declaration for the evaluator to process.
    """
    # Store the quick_spec data directly in the registry for later expansion
    _REGISTRY._quick_spec = {  # type: ignore[attr-defined]
        "metrics": metrics,
        "settings_from": settings_from,
        "task_agg": task_agg,
    }
