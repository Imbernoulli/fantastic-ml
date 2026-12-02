"""Data model for score specifications and loader for score_spec.py files."""

from __future__ import annotations

import importlib.util
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_REF_SCORE = 0.1
META_COLS = {"timestamp", "model", "is_final", "seed"}
NON_METRIC_COLS = {
    "baseline",
    "workload",
    "budget",
    "regime",
    "trace_mode",
    "n_prompts",
    "budget_scale",
}
NON_METRIC_PREFIXES = ("elapsed_", "n_samples", "n_prompts")


# ---------------------------------------------------------------------------
# Symbolic anchor references (resolved at evaluation time)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnchorRef:
    """Symbolic reference to a baseline anchor value, resolved at eval time."""
    kind: str          # "bl_worst", "bl_best", "const"
    metric: str = ""   # leaderboard column name (for bl_* kinds)
    value: float = 0.0 # concrete value (for "const" kind)


# ---------------------------------------------------------------------------
# Spec dataclasses
# ---------------------------------------------------------------------------

@dataclass
class BestAnchoredSpec:
    """Opt-in best-anchored scoring for one objective term (default off: a term
    without it scores exactly as before).

    A record at or above the best baseline keeps the term's own curve; below it the
    term scores ``s_best * (g_best / (g - guard)) ** lam`` (primitives.best_anchored_score),
    s_best being the best baseline's score on the term's own curve.

    Gaps are measured to the end on the term's scale: phi scale for log_gap (end =
    phi_end), direction+transform scale otherwise (end = ``end`` in raw units, else
    the term's ``bound``; a sigmoid term has no end and must give one).
    """
    guard: float                          # tie band on the gap scale (2 sigma); 0 = none
    lam: float | None = None              # decay exponent; None = BEST_ANCHORED_LAMBDA
    end: float | None = None              # raw-space end override
    gap_floor: float | None = None        # None = the log_gap floor, else the guard (or 1e-12)
    scale: float = 1.0                    # in (0, 1]: multiplies the whole term ("keep the lower"
                                          # calibration so no baseline exceeds the old best)


@dataclass
class TermSpec:
    """Specification for a single metric term."""
    name: str
    metric: str                           # leaderboard column name
    role: str = "objective"               # "objective" | "constraint" | "drop"
    direction: str = "higher"             # "higher" | "lower"
    transform: str = "id"                 # "id" | "log" | "log1p"
    norm_type: str = "sigmoid"            # "bounded_power" | "sigmoid" | "log_gap"
    # bounded_power params.  On a log_gap term `bound` is used only by the
    # crash-default validator (evaluate._validate_setting), never for the score.
    bound: float | None = None            # theoretical bound (in raw space)
    # log_gap params (all on the phi scale; fixed in the spec, no anchors)
    phi: str | None = None                # "raw" | "log" | "psnr" | "cost"
    phi_end: float | None = None          # the end x_e, as phi(x_e)
    g0: float | None = None               # the start's gap g(x_s) (or the imputed span)
    floor: float | None = None            # f = sqrt(f_meas^2 + u_end^2)
    # shared calibration
    ref: float | AnchorRef | None = None  # reference value or symbolic ref
    ref_score: float = DEFAULT_REF_SCORE # target score at ref
    scale: float | None = None            # direct scale for sigmoid
    # constraint params
    constraint_target: float | None = None
    constraint_sharpness: float = 0.15
    # opt-in: score below the best baseline from the best's own score (None = off)
    best_anchored: BestAnchoredSpec | None = None


@dataclass
class SettingSpec:
    """Specification for one evaluation setting (env / dataset / bench)."""
    name: str
    terms: list[tuple[str, float]] = field(default_factory=list)  # (term_name, weight)
    constraints: list[str] = field(default_factory=list)           # term_names
    weight: float = 1.0                   # the setting's share of the task score (1.0 everywhere = equal)


@dataclass
class TaskScoreSpec:
    """Full score specification for a task."""
    terms: dict[str, TermSpec] = field(default_factory=dict)
    settings: dict[str, SettingSpec] = field(default_factory=dict)
    task_agg: str = "gmean"               # "gmean" (floored at GMEAN_EPS) | "mean"
    # name -> fn(record) -> float | None: columns computed from a record's other columns before scoring
    # (e.g. a cross-setting integral); baselines' anchors get the same column (BaselineAnchors.add_derived)
    derived: dict = field(default_factory=dict)
    score_scale: float = 1.0             # optional uniform downward task calibration

    def __post_init__(self) -> None:
        if not 0.0 < float(self.score_scale) <= 1.0:
            raise ValueError("score_scale must be finite and in (0, 1]")


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_score_spec(task_dir: Path) -> TaskScoreSpec | None:
    """Execute ``score_spec.py`` in *task_dir* and return the collected spec.

    Returns None if no score_spec.py exists.
    """
    spec_path = Path(task_dir) / "score_spec.py"
    if not spec_path.exists():
        return None

    # Import the DSL module to set up the registry
    from fml_eval.scoring import dsl as dsl_mod

    registry = dsl_mod._new_registry()
    prev = dsl_mod._REGISTRY
    dsl_mod._REGISTRY = registry
    try:
        mod_spec = importlib.util.spec_from_file_location(
            f"score_spec_{task_dir.name}", spec_path,
        )
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    finally:
        dsl_mod._REGISTRY = prev

    return registry.to_task_spec()


def validate_score_spec(
    spec: TaskScoreSpec,
    available_metrics: list[str],
) -> list[str]:
    """Return a list of warnings about the spec."""
    warns: list[str] = []
    avail = set(available_metrics)
    for tname, tspec in spec.terms.items():
        if tspec.role == "drop":
            continue
        if tspec.metric not in avail:
            warns.append(f"Term '{tname}': metric '{tspec.metric}' not found in leaderboard")
        if tspec.norm_type == "bounded_power" and tspec.bound is None:
            warns.append(f"Term '{tname}': bounded_power requires 'bound'")
        if tspec.norm_type == "log_gap" and None in (tspec.phi, tspec.phi_end, tspec.g0, tspec.floor):
            warns.append(f"Term '{tname}': log_gap requires phi, phi_end, g0 and floor")
        ba = getattr(tspec, "best_anchored", None)
        if ba is not None:
            if tspec.role != "objective":
                warns.append(f"Term '{tname}': best_anchored applies to objective terms only")
            elif tspec.norm_type != "log_gap" and ba.end is None and tspec.bound is None:
                warns.append(f"Term '{tname}': best_anchored needs an end (no bound on a {tspec.norm_type} term)")

    # Check all term references in settings exist
    defined_terms = set(spec.terms.keys())
    for sname, sspec in spec.settings.items():
        for term_name, _ in sspec.terms:
            if term_name not in defined_terms:
                warns.append(f"Setting '{sname}': references undefined term '{term_name}'")
        for cname in sspec.constraints:
            if cname not in defined_terms:
                warns.append(f"Setting '{sname}': references undefined constraint '{cname}'")

    return warns


def leaderboard_declared_metrics(task_dir: Path) -> list[str]:
    """Return metric-like columns declared in leaderboard.csv's header."""
    lb_path = Path(task_dir) / "leaderboard.csv"
    if not lb_path.exists():
        return []
    try:
        with lb_path.open(newline="") as f:
            header = next(csv.reader(f), [])
    except StopIteration:
        return []

    out: list[str] = []
    for col in header:
        if col in META_COLS or col in NON_METRIC_COLS:
            continue
        if col.startswith(NON_METRIC_PREFIXES):
            continue
        if col.endswith("_std"):
            continue
        out.append(col)
    return out
