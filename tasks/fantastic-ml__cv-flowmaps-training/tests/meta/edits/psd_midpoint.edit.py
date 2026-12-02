"""Baseline psd_midpoint: replaces the editable objective (see baseline_reference_ops.py)."""

import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parent / "baseline_reference_ops.py"
_spec = importlib.util.spec_from_file_location("baseline_reference_ops", _p)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)

OPS = _mod.ops_for("psd_midpoint")
