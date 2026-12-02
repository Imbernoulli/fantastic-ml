"""bpaitac_ce_mse baseline: the editable region (make_objective) replaced by the bpaitac_ce_mse objective
(see recipes/bpaitac_ce_mse.objective.txt for the method, its sources and any deviations)."""
import importlib.util
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bpcov_compose", _HERE / "recipes" / "compose.py")
_compose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_compose)
_START, _END = _compose.region_lines("bpnet")

OPS = [
    {
        "op": "replace",
        "file": "bpnet-lite/coverage_train.py",
        "start_line": _START,
        "end_line": _END,
        "content": _compose.region("bpaitac_ce_mse"),
    },
]
