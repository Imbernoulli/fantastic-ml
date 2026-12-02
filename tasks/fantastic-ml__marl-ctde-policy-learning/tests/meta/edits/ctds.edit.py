"""Baseline 'ctds': replace the editable algorithm.py with arms/magpo.py (VARIANT = "ctds").

The full port and its provenance are in the arm file's docstring and.
"""

from pathlib import Path

_FILE = "Mava/mava/systems/ctde/algorithm.py"
_TEMPLATE_LINES = len((Path(__file__).parent / "src" / "algorithm_mappo.py").read_text().splitlines())
_SRC = (Path(__file__).parent / "arms" / "magpo.py").read_text()
_SRC = _SRC.replace('VARIANT = "magpo"', 'VARIANT = "ctds"', 1)

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 1, "end_line": _TEMPLATE_LINES,
     "content": _SRC},
]
