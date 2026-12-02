"""Shared builder of the baseline edit ops (rigorous_codebase, edit-only).

Every baseline replaces the whole editable recipe, causal-forcing/init_recipe.py
(the starter from recipe_template.py), with its port from recipes/<arm>.py.
Provenance is at the top of each recipe file and.
"""
from pathlib import Path

_E = Path(__file__).resolve().parent
_FILE = "causal-forcing/init_recipe.py"
END_LINE = len((_E / "recipe_template.py").read_text().splitlines())


def ops_for(arm: str) -> list:
    src = _E / "recipe_template.py" if arm == "no_init" else _E / "recipes" / f"{arm}.py"
    return [{"op": "replace", "file": _FILE, "start_line": 1, "end_line": END_LINE,
             "content": src.read_text()}]
