"""Compose the editable region of coverage_train.py for one objective: the region is
exactly the recipe's `def make_objective(data, kit)` (recipes/<name>.objective.txt,
each with its provenance block)."""
from pathlib import Path

_HERE = Path(__file__).resolve().parent
RECIPES = ("bpnet", "chrombpnet", "bpaitac_pnll", "bpaitac_ce_mse", "borzoi_pm",
           "alphagenome_mp", "mse_null", "puffin", "puffin_d", "clipnet")


def region(recipe: str) -> str:
    if recipe not in RECIPES:
        raise KeyError(recipe)
    return (_HERE / f"{recipe}.objective.txt").read_text()


def driver(recipe: str = "bpnet") -> str:
    tpl = (_HERE.parent / "custom_template.py").read_text()
    assert tpl.count("# @@REGION@@\n") == 1
    return tpl.replace("# @@REGION@@\n", region(recipe))


def region_lines(recipe: str = "bpnet"):
    """1-based (start, end) line numbers of the editable region in driver(recipe)."""
    lines = driver(recipe).splitlines()
    b = next(i for i, l in enumerate(lines) if "BEGIN EDITABLE REGION" in l)
    e = next(i for i, l in enumerate(lines) if "END EDITABLE REGION" in l)
    # region body = lines strictly between the separator after BEGIN and the one before END
    return b + 3, e - 1
