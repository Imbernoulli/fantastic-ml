"""Operations for creating the editable correction module.







"""

from pathlib import Path

_TEMPLATE_PATH = Path(__file__).parent / "custom_template.py"
_CUSTOM_PY = _TEMPLATE_PATH.read_text()

OPS = [
    {
        "op": "create",
        "file": "score-centering/custom_correction.py",
        "content": _CUSTOM_PY,
    },
]
