"""Mid-edit: create the editable update-rule scaffold for dl-dynamics-grokking-transition."""
from pathlib import Path

_TEMPLATE = Path(__file__).parent / "custom_template.py"

OPS = [
    {
        "op": "create",
        "file": "Omnigrok/custom_rule.py",
        "content": _TEMPLATE.read_text(),
    },
]
