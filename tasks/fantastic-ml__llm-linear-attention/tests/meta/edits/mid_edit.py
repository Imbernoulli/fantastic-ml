"""Create the nanoGPT/custom_pretrain.py scaffold; its editable region is lines 85-159."""
from pathlib import Path

_TEMPLATE = Path(__file__).resolve().parent.parent / "scripts" / "custom_template.py"

OPS = [
    {
        "op": "create",
        "file": "nanoGPT/custom_pretrain.py",
        "content": _TEMPLATE.read_text(),
    },
]
