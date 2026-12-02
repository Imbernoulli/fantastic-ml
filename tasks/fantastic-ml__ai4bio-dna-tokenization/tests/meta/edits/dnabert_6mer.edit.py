"""dnabert_6mer baseline: the editable region of dnatok-lab/tokenizer.py replaced by edits/methods/dnabert_6mer.py
(the method, its sources and any deviations are documented at the top of that file)."""
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_T = (_HERE / "tokenizer_template.py").read_text().splitlines()
_MARK = "# ===================== EDITABLE REGION: everything below this line ====================="
_START = _T.index(_MARK) + 2

OPS = [
    {
        "op": "replace",
        "file": "dnatok-lab/tokenizer.py",
        "start_line": _START,
        "end_line": len(_T),
        "content": (_HERE / "methods" / "dnabert_6mer.py").read_text(),
    },
]
