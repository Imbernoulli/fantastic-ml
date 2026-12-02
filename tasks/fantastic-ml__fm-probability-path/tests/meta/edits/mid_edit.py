from pathlib import Path

_HERE = Path(__file__).parent
OPS = [
    {"op": "create", "file": "flow-matching-gen100/gen100_fm_probability_path.py",
     "content": (_HERE / "custom_template.py").read_text()},
    {"op": "create", "file": "flow-matching-gen100/fm_path_common.py",
     "content": (_HERE / "fm_path_common.py").read_text()},
]
