"""Baseline bc_init (replaces the editable region of OGPO_public/taskrt_custom.py).

bc_init: no RL. The pretrained flow policy is deployed unchanged (the null).
"""
_FILE = 'OGPO_public/taskrt_custom.py'

_CONTENT = '"""bc_init: no RL. The pretrained flow policy is deployed unchanged (the null)."""\n\n\nDECODER = {}                     # per-setting deploy decoder, picked on validation states (decoder study); {} = own sampler\n\n\ndef run(api):\n    api.deploy(api.base_flow(), **DECODER.get(api.setting_name, {}))\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 36,
        "end_line": 330,
        "content": _CONTENT,
    },
]
