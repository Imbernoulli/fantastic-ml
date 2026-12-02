"""Baseline `absgrad`: AbsGS homodirectional (absolute) view-space gradient
(Ye et al., ACM MM 2024, arXiv:2404.10484) inside 3DGS adaptive density control.

Port of gsplat's DefaultStrategy with `absgrad=True` (gsplat/strategy/default.py:236-237:
the densification signal is `info["means2d"].absgrad`, the per-pixel sum of absolute
sub-gradients the rasteriser accumulates, instead of the signed gradient) and
`grow_grad2d=0.0006`, the threshold gsplat's published AbsGS ablation uses (32, "Absgrad
method uses `--grow_grad2d 0.0006` config"; 29.11 vs 29.00 PSNR on Mip-NeRF 360 at 2.47M
vs 3.24M Gaussians). Every other line is the `default` baseline's (the scaffold), so the
two rows differ in exactly those two constants.

"""
from pathlib import Path

_FILE = "gsplat/custom_strategy.py"
_TEMPLATE = (Path(__file__).parent / "custom_template.py").read_text().splitlines(keepends=True)
_START, _END = 28, 114
assert _TEMPLATE[_START - 1].startswith("@dataclass") and len(_TEMPLATE) == _END
_BODY = "".join(_TEMPLATE[_START - 1:_END])

_SUBS = [
    ('    """Adaptive density control of 3DGS (Kerbl et al., SIGGRAPH 2023), as in\n'
     '    gsplat\'s DefaultStrategy:',
     '    """AbsGS (Ye et al., 2024): 3DGS adaptive density control driven by the\n'
     '    absolute (homodirectional) view-space gradient, as in gsplat\'s\n'
     '    DefaultStrategy(absgrad=True, grow_grad2d=0.0006):'),
    ("    grow_grad2d: float = 0.0002\n", "    grow_grad2d: float = 0.0006\n"),
    ("    absgrad: bool = False\n", "    absgrad: bool = True\n"),
]
for old, new in _SUBS:
    assert _BODY.count(old) == 1, old
    _BODY = _BODY.replace(old, new)

OPS = [{"op": "replace", "file": _FILE, "start_line": _START, "end_line": _END, "content": _BODY}]
