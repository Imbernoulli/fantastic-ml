"""len_neg baseline: a constant signal of -0.1 on every sampled token.

The signal uses no teacher and no reference information.  It is handed to the
default stage 2 (`pg_loss(advantage)`) as it is; padding and rejected rollouts
are masked by the fixed side.

No external citation; workspace method.
"""
#

_FILE = "opd2/src/open_r1/trainers/custom_token_signal.py"

_BODY = """\
    # len_neg: constant -0.1 on every sampled token; no teacher or reference
    # information.  The default stage 2 applies the fixed policy-gradient
    # loss to it.
    return torch.full_like(student_lp, -0.1)
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 159, "end_line": 163, "content": _BODY},
]
