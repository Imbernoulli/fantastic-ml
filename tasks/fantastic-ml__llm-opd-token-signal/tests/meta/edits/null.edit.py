"""null baseline: a constant signal of 1 on every sampled token.

The signal satisfies the interface while carrying no information from the
teacher or the reference.  Stage 1 returns `torch.ones_like(student_lp)` and
stage 2 is the default `pg_loss(advantage)`.  The fixed side multiplies the
signal by its constant, zeroes padding and rejected rollouts, and averages the
loss with the configured `loss_type`.

No external citation; workspace method.



"""

_FILE = "opd2/src/open_r1/trainers/custom_token_signal.py"

_BODY = """\
    # null: constant signal of 1 on every sampled token; no teacher and no
    # reference information.
    return torch.ones_like(student_lp)
"""

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 159,
        "end_line": 163,
        "content": _BODY,
    },
]
