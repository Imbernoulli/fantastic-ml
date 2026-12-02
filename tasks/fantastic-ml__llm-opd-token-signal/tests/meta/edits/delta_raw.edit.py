"""delta_raw baseline -- the raw teacher-minus-reference log-probability.

The signal is T - R at the student's own sampled token: the teacher's
log-probability minus the reference's.  There is no centring, no gating and no
(S - R) term, and no student log-probability enters the signal.  The values
come straight from the arguments `teacher_lp` and `teacher_base_lp` of
`compute_per_token_signal`; stage 2 is the default `pg_loss(advantage)`.

The body is exactly the starter body (`custom_template.py`), so this baseline
writes into the lines the starter occupies and adds no other code.

Reference: the delta term of OPD2 (Heo et al. 2026, arXiv:2607.15161), i.e.
`opd2_trainer.py`'s `eval_gt - base_gt` before centering and gating.




"""

_FILE = "opd2/src/open_r1/trainers/custom_token_signal.py"

_BODY = """\
    # delta_raw: the delta T - R (teacher minus reference) at the student's
    # sampled token, with no centering, no gating and no (S - R) term.  This
    # is the starter body.
    return teacher_lp - teacher_base_lp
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
