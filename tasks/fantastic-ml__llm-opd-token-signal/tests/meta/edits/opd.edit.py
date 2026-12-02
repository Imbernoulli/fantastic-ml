"""OPD baseline -- plain on-policy distillation.

Port of `OPDTrainer._compute_opd_rewards` in naver-ai/opd2 @2dac53fb
(`src/open_r1/trainers/opd_trainer.py:887`), which is the paper's own OPD
reference arm (Heo, Hwang, Yun & Han, *On-Policy Delta Distillation*,
arXiv:2607.15161, Tables 2-3, column "OPD"):

    per_token_signal = eval_gt - base_gt - opd_rewards_bias

`eval_gt` is the teacher's log-prob of the sampled token and `base_gt` is the
student's, i.e. T - S here.  `opd_rewards_bias` defaults to 0.0
(`configs.py:223`) in the reference implementation, so the signal is plain
T - S.

DEVIATION FROM THE DOCSTRING, NOT FROM THE CODE: `OPDTrainer`'s own class
docstring and the `opd_teacher` help text both describe the signal as
`(eval_gt - base_gt) - E_base[eval_logp - base_logp]`, i.e. T - S + KL(S||T).
The released implementation does not compute that expectation; it subtracts the
CONSTANT `opd_rewards_bias`, whose default is zero.  This port follows the
code, preserving the released implementation's behavior.
"""

_FILE = "opd2/src/open_r1/trainers/custom_token_signal.py"

_BODY = """\
    # OPD (Heo et al. 2026, arXiv:2607.15161, Table 2 column "OPD";
    # opd_trainer.py:887).  Per-token teacher-minus-student log-prob diff at the
    # student's own sampled token, with no constant offset (the reference
    # implementation's opd_rewards_bias is 0.0).
    return teacher_lp - student_lp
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
