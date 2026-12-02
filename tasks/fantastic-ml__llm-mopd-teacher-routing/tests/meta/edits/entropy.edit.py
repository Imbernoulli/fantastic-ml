"""Entropy router -- route each token to the most confident teacher (soft).

MOPD-Router's "Router w/ Entropy" baseline (arXiv:2609.30837 Eq. 5;
TURLEing/MOPD-Router `dp_actor.py:49-114`, aggregation="entropy",
ENTROPY_ROUTER_TEMPERATURE = 0.1, calibration off): with H_i the full-vocabulary
predictive entropy of teacher i at the position,

    w_i = softmax_i(-H_i / 0.1),   A_t = sum_i w_i log p_i(y_t) - log pi_old(y_t).
"""

_FILE = "mopd-router/mopd_trl/custom_routing.py"

_BODY = """\
SUPPORT_K = 0
SUPPORTS = ("student",)
STAGE2_SUPPORT = False
ANCHOR = False
RECIPE = {}


def route(batch, state):
    # Entropy router (dp_actor.py:110-113): softmax over -entropy / tau, tau = 0.1.
    w = torch.softmax(-batch.teacher_entropy.float() / 0.1, dim=0)          # [M, B, T]
    routed = (w * batch.teacher_lp).sum(dim=0)
    return (routed - batch.student_lp) * batch.mask


def token_loss(ctx):
    return ctx.pg_loss(ctx.advantage)
"""

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 55,
        "end_line": 72,
        "content": _BODY,
    },
]
