"""Mean aggregation -- every teacher, equal weight, no labels.

MOPD-Router's "Mean Aggregation" baseline:



    A_t = (1/M) sum_i log p_i(y_t | h_t) - log pi_old(y_t | h_t).

This is the "uniform average of the teachers" control.
"""

_FILE = "mopd-router/mopd_trl/custom_routing.py"

_BODY = """\
SUPPORT_K = 0
SUPPORTS = ("student",)
STAGE2_SUPPORT = False
ANCHOR = False
RECIPE = {}


def route(batch, state):
    # Mean aggregation: w_{i,t} = 1 / M for every teacher and token.
    return (batch.teacher_lp.mean(dim=0) - batch.student_lp) * batch.mask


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
