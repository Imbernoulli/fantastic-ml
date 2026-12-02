"""Single-teacher control -- every prompt, every token, one teacher.

The single-teacher control of the MOPD literature (DN-MOPD's "Single-teacher OPD"
rows, LiXin97/DN-MOPD recipes `single_{math,code,if}`: the label map sends every
domain to one teacher; TrustMOPD's "Single teacher (math / code / IF)" rows):
plain on-policy distillation from ONE teacher on the whole multi-domain prompt pool,

    A_t = log p_{T*}(y_t | h_t) - log pi_old(y_t | h_t).

T* is the fixed instruction-following teacher used for this control.




"""

_FILE = "mopd-router/mopd_trl/custom_routing.py"

_BODY = """\
SUPPORT_K = 0
SUPPORTS = ("student",)
STAGE2_SUPPORT = False
ANCHOR = False
RECIPE = {}
TEACHER = "if"


def route(batch, state):
    # One fixed teacher for every prompt and token.
    m = batch.teacher_names.index(TEACHER)
    return (batch.teacher_lp[m] - batch.student_lp) * batch.mask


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
