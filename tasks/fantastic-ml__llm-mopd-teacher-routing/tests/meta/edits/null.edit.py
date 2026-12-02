"""NULL control: the route returns a zero advantage.

The fixed pipeline and optimizer still supply the remaining training inputs.
"""
_FILE = "mopd-router/mopd_trl/custom_routing.py"

_BODY = """\
SUPPORT_K = 0
SUPPORTS = ("student",)
STAGE2_SUPPORT = False
ANCHOR = False
RECIPE = {}


def route(batch, state):
    # NULL: no teacher information; zero advantage.
    return torch.zeros_like(batch.student_lp)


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
