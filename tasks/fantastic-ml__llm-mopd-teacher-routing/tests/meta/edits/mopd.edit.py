"""Standard MOPD -- domain-label hard routing (the shipped starter).

MOPD (Ma et al., arXiv:2606.30406) as implemented by MOPD-Router (Xu et al.,
arXiv:2609.30837; TURLEing/MOPD-Router
`verl/verl/workers/actor/dp_actor.py:370-410` `_domain_route_teacher_signal`,
used at `:1110-1146` with lambda_vals = 1.0): every token of a rollout is
supervised by the teacher of its prompt's domain,

    A_t = log p_{T_d(x)}(y_t | h_t) - log pi_old(y_t | h_t),

under the PPO clipped surrogate (eps 0.2), no KL term.
"""

_FILE = "mopd-router/mopd_trl/custom_routing.py"

_BODY = """\
SUPPORT_K = 0
SUPPORTS = ("student",)
STAGE2_SUPPORT = False
ANCHOR = False
RECIPE = {}


def route(batch, state):
    # Standard MOPD: the prompt's domain teacher supplies every token's signal.
    T = batch.teacher_lp.shape[-1]
    idx = batch.domain_teacher.view(1, -1, 1).expand(1, -1, T)
    teacher = batch.teacher_lp.gather(0, idx).squeeze(0)
    return (teacher - batch.student_lp) * batch.mask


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
