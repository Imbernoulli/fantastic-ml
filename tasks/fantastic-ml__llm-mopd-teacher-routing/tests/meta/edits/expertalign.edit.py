"""ExpertAlign (cosine) -- MOPD-Router's token-level router (the paper's method).

Port of `_delta_route_teacher_signal(weighting="cosine")` in
TURLEing/MOPD-Router `verl/verl/workers/actor/dp_actor.py:117-263` (Xu et al.,
arXiv:2609.30837 Eqs. 8-11), with its run.sh defaults DELTA_ROUTER_TOPK = 16,
DELTA_ROUTER_ALIGNMENT_EPS = 1e-6 and eps = 1e-8. Over the student's top-16
support at each position (full-vocabulary log-probs,
`compute_log_prob(return_topk=True)` aligned to the student's ids):

    e_i = log p_i - log p_ref     (teacher i's post-training specialisation)
    d_i = log p_i - log pi_old    (teacher i's teaching direction)
    keep i  iff <e_i, d_i> > 1e-6 and both norms > 1e-8
    w_i = cos(e_i, d_i) / sum_{kept j} cos(e_j, d_j)        (0 where none kept)
    A_t = sum_i w_i (log p_i(y_t) - log pi_old(y_t))        (dp_actor.py:1004-1006, lambda 1.0)

The shared reference is Qwen3-4B, run.sh's TEACHER_BASE_MODEL default.
"""

_FILE = "mopd-router/mopd_trl/custom_routing.py"

_BODY = """\
SUPPORT_K = 16
SUPPORTS = ("student",)
STAGE2_SUPPORT = False
ANCHOR = False
RECIPE = {}


def route(batch, state):
    # ExpertAlign, cosine weighting (dp_actor.py:219-241).
    sup = batch.support["student"]
    s_lp = sup.student_lp.float()                       # [B, T, K]
    t_lp = sup.teacher_lp.float()                       # [M, B, T, K]
    b_lp = sup.reference_lp.float()                     # [B, T, K]
    eps, align_eps = 1e-8, 1e-6
    spec = t_lp - b_lp.unsqueeze(0)
    teach = t_lp - s_lp.unsqueeze(0)
    spec_norm = spec.square().sum(-1).clamp_min(0).sqrt()
    teach_norm = teach.square().sum(-1).clamp_min(0).sqrt()
    inner = (spec * teach).sum(-1)
    valid = (inner > align_eps) & (spec_norm > eps) & (teach_norm > eps)
    cosine = inner / (spec_norm * teach_norm).clamp_min(eps)
    cosine = torch.where(valid, cosine, torch.zeros_like(cosine))
    w = cosine / cosine.sum(dim=0, keepdim=True).clamp_min(eps)          # [M, B, T]
    adv = (w * (batch.teacher_lp - batch.student_lp.unsqueeze(0))).sum(dim=0)
    return adv * batch.mask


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
