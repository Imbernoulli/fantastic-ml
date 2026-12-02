"""Interpolated Policy Distillation: rollouts drawn from a student-teacher interpolation.

Sampling axis.  The rollout policy is no longer the student: every token is drawn from
m_gamma = (1 - gamma) pi_student + gamma pi_teacher (Eq. 1), a controllable point between on-policy
(gamma = 0) and teacher (gamma = 1) rollouts.  It is sampled exactly and cheaply by speculative
sampling with the student as the draft model and m_gamma as the target, and the supervision follows
the source of each token: accepted student proposals get the on-policy objective, teacher-guided
corrections get a likelihood loss.

Shi et al., *Interpolated Policy Distillation: A Controllable Continuum Between Off-Policy and
On-Policy Distillation*, arXiv:2609.37170v1 (Sep 2026; no code released).
Section 3.2 (Eq. 3-6): the student drafts a block, the teacher scores it in one forward, a drafted token
v is accepted with probability a(v) = min(1, m_gamma(v) / p(v)) = min(1, 1 - gamma + gamma q(v) / p(v))
(independent draws per position); the longest accepted prefix is kept and, at the first rejection, the
rejected token is replaced by a draw from the residual r(v) = [m_gamma(v) - p(v)]_+ / sum_u [m_gamma(u) - p(u)]_+
= [q(v) - p(v)]_+ / TV(p, q) (gamma cancels), the rest of the draft is discarded and drafting resumes
from the corrected prefix; every emitted token is an exact draw from m_gamma (Appendix A.1), a
token is a correction with probability gamma TV(p, q) (Eq. 5).
Section 3.3 (Eq. 7-10): accepted proposals (z = 1) are supervised by the clipped surrogate of the
k1 reverse-KL advantage, A = log pi_T(y_t | s_t) - log pi_old(y_t | s_t) (Eq. 7-8); corrections
(z = 0) by direct likelihood, -log pi_theta(y_t | s_t) (Eq. 9); the objective is the mean of the two over
the rollout's generated positions (Eq. 10).  Constants: gamma = 0.1 (Section 4.3;
Table 5 for the 0.6B / 1.7B students).

Deviations: (1) the harness guides at most 8 rounds of a rollout (a fixed budget), so only that first
part of each answer is drawn from m_gamma; after it the student finishes alone and those tokens are
accepted-style (z = 1) student samples, where the paper interpolates the whole response; (2) the paper's
teacher is one model, here it is the prompt's domain teacher (the rollout's guide teacher, scoring in its own
chat context, and the teacher of the signal); (3) the block is 64 drafted tokens (the paper's block length is not
given in the text; acceptance depends only on (prefix, token), so the block length changes the cost, not the
distribution); (4) after a fully accepted block the paper resumes drafting, no bonus token is drawn; (5) p in
the acceptance rule is the training stack's forward of the student, the token was drawn from vLLM's, so the
exactness holds up to their bf16 difference; (6) the paper's per-rollout supervision is averaged over generated
positions as here (RECIPE loss_type grpo); the task recipe (lr 1e-6, T 1.0) is kept, the paper's Table 5 uses lr
5e-7, top-p 0.95 / top-k 20, 4 rollouts per prompt.
"""

_FILE = "mopd-router/mopd_trl/custom_routing.py"

_BODY = """\
SUPPORT_K = 0
SUPPORTS = ("student",)
STAGE2_SUPPORT = False
ANCHOR = False
RECIPE = {}

import random

SAMPLING = {"chunk": 64, "teacher": "domain"}
_GAMMA = 0.1        # Section 4.3 / Table 5: m_gamma = (1 - gamma) pi_student + gamma pi_teacher
_SEED = 42


def draft_decision(view, sstate):
    # Section 3.2: speculative sampling from m_gamma with the student as the draft model.  A drafted token v is accepted
    # with probability min(1, 1 - gamma + gamma q(v) / p(v)); the first rejected one is replaced by a draw from the
    # residual [q - p]_+ / TV(p, q) and the rest of the draft is dropped (Eq. 3-4).
    c = view.draft.numel()
    ar = torch.arange(c, device=view.draft.device)
    ratio = torch.exp(torch.clamp(view.teacher_lp[ar, view.draft] - view.student_lp[ar, view.draft], max=30.0))
    accept = torch.clamp(1.0 - _GAMMA + _GAMMA * ratio, max=1.0)
    rng = random.Random("%d-%d-%d-%d" % (_SEED, view.step, view.row, view.round))
    u = torch.tensor([rng.random() for _ in range(c)], device=accept.device)       # independent draws
    rejected = (u > accept).nonzero()
    if rejected.numel() == 0:
        return {}
    j = int(rejected[0])
    resid = (view.teacher_lp[j].exp() - view.student_lp[j].exp()).clamp_min(0.0)
    probs = resid / resid.sum() if float(resid.sum()) > 0.0 else view.teacher_lp[j].exp()
    return {"keep": j, "replace": int(torch.multinomial(probs, 1))}


def route(batch, state):
    # Eq. 7: the k1 reverse-KL signal is the advantage of the accepted student proposals (z = 1); a correction
    # (batch.source == 1, z = 0) is trained by likelihood in stage 2 and carries no advantage.
    T = batch.teacher_lp.shape[-1]
    idx = batch.domain_teacher.view(1, -1, 1).expand(1, -1, T)
    teacher = batch.teacher_lp.gather(0, idx).squeeze(0)
    adv = (teacher - batch.student_lp) * batch.mask
    return adv * (batch.source == 0)


def token_loss(ctx):
    # Eq. 10: z_t * l_acc (Eq. 8, the clipped surrogate of the k1 advantage) + (1 - z_t) * l_rej (Eq. 9, -log pi(y_t | s_t))
    return torch.where(ctx.source == 1, -ctx.logp, ctx.pg_loss(ctx.advantage))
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
