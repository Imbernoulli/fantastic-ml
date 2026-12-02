"""SEC -- Self-Evolving Curriculum: a learned bandit over the domains picks each step's prompts.

Data axis.  Standard MOPD (domain-label routing, the shipped starter) on prompts whose domain mix is
learned online: every domain is an arm of a non-stationary multi-armed bandit, the arm's value Q is an
exponential moving average of the mean absolute advantage the arm's rollouts produced (a proxy for
the gradient norm, hence for how much the model can still learn from that domain), and each step's
prompts are drawn from the arms by a Boltzmann (softmax) policy over Q.

Chen et al., *Self-Evolving Curriculum for LLM Reasoning*, arXiv:2505.14970 (Mila / ServiceNow);
code ServiceNow/sec @12729ee389 (`verl/verl/utils/auto_curriculum/priority.py`, `dataloader.py`).
Algorithm 1 (Section 2.3): Q_0(c) = 0; every step, for each of the B prompt slots draw a category
c ~ softmax(Q_t / tau) and take a problem of c uniformly; after the policy update compute for each
category the mean over its rollouts of the token-mean absolute advantage, r_t(c) (Eq. 3, Section 2.2),
and update Q_{t+1}(c) = alpha r_t(c) + (1 - alpha) Q_t(c) (Eq. 1, TD(0) = an EMA).  Constants:
Appendix C, Table S2 (alpha 0.5 and tau 1.0 for the Qwen2.5-3B puzzle runs, alpha 0.2 for 3B mathematics,
tau 0.2-0.4 for most 7B runs and for the nine-arm multi-task run of Section 3.3).  Released code details followed here: the arm draws of a batch are
independent, the problems inside an arm are taken without replacement from a shuffled list, and an arm
absent from the batch gets reward 0 (its Q decays by 1 - alpha).

Deviations from the paper: (1) the advantage is the MOPD signal itself, the token log-ratio
log p_teacher - log pi_old of the prompt's domain teacher (the paper's is a GRPO group-normalised
advantage; the released code also has an `unnormalized_adv` objective, which this matches); (2) the
categories are the three domains (the paper's categories are difficulty levels or problem types, and
names a mixture of domains such as mathematics, coding and planning as a valid case; this pool has no
difficulty labels); (3) alpha 0.5 / tau 1.0 are the paper's 3B puzzle values used for a three-arm bandit,
the paper tunes both per task (alpha 0.2-0.5, tau 0.2-1.0); (4) 120 steps of 64 prompts instead of the paper's 120-240 steps
of 256 prompts x 8 rollouts.
"""

_FILE = "mopd-router/mopd_trl/custom_routing.py"

_BODY = """\
SUPPORT_K = 0
SUPPORTS = ("student",)
STAGE2_SUPPORT = False
ANCHOR = False
RECIPE = {}

import random

# SEC constants (arXiv:2505.14970, Appendix C, Table S2: alpha 0.5, tau 1.0)
_ALPHA, _TAU = 0.5, 1.0
_SEED = 42


def select_prompts(info, state):
    # Algorithm 1, lines 3-8: each prompt slot draws an arm c ~ softmax(Q / tau), then the arm's next unseen problem
    names = list(info.domain_names)
    q = state.setdefault("sec_q", {d: 0.0 for d in names})          # Q_0(c) = 0
    sec = state.get("sec_pools")
    if sec is None:
        pools = {}
        for i, d in enumerate(sorted(names)):
            pool = [p for p, x in enumerate(info.pool.domain) if x == d]
            random.Random(_SEED + i * 1009).shuffle(pool)
            pools[d] = pool
        sec = state["sec_pools"] = {"pools": pools, "off": {d: 0 for d in pools}, "rng": random.Random(_SEED)}
    z = [math.exp(q[d] / _TAU) for d in names]
    probs = [x / sum(z) for x in z]
    picks = []
    for _ in range(info.num_prompts):
        c = names[sec["rng"].choices(range(len(names)), weights=probs)[0]]
        pool = sec["pools"][c]
        picks.append(pool[sec["off"][c] % len(pool)])
        sec["off"][c] += 1
    return picks


def route(batch, state):
    # Standard MOPD signal; its mean absolute value per domain is the bandit's reward (Eq. 3, Algorithm 1 lines 11-15).
    T = batch.teacher_lp.shape[-1]
    idx = batch.domain_teacher.view(1, -1, 1).expand(1, -1, T)
    teacher = batch.teacher_lp.gather(0, idx).squeeze(0)
    adv = (teacher - batch.student_lp) * batch.mask
    per_row = adv.abs().sum(-1) / batch.mask.sum(-1).clamp_min(1)           # token mean of |A| per rollout
    q = state.setdefault("sec_q", {d: 0.0 for d in batch.domain_names})
    for k, d in enumerate(batch.domain_names):
        sel = batch.domain_id == k
        r = float(per_row[sel].mean()) if bool(sel.any()) else 0.0           # an arm absent from the batch gets reward 0
        q[d] = _ALPHA * r + (1.0 - _ALPHA) * q[d]
    return adv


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
