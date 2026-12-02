"""Direct-OPD baseline -- the teacher's RL policy shift on the student's top-16.

Port of Feng, Gao, Chi, Wu, Zhang, Jiang, He, Ma, Zhang & Zhou, *Weak-to-Strong
Generalization via Direct On-Policy Distillation*, arXiv:2607.05394, official
code BytedTsinghua-SIA/Direct-OPD @5205aba17c (patched verl), and its launch
script:

    algorithm.adv_estimator=token_reward_direct   advantages = the dense reward
    rollout.reward_mode=delta_opd, log_prob_top_k=16, top_k_strategy=only_stu,
    reward_weight_mode=student_p, teacher_temperature=1.0, rollout.temperature=1.0
    actor.use_kl_loss=True, kl_loss_type=low_var_kl, kl_loss_coef=2.5,
    adaptive_kl_loss_coef=True (reward key delta_opd/weighted_reward_mean,
    eps 0.01, min 0.5, max 2.5), loss_agg_mode=token-mean, optim.lr=1e-6

Reward (`dp_actor.py::_compute_delta_opd_rm_scores`): on the student's own 16
most likely next tokens S_t, with the student's rollout-time probabilities
renormalised over S_t and detached,

    A_t(v) = p_hat_t(v) * (log pi_T(v) - log pi_Tref(v)),   v in S_t.

Loss (`core_algos.py::compute_policy_loss_vanilla`, 3-D branch): dual-clip
PPO on each support token's ratio (clip 0.2, dual-clip c = 3), SUMMED over
S_t, plus the actor KL to the student initialisation at the sampled token
(`kl_penalty(..., "low_var_kl")`: k3 with the log-ratio clamped to [-20, 20]
and the value to [-10, 10]) times the adaptive coefficient, averaged as a token
mean (`loss_agg_mode=token-mean` -> RECIPE loss_type "bnpo").

Adaptive KL (`kl_controller.py::update_kl_loss_coef_from_reward`, called once
per training step before the actor update): coef *= 1 + eps if the batch mean
of A over every (valid token, support token) entry is > 0, coef *= 1 - eps if
< 0, clipped to [0.5, 2.5], starting at 2.5.  The batch mean is all-reduced
across ranks, as verl computes it on the whole batch.

Options: `SUPPORT_K`, `ANCHOR` and the `RECIPE` entries below are the reference
implementation's own settings (Table 3 / actor.yaml); the grad-norm clip of 1.0
is the fixed side's, as in the reference.

Differences from the reference: verl's FSDP actor keeps fp32 master weights and
runs one optimizer step on the whole rollout batch; here the optimizer step is
taken with gradient accumulation over micro-batches, and the token mean is
taken per micro-batch.  The rollout budget, the completion cap and the number
of optimizer steps are those of the fixed side here, not the reference's.

"""

_FILE = "opd2/src/open_r1/trainers/custom_token_signal.py"

_STAGE1 = """\
    # Direct-OPD (arXiv:2607.05394): the advantage lives on the student's top-16
    # support and is formed in stage 2; here only the adaptive KL coefficient is
    # updated from this batch's mean student-weighted teacher shift.
    sup = support["student"]
    w = torch.softmax(sup["student_lp"], dim=-1)
    rm = w * (sup["teacher_lp"] - sup["reference_lp"])          # [B, T, 16]
    m = completion_mask.unsqueeze(-1).expand_as(rm).float()
    tot = torch.stack([(rm * m).sum(), m.sum()]).double()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(tot)
    mean = float(tot[0] / tot[1].clamp(min=1.0))
    c = _KL["coef"]
    c = c * (1 + _KL["eps"]) if mean > 0 else (c * (1 - _KL["eps"]) if mean < 0 else c)
    _KL["coef"] = max(_KL["min"], min(_KL["max"], c))
    coef = torch.full(completion_mask.shape + (1,), _KL["coef"], device=student_lp.device)
    return torch.zeros_like(student_lp), {"kl_coef": coef}
"""

_STAGE2 = """\
    # Direct-OPD loss: dual-clip PPO on every student top-16 token, advantage
    # p_hat(v) * (T(v) - R(v)) with p_hat the rollout-time student distribution
    # renormalised over the support, summed over the support; plus the k3 KL to
    # the student initialisation at the sampled token, adaptive coefficient.
    sup = support["student"]
    w = torch.softmax(sup["student_lp"], dim=-1)
    adv = (w * (sup["teacher_lp"] - sup["reference_lp"])).detach()
    ratio = torch.exp(torch.clamp(sup["student_logp"] - sup["student_lp"], -20.0, 20.0))
    pg1 = -adv * ratio
    pg2 = -adv * torch.clamp(ratio, 0.8, 1.2)
    clip1 = torch.maximum(pg1, pg2)
    clip2 = torch.minimum(-adv * 3.0, clip1)
    pg = torch.where(adv < 0, clip2, clip1).sum(dim=-1)
    kl = torch.clamp(rollout["anchor_lp"] - student_logp, -20.0, 20.0)
    kl = torch.clamp(torch.exp(kl) - kl - 1, -10.0, 10.0)
    return pg + extras["kl_coef"][..., 0] * kl
"""

_OPTIONS = """\
SUPPORT_K = 16
# The reference implementation's own options (see the file header): the RECIPE
# entries below, the token-mean loss aggregation ("bnpo") and the frozen
# initial student as the KL anchor.
RECIPE = {"learning_rate": 1e-6, "lr_scheduler_type": "constant", "warmup_ratio": 0.0,
          "weight_decay": 0.01, "temperature": 1.0, "top_p": 1.0, "loss_type": "bnpo"}
ANCHOR = True
# adaptive KL controller state (kl_controller.py), updated once per batch
_KL = {"coef": 2.5, "eps": 0.01, "min": 0.5, "max": 2.5}
"""

# bottom-to-top, so earlier ops do not shift later line numbers
OPS = [
    {"op": "replace", "file": _FILE, "start_line": 159, "end_line": 163, "content": _STAGE1},
    {"op": "replace", "file": _FILE, "start_line": 111, "end_line": 111, "content": _STAGE2},
    {"op": "replace", "file": _FILE, "start_line": 66, "end_line": 68, "content": _OPTIONS},
]
