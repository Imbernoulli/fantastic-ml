"""trustmopd_lr1e5_const: TrustMOPD at learning rate 1e-5 with a constant schedule (a training-recipe
variant of TrustMOPD, not a separately published method).

The routing rule, support, loss and every other line are edits/trustmopd.edit.py unchanged (its port
notes follow below).  Only two RECIPE values differ:

    trustmopd:              learning_rate 1e-6, lr_scheduler_type "constant_with_warmup" (warmup_ratio 0.03)
    trustmopd_lr1e5_const:  learning_rate 1e-5, lr_scheduler_type "constant"  (warmup_ratio then unused)

weight_decay 0.0 and loss_type "grpo" stay.

--- TrustMOPD port notes (edits/trustmopd.edit.py) ---
TrustMOPD ("Distill What You Trust") -- label-free per-token reliability weights.

Port of the `delta_norm_pow` arm of sunjie279/TrustMOPD- (Sun et al., *Distill
What You Trust: Reliability-Aware Multi-Teacher On-Policy Distillation*,
arXiv:2609.23697): `training/verl/verl/workers/actor/mt_opd.py`
(`compute_delta_norm`, `build_power_weights`, `select_routed_teacher_logprobs`,
`refresh_opd_advantage`), `trainer/ppo/core_algos.py` (the 3-D dual-clip PPO
loss, clip_ratio_c = 3) and its launcher's recipe (`mt_opd_launcher.sh`:
TOP_K = 128 student support, GAMMA = 7, lr 1e-6 constant after a 0.03 warm-up,
weight decay 0, loss_agg seq-mean-token-mean = `grpo`, temperature 1.0).

Over the student's top-128 next tokens (every model renormalised over them):

    d_i     = centre_K(log q_i - log q_ref)                 teacher i's RL displacement
    rho_i   = ||d_i||_2
    mu_i    = token mean of rho_i on the initial student's rollouts (calibration)
    w_i     = softmax_i(gamma * log(rho_i / mu_i))          per token, gamma = 7
    T_mix   = renorm_K(sum_i w_i log q_i)
    A_k     = -(log s_k - log T_mix,k) * s_k                s = the rollout student, renormalised
    loss    = sum_k dual-clip PPO(A_k, ratio_k)             ratio over full-vocab log pi(k)

One deviation, named: upstream measures mu_i in a separate calibration run of
the frozen initial student (8 steps, `calibrate_scales.sh`) and passes it
frozen; here it is measured on the first optimizer step's rollouts -- which
are the initial student's -- and frozen in `state` before that step's weights
are formed.  Upstream's own uncalibrated fallback (a warm-up with uniform
weights) is not used.
"""

_FILE = "mopd-router/mopd_trl/custom_routing.py"

_BODY = """\
SUPPORT_K = 128
SUPPORTS = ("student",)
STAGE2_SUPPORT = True
ANCHOR = False
RECIPE = {"learning_rate": 1e-5, "lr_scheduler_type": "constant", "warmup_ratio": 0.03,
          "weight_decay": 0.0, "loss_type": "grpo"}
GAMMA = 7.0


def _renorm(x):
    return x - torch.logsumexp(x, dim=-1, keepdim=True)


def _delta_norm(sup):
    # mt_opd.py:compute_delta_norm -- renormalise on K, centre on K, L2 norm
    ref = _renorm(sup.reference_lp.float())
    out = []
    for i in range(sup.teacher_lp.shape[0]):
        d = _renorm(sup.teacher_lp[i].float()) - ref
        d = d - d.mean(dim=-1, keepdim=True)
        out.append(torch.linalg.vector_norm(d, ord=2, dim=-1))
    dn = torch.stack(out, dim=-1)                                   # [B, T, M]
    return torch.nan_to_num(dn, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)


def route(batch, state):
    dn = _delta_norm(batch.support["student"])
    if "scale" not in state:
        # mu_i: token-weighted mean over the initial student's response tokens
        m = batch.mask
        state["scale"] = torch.stack([dn[..., i][m].float().mean() for i in range(dn.shape[-1])])
    r = (dn / state["scale"].clamp_min(1e-12).view(1, 1, -1)).clamp_min(1e-12)
    w = torch.softmax(GAMMA * torch.log(r), dim=-1)                 # build_power_weights
    return torch.zeros_like(batch.student_lp), {"w": w}


def token_loss(ctx):
    sup = ctx.support["student"]
    w = ctx.extras["w"]                                             # [b, T, M]
    t = torch.stack([sup.teacher_lp[i].float() for i in range(sup.teacher_lp.shape[0])], dim=0)
    t_mix = _renorm((w.permute(2, 0, 1).unsqueeze(-1) * t).sum(dim=0))   # select_routed_teacher_logprobs
    s_old = _renorm(sup.student_lp.float())
    adv = (-(s_old - t_mix) * torch.softmax(s_old, dim=-1)).detach()     # refresh_opd_advantage
    ratio = torch.exp((ctx.support_logp["student"] - sup.student_lp.float()).clamp(-20.0, 20.0))
    pg1 = -adv * ratio
    pg2 = -adv * torch.clamp(ratio, 1.0 - ctx.epsilon_low, 1.0 + ctx.epsilon_high)
    clip1 = torch.maximum(pg1, pg2)
    clip2 = torch.minimum(-adv * 3.0, clip1)
    return torch.where(adv < 0, clip2, clip1).sum(dim=-1)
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
