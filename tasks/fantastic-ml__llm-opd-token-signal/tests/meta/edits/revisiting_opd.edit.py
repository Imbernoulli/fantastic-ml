"""Revisiting-OPD baseline -- teacher top-K local support matching.

Port of the Teacher-TopK method of Fu, Huang, Jiang, Liu, Jiang, Zhu & Zhao,
*Revisiting On-Policy Distillation: Empirical Failure Modes and Simple Fixes*,
arXiv:2603.25562, official code hhh675597/revisiting_opd, its launch script
under `examples/opd/` ("Teacher-TopK"):

    algorithm.adv_estimator=placeholder   -> advantages are zero, no PG term
    actor.kl_loss_type=full_reverse, kl_topk_tokens=32, kl_topk_source=ref
    norm_to_one_for_kl=True, kl_use_tail_sampling=False, use_kl_iw=False,
    clip_log_ratio=False, opd_mask_special_tokens=False, kl_loss_coef=1
    rollout.top_p=0.9

The support S_t is the TEACHER's own top-32 next tokens at each position
(`ray_trainer_multitask.py:1459-1465`, `dp_actor.py:483`); the student's
logits are gathered at those ids with gradient (`dp_actor.py:1252-1262`); both
distributions are renormalised over S_t (log_softmax over the 32 gathered
values, `core_algos.py:1017-1019`) and the per-token loss is the reverse KL

    l_t = sum_{i in S_t} p_hat_i (log p_hat_i - log q_hat_i),
    p_hat = softmax_S(student),  q_hat = softmax_S(teacher)

averaged per rollout over its tokens and then over rollouts
(`loss_agg_mode=token-mean` on one-sequence micro-batches,
`dp_actor.py:1210,1371`) -- the fixed loss normalisation here.  The
log-probabilities handed in are full-vocabulary log-probs at the rollout
temperature; log_softmax over the support is shift-invariant, so it equals the
reference's softmax over the gathered logits at the rollout temperature (the
reference also uses its rollout temperature, 1.0 there).  The special-token
mask is off in this configuration, so it is off here.

No reference model is used: the signal is a function of the student's and the
teacher's log-probabilities only.

Options: `SUPPORT_K` and the `RECIPE` entries below are the reference
implementation's own settings (`actor.optim` in
verl/trainer/config/ppo_trainer.yaml:74-80; the grad-norm clip of 1.0 is the
fixed side's, as in the reference).

Differences from the reference: none in the method.  The trainer here applies
weight decay to every tensor except biases and norm weights (the Hugging Face
Trainer's grouping), while the reference's AdamW applies it to every tensor.
The rollout budget, the completion cap, the number of optimizer steps and the
prompt format are those of the fixed side here, not the reference's.

Equivalence: on random logits, the loss and its gradient match the official
`compute_memory_efficient_kl` with these flags under documented normalisation.



"""

_FILE = "opd2/src/open_r1/trainers/custom_token_signal.py"

_STAGE1 = """\
    # Revisiting-OPD: no advantage (adv_estimator=placeholder); the whole
    # objective is the support-matching loss in compute_token_loss.
    return torch.zeros_like(student_lp)
"""

_STAGE2 = """\
    # Revisiting-OPD teacher top-K local support matching (arXiv:2603.25562):
    # reverse KL(student || teacher) over the teacher's own top-32 tokens, both
    # distributions renormalised over that support.
    sup = support["teacher"]
    log_p = torch.log_softmax(sup["student_logp"], dim=-1)
    log_q = torch.log_softmax(sup["teacher_lp"], dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)
"""

_OPTIONS = """\
SUPPORT_K = 32
# The reference implementation's own options (launch script and optimizer
# configuration cited in the file header); the values are the RECIPE entries
# below.
RECIPE = {"learning_rate": 2e-6, "lr_scheduler_type": "constant", "warmup_ratio": 0.0,
          "weight_decay": 0.01, "temperature": 1.0, "top_p": 0.9}
"""

# bottom-to-top, so earlier ops do not shift later line numbers
OPS = [
    {"op": "replace", "file": _FILE, "start_line": 159, "end_line": 163, "content": _STAGE1},
    {"op": "replace", "file": _FILE, "start_line": 111, "end_line": 111, "content": _STAGE2},
    {"op": "replace", "file": _FILE, "start_line": 66, "end_line": 67, "content": _OPTIONS},
]
