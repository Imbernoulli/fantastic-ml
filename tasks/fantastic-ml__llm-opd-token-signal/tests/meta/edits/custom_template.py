"""Per-token training objective for on-policy distillation (EDITABLE).

The fixed pipeline samples rollouts from the student, runs three frozen-weight
forward passes over each rollout (student, teacher, reference), and then trains
the student on the per-token loss this module defines.  You write two stages:

  Stage 1  compute_per_token_signal   once per generation batch, no gradient.
           Sees every rollout of the batch at once, so it can take reductions
           across tokens and across rollouts.  Returns the dense per-token
           signal ([B, T]); optionally also a dict of extra per-token tensors
           that are carried, row by row, to stage 2.
  Stage 2  compute_token_loss         once per micro-batch, WITH gradient.
           Gets the student's current log-probabilities as differentiable
           tensors (at the sampled token, and over the top-K supports when
           SUPPORT_K > 0) and returns the per-token LOSS ([b, T]).  The fixed
           side masks it and averages it exactly like the policy-gradient loss
           (by default the per-rollout token mean, then the mean over rollouts;
           RECIPE "loss_type"), backpropagates it and takes the optimizer step.

The default stage 2 is `pg_loss(advantage)`: the policy-gradient loss on the
stage-1 signal, so an advantage-style method only writes stage 1, while a
direct-loss method (e.g. a divergence over a top-K support) writes stage 2.

Symbols (all log-probabilities at the rollout temperature -- RECIPE
"temperature", default 0.7 -- normalised over the full vocabulary; the
teacher and the reference score the student's rollout in the same prompt
context the student generated it from):

    S(t)   = log p_student(y_t | prompt, y_<t)     the student's own rollout
    T(t)   = log p_teacher(y_t | prompt, y_<t)     frozen post-trained teacher
    R(t)   = log p_reference(y_t | prompt, y_<t)   frozen model the teacher was tuned FROM

    E[S](t) = sum_v p_student(v) * log p_student(v)     (student's top-1024 columns)
    E[T](t) = sum_v p_student(v) * log p_teacher(v)
    E[R](t) = sum_v p_student(v) * log p_reference(v)

Supports (only when SUPPORT_K = k > 0).  For each position and each of the
three models, the ids of that model's own k most likely next tokens, plus all
three models' log-probabilities at those ids:

    support[name] = {"ids": [.., k] int64, "student_lp", "teacher_lp", "reference_lp": [.., k] float32}
    name in ("student", "teacher", "reference")

Stage 2 additionally gets support[name]["student_logp"]: the CURRENT student's
log-probabilities at those ids, with gradient.

What is fixed and NOT reachable from here: the rollout budget (rollouts per
step, completion cap, step count, prompts), the three forward passes, the student, the teacher and the
reference, the masking of padding and of degenerate rollouts, the constant the
stage-1 signal is multiplied by to form `advantage`, the optimizer (AdamW; its
learning rate, schedule and weight decay are RECIPE options), the checkpoint
that is saved.

"""
import torch

# ---------------------------------------------------------------------------
# Start-up options, read once by the fixed trainer and validated there.
#   SUPPORT_K  int, 0..256.  0 = no supports are computed or carried.
#   RECIPE     optional overrides of the training recipe (keys and bounds are
#              in the task description); {} keeps the task's default recipe.
#   ANCHOR     bool.  True = the fixed side keeps a frozen copy of the INITIAL
#              student and hands its log-probability of each sampled token to
#              stage 2 as rollout["anchor_lp"] (costs one more forward pass).
# ---------------------------------------------------------------------------
SUPPORT_K = 0
RECIPE = {}
ANCHOR = False


def compute_token_loss(
    advantage: torch.Tensor,
    student_logp: torch.Tensor,
    pg_loss,
    extras: dict,
    rollout: dict,
    support,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    step: int,
    total_steps: int,
) -> torch.Tensor:
    """Stage 2: the per-token loss for one micro-batch of b rollouts.

    Args:
        advantage:       [b, T] float32, constant.  The stage-1 signal times the
                         fixed constant, zero at masked positions.
        student_logp:    [b, T] float, WITH gradient: the current student's
                         log-probability of the sampled token.
        pg_loss:         callable(adv [b, T]) -> [b, T]: the fixed PPO-clipped
                         policy-gradient surrogate on `student_logp`.  Its
                         gradient is -adv * d student_logp.
        extras:          dict of the extra per-token tensors stage 1 returned
                         (empty if none), rows aligned with this micro-batch.
        rollout:         dict of the six stage-1 [b, T] inputs at rollout time
                         ("student_lp", "teacher_lp", "teacher_base_lp",
                         "mean_student_lp", "mean_teacher_lp",
                         "mean_teacher_base_lp"), constant; with ANCHOR = True
                         also "anchor_lp": the frozen initial student's
                         log-probability of the sampled token, constant.
        support:         None, or the supports described above with
                         "student_logp" ([b, T, k], WITH gradient) added.
        completion_ids:  [b, T] int64 sampled token ids.
        completion_mask: [b, T] bool, True on tokens that are trained on.
        step, total_steps: 0-based optimizer step and the run's total.

    Returns:
        [b, T] float tensor: the loss at each token (lower is better for the
        student).  Masked positions are ignored; non-finite entries are zeroed.
    """
    return pg_loss(advantage)


def compute_per_token_signal(
    student_lp: torch.Tensor,
    teacher_lp: torch.Tensor,
    teacher_base_lp: torch.Tensor,
    mean_student_lp: torch.Tensor,
    mean_teacher_lp: torch.Tensor,
    mean_teacher_base_lp: torch.Tensor,
    completion_mask: torch.Tensor,
    solutions: list,
    step: int,
    total_steps: int,
    completion_ids: torch.Tensor = None,
    completion_texts: list = None,
    tokenizer=None,
    support=None,
):
    """Stage 1: the dense per-token signal for one generation batch.

    Args:
        student_lp:           [B, T] float32, S(t).
        teacher_lp:           [B, T] float32, T(t).
        teacher_base_lp:      [B, T] float32, R(t).
        mean_student_lp:      [B, T] float32, E[S](t).
        mean_teacher_lp:      [B, T] float32, E[T](t).
        mean_teacher_base_lp: [B, T] float32, E[R](t).
        completion_mask:      [B, T] bool. True on real sampled tokens; False on
                              padding and on every position of a rollout the
                              harness has already rejected.  Respect it in any
                              reduction across tokens or rollouts.
        solutions:            list[str] of length B, the training set's own
                              reference answer for each prompt.
        step:                 optimizer step index, 0-based.
        total_steps:          total optimizer steps in this run.
        completion_ids:       [B, T] int64 sampled token ids (0 at padding).
        completion_texts:     list[str] of length B, each rollout decoded with
                              its special tokens.
        tokenizer:            the student's tokenizer (shared by all three models).
        support:              None, or the supports described above ([B, T, k]).

    Returns:
        [B, T] float tensor (larger means "make this token more likely"), or a
        tuple (signal, extras) where extras is a dict of str -> tensor whose
        first two dims are [B, T] (rule: at most 64 values per token in total;
        a breach is flagged for review). Non-finite signal entries are zeroed.
    """
    # Starter: the raw delta between the teacher's and the reference's
    # log-probabilities of the sampled token, used as the signal as it is,
    # with no correction and no gating.
    delta = teacher_lp - teacher_base_lp
    return delta
