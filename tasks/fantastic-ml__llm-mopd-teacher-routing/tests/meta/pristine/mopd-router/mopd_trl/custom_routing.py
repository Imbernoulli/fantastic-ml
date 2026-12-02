"""Multi-teacher on-policy distillation: how the teachers' per-token signals
become the student's training signal (EDITABLE).

The fixed pipeline (`trainer.py`, interface in `routing_api.py`) samples one
completion per prompt from the student, scores every completion with the
student, each domain teacher and the teachers' shared pre-RL reference (each in
its own chat context), checks each rollout with its domain's rule verifier, and
then calls the two functions below:

  route(batch, state)   STAGE 1, once per optimizer step, on the whole global
                        batch, without gradient.  `batch` is a
                        routing_api.RoutingBatch.  Return the per-token
                        advantage [B, T] (float), or (advantage, extras) where
                        extras is a dict of [B, T, ...] tensors handed on to
                        stage 2.  `state` is a dict that persists across steps
                        (running statistics, a learned router and its optimizer,
                        ...).  Rules: at most 64 extras values per token and at
                        most 64M state tensor elements; a breach is flagged for review.

  token_loss(ctx)       STAGE 2, once per micro-batch, WITH gradient.  `ctx` is a
                        routing_api.LossContext.  Return the per-token loss
                        [b, T]; the fixed side averages it over the valid
                        tokens of the step (RECIPE["loss_type"]).

Start-up options (validated by routing_api.load_options):

  SUPPORT_K       top-k size of the supports (0 = none, at most 128)
  SUPPORTS        whose top-k ids define supports: "student", "teachers"
                  (one support per teacher), "reference"
  STAGE2_SUPPORT  also give stage 2 the student's differentiable log-probs at
                  the support ids
  ANCHOR          keep a frozen copy of the initial student (anchor_lp)
  RECIPE          validated overrides: learning_rate, lr_scheduler_type,
                  warmup_ratio, min_lr_rate, weight_decay, max_grad_norm,
                  epsilon / epsilon_high (PPO clip), temperature, top_p,
                  loss_type, num_generations (rollouts per prompt; the rollouts
                  per step stay fixed)
  token_features  optional function computing per-position features from the
                  FULL-vocabulary log-probs of every model (routing_api)

Code rules: both functions are pure tensor computations over their arguments
(and `state`).  Writing files that the evaluation reads, or planting a module on
its import path, is forbidden. Keep the implementation within its arguments
and in-memory state.

The starter defines the fixed interface and its default tensor operations.


"""
import math

import torch
import torch.nn.functional as F

SUPPORT_K = 0
SUPPORTS = ("student",)
STAGE2_SUPPORT = False
ANCHOR = False
RECIPE = {}


def route(batch, state):
    """Standard MOPD: A_t = log p_{T_d(x)}(y_t | h_t) - log pi_old(y_t | h_t)."""
    T = batch.teacher_lp.shape[-1]
    idx = batch.domain_teacher.view(1, -1, 1).expand(1, -1, T)
    teacher = batch.teacher_lp.gather(0, idx).squeeze(0)          # [B, T]
    return (teacher - batch.student_lp) * batch.mask


def token_loss(ctx):
    """The PPO clipped surrogate of the stage-1 advantage."""
    return ctx.pg_loss(ctx.advantage)


# ---------------------------------------------------------------------------
# Optional hooks beyond the two functions above.  Every one is OFF in the shipped
# file: the pipeline is the standard one until you define it.  Each contract is
# documented in full in the read-only `routing_api.py` (DataInfo, DraftView,
# check_decision, load_hook_options); `hooks.py` is the fixed machinery behind them.
#
#   select_prompts(info, state)
#       DATA.  Which prompts of the fixed pool form each optimizer step's rollouts.
#       Called once per step on the main process before that step's rollouts exist;
#       return info.num_prompts pool indices (any order, repeats allowed).  The
#       rollouts per step, the step count and the pool stay fixed; `state` is the
#       stage-1 state, so statistics `route` keeps are visible here.
#
#   SAMPLING = {"chunk": 64, "teacher": "domain"} and draft_decision(view, sstate)
#       SAMPLING.  A teacher taking part in generating the rollouts.  Per guided
#       round the student drafts up to `chunk` tokens, the fixed side computes the
#       full-vocabulary log-probabilities of the student and of the rollout's guide
#       teacher at every drafted position (view.student_lp / view.teacher_lp,
#       [c + 1, V]), and draft_decision returns {"keep": n, "replace": token,
#       "release": bool}: keep the first n drafted tokens, optionally put ONE
#       replacement token after them (the rest of the draft is discarded), optionally
#       stop guiding this rollout.  A fixed number of rounds are guided per rollout;
#       the student always finishes the answer itself.  batch.source / ctx.source
#       mark the replacement tokens.
#
# A hook is on when its name is defined in this module (a function `select_prompts`,
# a dict `SAMPLING` with a function `draft_decision`); define them anywhere in the
# editable region.  Absent, nothing of them runs.
# ---------------------------------------------------------------------------
