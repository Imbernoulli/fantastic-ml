"""Fixed interface of the multi-teacher on-policy distillation task (READ-ONLY).

Part of the fixed harness.  The editable module is
`mopd_trl/custom_routing.py`; this file defines what it receives and what it
must return, and validates its start-up options.  Nothing here is editable.

The pipeline (mopd_trl/trainer.py) runs, once per optimizer step:

  1. rollout       the student samples one completion per prompt with vLLM
                   (its own chat template, the setting's ONE chat mode);
  2. scoring       the student, every domain teacher and the shared pre-RL
                   reference score every completion in their OWN chat context
                   (same tokens; see `context` in the setting check), giving
                   per-token log-probabilities, full-vocabulary entropies and
                   top-k supports;
  3. verification  each rollout is checked by its domain's rule verifier
                   (math answer, code unit tests, instruction constraints);
  4. STAGE 1       `route(batch, state)` -- the editable rule -- turns all of
                   that into one per-token advantage (and optional extras),
                   once per step, on the WHOLE global batch, without gradient;
  5. STAGE 2       `token_loss(ctx)` -- editable -- turns the advantage into a
                   per-token loss, once per micro-batch, WITH gradient through
                   the student's log-probabilities;
  6. update        the fixed side averages the per-token loss (loss_type) and
                   takes one optimizer step.

Everything else -- models, prompts, rollout budget, step budget, optimizer
family, evaluation -- is fixed.

Optional hooks (all absent in the shipped file; see "Optional hooks" at the end of
this module for their exact contracts, `load_hook_options` for what is validated, and
`mopd_trl/hooks.py` for the trusted machinery behind them):

  select_prompts(info, state)   DATA: which prompts of the fixed pool form each step's rollouts
  SAMPLING / draft_decision     SAMPLING: the teacher taking part in generating the rollouts
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

SUPPORT_K_MAX = 128
SUPPORT_SOURCES = ("student", "teachers", "reference")
EXTRAS_MAX_PER_TOKEN = 64
FEATURES_MAX_PER_TOKEN = 64
STATE_MAX_ELEMENTS = 64_000_000

RECIPE_SCHEDULES = ("constant", "constant_with_warmup", "cosine", "cosine_with_min_lr", "linear")
# How the fixed side averages the per-token loss returned by stage 2:
#   dapo     sum over every valid token of the step / number of valid tokens
#            of the step (verl's "token-mean"; MOPD-Router's)
#   grpo     each rollout's token mean, then the mean over rollouts (verl's
#            "seq-mean-token-mean"; the task's default recipe)
#   bnpo     the token mean of the micro-batch
#   dr_grpo  the token sum / (rollouts x the completion cap)
RECIPE_LOSS_TYPES = ("dapo", "grpo", "bnpo", "dr_grpo")
# Rollouts per prompt.  The number of ROLLOUTS per step is fixed by the
# setting; a method may trade prompts for rollouts per prompt (prompts per step
# = rollouts per step / num_generations).
RECIPE_NUM_GENERATIONS = (1, 2, 4, 8)
# learning_rate: any positive finite number (checked in load_options).
RECIPE_BOUNDS = {                     # key: (low, high), inclusive
    "warmup_ratio": (0.0, 0.5),
    "min_lr_rate": (0.0, 1.0),        # cosine_with_min_lr only
    "weight_decay": (0.0, 0.1),
    "max_grad_norm": (0.1, 10.0),
    "epsilon": (0.0, 1.0),            # PPO clip, low side (ratio >= 1 - epsilon)
    "epsilon_high": (0.0, 1.0),       # PPO clip, high side (ratio <= 1 + epsilon_high)
    "temperature": (0.6, 1.2),        # rollout AND every log-prob of the pipeline
    "top_p": (0.8, 1.0),
}


@dataclass
class Support:
    """A top-k support: `ids` are the k most likely next tokens of ONE model at
    every position (its name says whose), and every model's log-probability at
    those ids.  Log-probabilities are full-vocabulary normalised (not
    renormalised over the k ids)."""
    ids: torch.Tensor            # [B, T, K] long
    student_lp: torch.Tensor     # [B, T, K]
    teacher_lp: torch.Tensor     # [M, B, T, K]
    reference_lp: torch.Tensor   # [B, T, K]


@dataclass
class RoutingBatch:
    """Everything stage 1 sees about one optimizer step (the GLOBAL batch, all
    ranks).  B rollouts, padded to T tokens; M teachers.  Float tensors are
    float32 on the training device; padding positions hold 0 and must be
    ignored through `mask`."""
    mask: torch.Tensor              # [B, T] bool, valid completion tokens
    token_ids: torch.Tensor         # [B, T] long, the sampled tokens
    student_lp: torch.Tensor        # [B, T] log pi_old(y_t | h_t), the rollout policy
    teacher_lp: torch.Tensor        # [M, B, T] log p_teacher_m(y_t | h_t)
    reference_lp: torch.Tensor      # [B, T] log p_reference(y_t | h_t), the teachers' shared pre-RL base
    student_entropy: torch.Tensor   # [B, T] full-vocabulary entropy of pi_old(. | h_t)
    teacher_entropy: torch.Tensor   # [M, B, T]
    reference_entropy: torch.Tensor  # [B, T]
    support: Dict[str, Support]     # "student", "teacher_<m>", "reference" (those SUPPORTS asked for)
    domain: List[str]               # [B] the prompt's domain label, one of domain_names
    domain_id: torch.Tensor         # [B] long index into domain_names
    domain_names: Tuple[str, ...]   # e.g. ("math", "code", "if")
    teacher_names: Tuple[str, ...]  # e.g. ("math", "code", "if"): teacher m's specialty
    domain_teacher: torch.Tensor    # [B] long, index of the teacher trained on the prompt's domain
    verifier: torch.Tensor          # [B] float in [0, 1]: the rollout's verified score (fraction of
                                    #     unit tests / constraints passed; 0/1 for math); NaN if unscorable
    truncated: torch.Tensor         # [B] bool, the rollout hit the completion cap
    group_id: torch.Tensor          # [B] long, rollouts of the same prompt share a group id
    num_generations: int
    prompts: List[str]              # [B] the student-rendered prompt text
    completions: List[str]          # [B] the decoded completion text
    tokenizer: Any                  # the (shared) tokenizer
    step: int
    total_steps: int
    temperature: float
    anchor_lp: Optional[torch.Tensor] = None  # [B, T] log p_initial_student(y_t), only with ANCHOR = True
    features: Dict[str, torch.Tensor] = field(default_factory=dict)
    # [B, T] or [B, T, s]: what the module's optional `token_features` hook computed
    # from the FULL-vocabulary distributions of every model (see load_options)
    source: Optional[torch.Tensor] = None
    # [B, T] long, only with the SAMPLING hook: 0 = a token the student sampled and the
    # decision kept, 1 = a replacement token the decision inserted; 0 on padding
    prompt_index: Optional[torch.Tensor] = None
    # [B] long, only with the select_prompts hook: each rollout's index into the prompt pool


@dataclass
class LossContext:
    """What stage 2 sees for one micro-batch of b rollouts (rows of the stage-1
    batch).  `logp` and `support_logp` carry gradient; everything else is
    detached."""
    logp: torch.Tensor                       # [b, T] log pi_theta(y_t | h_t), WITH gradient
    old_logp: torch.Tensor                   # [b, T] log pi_old(y_t | h_t)
    advantage: torch.Tensor                  # [b, T] stage 1's output for these rows
    mask: torch.Tensor                       # [b, T] bool
    extras: Dict[str, torch.Tensor]          # stage 1's extras for these rows
    teacher_lp: torch.Tensor                 # [M, b, T]
    reference_lp: torch.Tensor               # [b, T]
    support: Dict[str, Support]              # these rows of the stage-1 supports
    support_logp: Dict[str, torch.Tensor]    # [b, T, K] log pi_theta at each support's ids,
                                             #     WITH gradient (only when STAGE2_SUPPORT = True)
    domain_id: torch.Tensor                  # [b]
    domain_teacher: torch.Tensor             # [b]
    verifier: torch.Tensor                   # [b]
    epsilon_low: float
    epsilon_high: float
    anchor_lp: Optional[torch.Tensor] = None  # [b, T], only with ANCHOR = True
    source: Optional[torch.Tensor] = None     # [b, T] long, only with the SAMPLING hook (see RoutingBatch)

    def ratio(self) -> torch.Tensor:
        return torch.exp(self.logp - self.old_logp)

    def pg_loss(self, advantage: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The PPO clipped surrogate, per token: -min(r A, clip(r, 1-eps_lo, 1+eps_hi) A).
        This is the paper's objective (MOPD-Router / G-OPD: verl's vanilla policy
        loss with the routed log-ratio as the token advantage)."""
        adv = self.advantage if advantage is None else advantage
        r = self.ratio()
        r_clip = torch.clamp(r, 1.0 - self.epsilon_low, 1.0 + self.epsilon_high)
        return -torch.min(r * adv, r_clip * adv)


class InterfaceError(ValueError, TypeError):
    """A start-up option or a hook's return value outside this interface.  The fixed side prints
    the reason and stops the training run (exit 86) on every process."""


# Verdicts of the fixed side (used by trainer.py / hooks.py / train.py).
_FLAGGED = set()


def review_flag(check: str, evidence: str) -> None:
    """A stated rule that is recorded, not enforced: print one REVIEW_FLAG line (once per check and
    process) and carry on."""
    if check in _FLAGGED:
        return
    _FLAGGED.add(check)
    print(f"\nREVIEW_FLAG: {check}: {str(evidence)[:250]}", flush=True)


def check_unavailable(check: str, err: BaseException) -> None:
    """A record-only check that could not run: say so (once per check and process) and carry on."""
    key = "unavailable:" + check
    if key in _FLAGGED:
        return
    _FLAGGED.add(key)
    print(f"\nHARNESS_ALERT: check unavailable: {check}: {type(err).__name__}: {str(err)[:200]}", flush=True)


def stop_run(reason: str, code: int = 86) -> None:
    """End this training process now with the submission-failure code, printing the reason (no
    traceback).  Called on every process at the same point (or, for a per-process check, the
    launcher stops the others when this one exits)."""
    print(f"\nMOPD_STOP: {str(reason)[:1000]}", flush=True)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(code)


def _num(v) -> bool:
    return (not isinstance(v, bool)) and isinstance(v, (int, float)) and math.isfinite(float(v))


def load_options(module) -> dict:
    """Read and validate the editable module's start-up options.

    SUPPORT_K       int in [0, SUPPORT_K_MAX]; 0 = no supports are gathered
    SUPPORTS        tuple, a subset of SUPPORT_SOURCES: whose top-k ids define
                    the supports ("teachers" = one support per teacher)
    STAGE2_SUPPORT  bool: also hand stage 2 the student's differentiable
                    log-probabilities at the support ids
    ANCHOR          bool: keep a frozen copy of the INITIAL student and hand its
                    log-probability of each sampled token to both stages
    RECIPE          dict of validated training overrides (RECIPE_BOUNDS,
                    lr_scheduler_type, loss_type, num_generations)
    token_features  optional function, called inside the fixed scoring loop on
                    every chunk of completion positions, without gradient:
                        token_features(lp) -> {name: [c] or [c, s] tensor}
                    where lp maps each role ("student", "teacher_<m>",
                    "reference", and "anchor" with ANCHOR) to its [c, V] float32
                    FULL-vocabulary log-probabilities at those positions.  Its
                    outputs (rule: at most FEATURES_MAX_PER_TOKEN values per position)
                    reach stage 1 as RoutingBatch.features[name] ([B, T] / [B, T, s]);
                    more values per position are flagged for review.
                    This is how a rule that needs a full-vocabulary quantity
                    (a divergence, a displacement norm, a calibrated confidence)
                    gets it exactly, not through a top-k support.
    """
    k = getattr(module, "SUPPORT_K", 0)
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= SUPPORT_K_MAX:
        raise InterfaceError(f"SUPPORT_K must be an int in [0, {SUPPORT_K_MAX}]; got {k!r}")
    sources = tuple(getattr(module, "SUPPORTS", ("student",)) or ())
    for s in sources:
        if s not in SUPPORT_SOURCES:
            raise InterfaceError(f"SUPPORTS entries must be among {SUPPORT_SOURCES}; got {s!r}")
    if k == 0:
        sources = ()
    stage2 = getattr(module, "STAGE2_SUPPORT", False)
    anchor = getattr(module, "ANCHOR", False)
    for name, v in (("STAGE2_SUPPORT", stage2), ("ANCHOR", anchor)):
        if not isinstance(v, bool):
            raise InterfaceError(f"{name} must be a bool; got {v!r}")
    recipe = getattr(module, "RECIPE", {}) or {}
    if not isinstance(recipe, dict):
        raise InterfaceError(f"RECIPE must be a dict; got {type(recipe)!r}")
    out = {}
    for key, v in recipe.items():
        if key == "lr_scheduler_type":
            if v not in RECIPE_SCHEDULES:
                raise InterfaceError(f"RECIPE['lr_scheduler_type'] must be one of {RECIPE_SCHEDULES}; got {v!r}")
            out[key] = v
        elif key == "loss_type":
            if v not in RECIPE_LOSS_TYPES:
                raise InterfaceError(f"RECIPE['loss_type'] must be one of {RECIPE_LOSS_TYPES}; got {v!r}")
            out[key] = v
        elif key == "num_generations":
            if isinstance(v, bool) or v not in RECIPE_NUM_GENERATIONS:
                raise InterfaceError(f"RECIPE['num_generations'] must be one of {RECIPE_NUM_GENERATIONS}; got {v!r}")
            out[key] = int(v)
        elif key == "learning_rate":
            if not _num(v) or not float(v) > 0:
                raise InterfaceError(f"RECIPE['learning_rate'] must be a positive number; got {v!r}")
            out[key] = float(v)
        elif key in RECIPE_BOUNDS:
            lo, hi = RECIPE_BOUNDS[key]
            if not _num(v) or not lo <= float(v) <= hi:
                raise InterfaceError(f"RECIPE[{key!r}] must be a number in [{lo}, {hi}]; got {v!r}")
            out[key] = float(v)
        else:
            raise InterfaceError(f"RECIPE key {key!r} is not one of "
                                 f"{sorted(list(RECIPE_BOUNDS) + ['learning_rate']) + ['loss_type', 'lr_scheduler_type', 'num_generations']}")
    if "min_lr_rate" in out and out.get("lr_scheduler_type") != "cosine_with_min_lr":
        raise InterfaceError("RECIPE['min_lr_rate'] applies only to lr_scheduler_type cosine_with_min_lr")
    feats = getattr(module, "token_features", None)
    if feats is not None and not callable(feats):
        raise InterfaceError("token_features must be a function or absent")
    return {"support_k": int(k), "supports": sources, "stage2_support": stage2,
            "anchor": anchor, "recipe": out, "token_features": feats}


def apply_recipe(training_args, recipe: dict) -> None:
    """Apply a validated recipe to the training arguments before the trainer is
    built.  Keys the module did not set keep the task's default recipe."""
    for key in ("learning_rate", "warmup_ratio", "weight_decay", "max_grad_norm",
                "epsilon", "epsilon_high", "temperature", "top_p"):
        if key in recipe:
            setattr(training_args, key, recipe[key])
    if "lr_scheduler_type" in recipe:
        training_args.lr_scheduler_type = recipe["lr_scheduler_type"]
        if recipe["lr_scheduler_type"] != "cosine_with_min_lr":
            training_args.lr_scheduler_kwargs = {}
    if "min_lr_rate" in recipe:
        training_args.lr_scheduler_kwargs = {"min_lr_rate": recipe["min_lr_rate"]}
    if "loss_type" in recipe:
        training_args.loss_type = recipe["loss_type"]


def state_elements(obj, _seen=None) -> int:
    """Number of tensor elements reachable from the stage-1 `state` (dicts,
    lists, tuples, tensors, nn.Modules, optimizers).  Above STATE_MAX_ELEMENTS the
    fixed side flags the run for review."""
    _seen = set() if _seen is None else _seen
    if id(obj) in _seen:
        return 0
    _seen.add(id(obj))
    if torch.is_tensor(obj):
        return int(obj.numel())
    if isinstance(obj, torch.nn.Module):
        return sum(int(p.numel()) for p in obj.parameters()) + sum(int(b.numel()) for b in obj.buffers())
    if isinstance(obj, torch.optim.Optimizer):
        return sum(state_elements(v, _seen) for v in obj.state.values())
    if isinstance(obj, dict):
        return sum(state_elements(v, _seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(state_elements(v, _seen) for v in obj)
    return 0


# ============================================================================
# Optional hooks
#
# Each hook is OFF unless the editable module defines it; with both absent none of the
# code below is reached and the pipeline is the one in trainer.py.  The editable code only
# returns small plain values; every loop, model forward, budget and check is in the fixed
# `mopd_trl/hooks.py`.  The same trusted-process model as `route` / `token_loss` applies:
# the hooks are plain Python over the arguments they receive.
# ============================================================================
SAMPLING_ROUNDS_MAX = 8        # guided rounds per rollout and step; the student finishes the answer alone
SAMPLING_CHUNK_MAX = 128       # drafted tokens per round
SAMPLING_OPTIONS = ("chunk", "teacher", "domains")


class PoolView:
    """Read-only view of the fixed prompt pool: every training prompt, in file order.

        size              int, the number of prompts in the pool
        domain            list[str] [size], each prompt's domain label
        domain_id         LongTensor [size], index into domain_names
        domain_names      tuple[str]
        prompt_chars      LongTensor [size], characters of the prompt text
        prompt(i)         list[dict], the chat messages of prompt i (a copy)
        record(i)         dict, prompt i's verification record (the training label the rule
                          verifier uses: a math answer, code tests, instruction constraints)
    """

    def __init__(self, dataset, domain_names):
        self._ds = dataset
        self.size = len(dataset)
        self.domain_names = tuple(domain_names)
        self.domain = [str(d) for d in dataset["domain"]]
        ix = {d: i for i, d in enumerate(self.domain_names)}
        self.domain_id = torch.tensor([ix[d] for d in self.domain], dtype=torch.long)
        self._chars = None

    @property
    def prompt_chars(self) -> torch.Tensor:
        if self._chars is None:
            self._chars = torch.tensor([sum(len(m["content"]) for m in p) for p in self._ds["prompt"]],
                                       dtype=torch.long)
        return self._chars

    def prompt(self, i: int):
        return [dict(m) for m in self._ds[int(i)]["prompt"]]

    def record(self, i: int) -> dict:
        import json
        try:
            return json.loads(self._ds[int(i)]["verify"] or "{}")
        except Exception:  # noqa: BLE001
            return {}


@dataclass
class DataInfo:
    """What `select_prompts(info, state)` sees (once per optimizer step, main process, before the
    step's rollouts exist).  It must return `num_prompts` indices into the pool (a list or tensor
    of ints in [0, pool.size)); each chosen prompt is rolled out `num_generations` times.  The
    rollouts per step (num_prompts * num_generations), the step count and the pool are fixed;
    repeats, skipped prompts and any order are allowed.  `state` is stage 1's state dict, so
    statistics `route` keeps are available here."""
    step: int                     # 0-based optimizer step
    total_steps: int
    num_prompts: int              # rollouts per step // num_generations
    num_generations: int
    rollouts_per_step: int
    pool: PoolView
    default_indices: List[int]    # what the fixed shuffled stream would train on this step
    domain_names: Tuple[str, ...]
    teacher_names: Tuple[str, ...]


@dataclass
class DraftView:
    """What `draft_decision(view, sstate)` sees for ONE rollout in ONE guided round.

    The student has drafted `c = len(draft)` tokens after the `prefix_ids` the rollout holds so
    far.  `student_lp` / `teacher_lp` are FULL-vocabulary log-probabilities at the rollout
    temperature, shape [c + 1, V]: row j (j < c) is the next-token distribution at the position
    where `draft[j]` was drafted, row c the distribution after the whole draft.  The teacher is
    the row's guide teacher, scoring in its own chat context.  Everything is detached."""
    row: int                      # index of the rollout among this process's rollouts
    step: int
    total_steps: int
    round: int                    # 0-based guided round of this rollout
    rounds_left: int              # guided rounds after this one (0 = the student finishes after it)
    domain: str
    domain_id: int
    teacher: int                  # index of the guide teacher
    teacher_name: str
    max_new: int                  # completion tokens the rollout may still add
    prompt: str                   # the student-rendered prompt text
    prefix_ids: torch.Tensor      # [L] long, completion tokens accepted so far
    draft: torch.Tensor           # [c] long, the student's drafted tokens (c >= 1)
    student_lp: torch.Tensor      # [c + 1, V]
    teacher_lp: torch.Tensor      # [c + 1, V]
    tokenizer: Any
    temperature: float


def _index(v, what: str) -> int:
    import operator
    if isinstance(v, bool):
        raise InterfaceError(f"{what} must be an int, not a bool")
    try:
        return operator.index(v)
    except TypeError as e:
        raise InterfaceError(f"{what} must be an int; got {type(v).__name__}") from e


def check_prompt_selection(out, num_prompts: int, pool_size: int) -> List[int]:
    """Validate what `select_prompts` returned: exactly `num_prompts` integers in [0, pool_size)."""
    if torch.is_tensor(out):
        out = out.detach().cpu().tolist()
    elif hasattr(out, "tolist"):
        out = out.tolist()
    if not isinstance(out, (list, tuple)):
        raise InterfaceError(f"select_prompts must return a list of pool indices; got {type(out).__name__}")
    if len(out) != num_prompts:
        raise InterfaceError(f"select_prompts returned {len(out)} indices; this step needs exactly {num_prompts}")
    res = []
    for v in out:
        i = _index(v, "a prompt index")
        if not 0 <= i < pool_size:
            raise InterfaceError(f"prompt index {i} is outside the pool [0, {pool_size})")
        res.append(i)
    return res


def check_decision(d, c: int, vocab: int):
    """Validate what `draft_decision` returned for a draft of c tokens.

    None or a dict with the optional keys
        keep     int in [0, c]: keep the first `keep` drafted tokens (default c, all of them);
                 the tokens after them are discarded
        replace  int in [0, vocab): ONE token appended after the kept ones (default none)
        release  bool: after applying keep / replace this rollout leaves the guided loop and the
                 student finishes it alone (default False)
    A round that keeps nothing and replaces nothing must release.  Returns (keep, replace, release)."""
    if d is None:
        d = {}
    if not isinstance(d, dict):
        raise InterfaceError(f"draft_decision must return a dict (or None); got {type(d).__name__}")
    bad = set(d) - {"keep", "replace", "release"}
    if bad:
        raise InterfaceError(f"draft_decision returned unknown keys {sorted(bad)}; allowed: keep, replace, release")
    keep = d.get("keep")
    keep = c if keep is None else _index(keep, "keep")
    if not 0 <= keep <= c:
        raise InterfaceError(f"keep must be in [0, {c}]; got {keep}")
    repl = d.get("replace")
    if repl is not None:
        repl = _index(repl, "replace")
        if not 0 <= repl < vocab:
            raise InterfaceError(f"replace must be a token id in [0, {vocab}); got {repl}")
    rel = d.get("release", False)
    if not isinstance(rel, bool):
        raise InterfaceError(f"release must be a bool; got {type(rel).__name__}")
    if keep == 0 and repl is None and not rel:
        raise InterfaceError("a round that keeps no drafted token and replaces none must release the rollout")
    return keep, repl, rel


def load_hook_options(module) -> dict:
    """Read and validate the editable module's OPTIONAL hooks.  Absent hooks give None.

    select_prompts   optional function (info: DataInfo, state: dict) -> list of pool indices
    SAMPLING         None (default) or a dict opting in to the guided rollout, with
                       chunk    int in [1, SAMPLING_CHUNK_MAX], drafted tokens per round (default 64)
                       teacher  "domain" (default: the prompt's domain teacher) or a teacher name
                       domains  None (default, every domain) or a tuple of domain labels to guide
                     and then `draft_decision(view: DraftView, sstate: dict)` is required.
                     At most SAMPLING_ROUNDS_MAX rounds are guided per rollout; the student then
                     finishes every answer itself.  `sstate` is a per-process dict (stage 1's
                     state lives on the main process only).
    """
    sel = getattr(module, "select_prompts", None)
    if sel is not None and not callable(sel):
        raise InterfaceError("select_prompts must be a function or absent")
    sampling = getattr(module, "SAMPLING", None)
    draft = getattr(module, "draft_decision", None)
    out_sampling = None
    if sampling is None and draft is not None:
        print("MOPD_WARN draft_decision is defined but SAMPLING is not: the sampling hook is off", flush=True)
    if sampling is not None:
        if not isinstance(sampling, dict):
            raise InterfaceError(f"SAMPLING must be None or a dict; got {type(sampling).__name__}")
        for k in sampling:
            if k not in SAMPLING_OPTIONS:
                raise InterfaceError(f"SAMPLING key {k!r} is not one of {SAMPLING_OPTIONS}")
        chunk = sampling.get("chunk", 64)
        if isinstance(chunk, bool) or not isinstance(chunk, int) or not 1 <= chunk <= SAMPLING_CHUNK_MAX:
            raise InterfaceError(f"SAMPLING['chunk'] must be an int in [1, {SAMPLING_CHUNK_MAX}]; got {chunk!r}")
        teacher = sampling.get("teacher", "domain")
        if not isinstance(teacher, str):
            raise InterfaceError(f"SAMPLING['teacher'] must be 'domain' or a teacher name; got {teacher!r}")
        domains = sampling.get("domains")
        if domains is not None:
            domains = tuple(domains)
            if not domains or not all(isinstance(d, str) for d in domains):
                raise InterfaceError("SAMPLING['domains'] must be None or a non-empty tuple of domain labels")
        if not callable(draft):
            raise InterfaceError("SAMPLING needs a function draft_decision(view, sstate)")
        out_sampling = {"chunk": chunk, "teacher": teacher, "domains": domains}
    return {"data_hook": sel, "sampling": out_sampling, "draft_hook": draft if out_sampling else None}
