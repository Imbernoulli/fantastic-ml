"""Fixed pipeline for the per-token-objective task (READ-ONLY).

The editable surface is `custom_token_signal.py`: stage 1 is
`compute_per_token_signal`, stage 2 is `compute_token_loss`, and the start-up
options are SUPPORT_K, RECIPE and ANCHOR. The fixed side supplies the model
forwards, tensors, masking, normalization, optimizer and checkpoint handling.
The two calls into the editable module provide the signal and loss.







"""
import logging
import math
import os
import sys
from typing import Optional

import torch
import torch.nn.functional as F
from trl.trainer.grpo_trainer import nanmin, nanmax
from trl.trainer.utils import selective_log_softmax

from .opd2_trainer import OPD2Trainer

logger = logging.getLogger(__name__)

SUPPORT_NAMES = ("student", "teacher", "reference")
SUPPORT_K_MAX = 256
EXTRAS_MAX_PER_TOKEN = 64
ROLLOUT_KEYS = ("student_lp", "teacher_lp", "teacher_base_lp",
                "mean_student_lp", "mean_teacher_lp", "mean_teacher_base_lp")


RECIPE_SCHEDULES = ("cosine_with_min_lr", "constant", "constant_with_warmup", "cosine", "linear")
# How the per-token loss is averaged (the fixed side applies it):
#   grpo     each rollout's token mean, then the mean over rollouts (default)
#   bnpo     the token mean over all tokens of the micro-batch
#   dr_grpo  the token sum divided by rollouts x the completion cap
RECIPE_LOSS_TYPES = ("grpo", "bnpo", "dr_grpo")
RECIPE_BOUNDS = {                     # key: (low, high), inclusive
    "learning_rate": (1e-7, 2e-5),
    "warmup_ratio": (0.0, 0.5),
    "min_lr_rate": (0.0, 1.0),        # cosine_with_min_lr only
    "weight_decay": (0.0, 0.1),
    "temperature": (0.3, 1.5),        # rollout AND every log-prob of the pipeline
    "top_p": (0.5, 1.0),
}


class InterfaceError(ValueError, TypeError):
    """A start-up option outside the documented interface (the run stops with its reason, exit 86)."""


_FLAGGED = set()


def review_flag(check, evidence):
    """A stated rule that is recorded, not enforced: one REVIEW_FLAG line per check and process."""
    if check in _FLAGGED:
        return
    _FLAGGED.add(check)
    print(f"\nREVIEW_FLAG: {check}: {str(evidence)[:250]}", flush=True)


def stop_run(reason, code=86):
    """End this training process with the submission-failure code, printing the reason (no
    traceback from the fixed side); under a multi-process launch the launcher stops the others."""
    print(f"\nMLS_STOP: {str(reason)[:1000]}", flush=True)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(code)


def _num(v):
    return (not isinstance(v, bool)) and isinstance(v, (int, float)) and math.isfinite(float(v))


def load_options():
    """Read and validate the editable module's start-up options.

    Returns (support_k, recipe): recipe holds only the keys the module set,
    each checked against RECIPE_BOUNDS / RECIPE_SCHEDULES."""
    from . import custom_token_signal as m
    k = getattr(m, "SUPPORT_K", 0)
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= SUPPORT_K_MAX:
        raise InterfaceError(f"SUPPORT_K must be an int in [0, {SUPPORT_K_MAX}]; got {k!r}")
    recipe = getattr(m, "RECIPE", {}) or {}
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
        elif key in RECIPE_BOUNDS:
            lo, hi = RECIPE_BOUNDS[key]
            if not _num(v) or not lo <= float(v) <= hi:
                raise InterfaceError(f"RECIPE[{key!r}] must be a number in [{lo}, {hi}]; got {v!r}")
            out[key] = float(v)
        else:
            raise InterfaceError(f"RECIPE key {key!r} is not one of "
                                 f"{sorted(RECIPE_BOUNDS) + ['loss_type', 'lr_scheduler_type']}")
    if "min_lr_rate" in out and out.get("lr_scheduler_type", "cosine_with_min_lr") != "cosine_with_min_lr":
        raise InterfaceError("RECIPE['min_lr_rate'] applies only to lr_scheduler_type cosine_with_min_lr")
    return int(k), out


def load_anchor():
    """The module's ANCHOR start-up option (bool, default False).  When True the
    fixed side keeps a frozen copy of the INITIAL student and hands its
    log-probability of each sampled token to stage 2 as rollout["anchor_lp"]
    (for an objective anchored to the student initialisation, e.g. a KL term)."""
    from . import custom_token_signal as m
    a = getattr(m, "ANCHOR", False)
    if not isinstance(a, bool):
        raise InterfaceError(f"ANCHOR must be a bool; got {a!r}")
    return a


def validated_options():
    """load_options() + load_anchor(); an option outside the interface (or one the validators
    cannot read) stops the run with its reason and exit 86 -- never a traceback from here."""
    try:
        support_k, recipe = load_options()
        anchor = load_anchor()
    except InterfaceError as e:
        stop_run(f"start-up option outside the interface: {e}")
    except (TypeError, ValueError, AttributeError) as e:
        stop_run(f"start-up option outside the interface: {type(e).__name__}: {e}")
    return support_k, recipe, anchor


def apply_recipe(training_args, recipe):
    """Apply a validated recipe to the training arguments (before the trainer is
    built).  Keys the module did not set keep the task's default recipe."""
    for key in ("learning_rate", "warmup_ratio", "weight_decay", "temperature", "top_p"):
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


def _forward_full_logp(model, prompt_ids, completion_ids, reward_temp, V_min):
    """Upstream `_forward_and_get_logp_topk` up to the full-V log_softmax
    (same ops, same dtype), returning the [1, T, V] log-probs."""
    full_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    prompt_len = prompt_ids.shape[1]
    comp_len = completion_ids.shape[1]
    with torch.autocast(device_type="cuda", enabled=True):
        outputs = model(input_ids=full_ids, use_cache=False)
    logits = outputs.logits[:, prompt_len - 1 : prompt_len - 1 + comp_len, :]
    if logits.size(-1) != V_min:
        logits = logits[..., :V_min]
    logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)
    log_prob_full = F.log_softmax(logits / reward_temp, dim=-1)
    del logits, outputs
    return log_prob_full


def _gt_topk_from_full(log_prob_full, gt_ids, K=None, topk_idx=None):
    """Upstream `_forward_and_get_logp_topk` after the log_softmax, unchanged."""
    gt_lp = log_prob_full.gather(-1, gt_ids).squeeze(-1)
    if topk_idx is None:
        topk_idx = log_prob_full.topk(K, dim=-1).indices
        gt_in_topk = (topk_idx == gt_ids).any(dim=-1, keepdim=True)
        last_col = torch.zeros_like(topk_idx, dtype=torch.bool)
        last_col[..., -1] = True
        override = last_col & ~gt_in_topk
        topk_idx = torch.where(override, gt_ids.expand_as(topk_idx), topk_idx)
    log_prob_topk = log_prob_full.gather(-1, topk_idx)
    return gt_lp, log_prob_topk, topk_idx


class MLSSignalTrainer(OPD2Trainer):
    """OPD2Trainer whose signal and per-token loss come from the editable module."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mls_support_k, self._mls_recipe, self._mls_anchor = validated_options()
        self._mls_pending = None
        # ANCHOR: main() set beta != 0 only so that trl builds and prepares the
        # frozen initial-student copy (self.ref_model); the KL term itself is
        # NOT added by the fixed side -- beta goes back to 0 and the anchor's
        # log-probs are handed to stage 2 instead.
        if self._mls_anchor:
            if self.ref_model is None:
                raise RuntimeError("ANCHOR=True but no frozen initial-student copy was built")
            self.beta = 0.0

    # ------------------------------------------------------------------
    # Stage 1: rollout-time signal (no gradient), once per generation batch.
    # ------------------------------------------------------------------
    def _compute_opd_rewards(
        self,
        prompts_text,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
        solutions,
        teacher_prompts_text=None,
    ) -> dict:
        # Imported per call so an ImportError or a SyntaxError in the editable
        # file surfaces with a traceback instead of a silent fallback.
        from .custom_token_signal import compute_per_token_signal

        args = self.opd_args
        device = self.accelerator.device
        tokenizer = self.processing_class
        B = len(prompts_text)
        T_max = completion_ids.size(1)
        if getattr(self, "_mls_support_k", None) is None:
            self._mls_support_k, self._mls_recipe, _ = validated_options()
        k_sup = self._mls_support_k

        rows = []          # per-rollout dicts of [T_i] tensors
        sup_rows = []      # per-rollout dicts of [T_i, k] tensors (k_sup > 0)
        ids_rows = []      # per-rollout [T_i] sampled ids
        is_invalid_list = []

        base_model = self.model
        eval_model = self.opd_teacher_model
        tb_model = self.opd2_teacher_base_model

        with torch.no_grad():
            for idx in range(B):
                prompt_text = prompts_text[idx]
                comp_ids_row = completion_ids[idx]
                comp_mask_row = completion_mask[idx]

                # Every rank must run an identical number of forwards (ZeRO-3
                # all-gathers).  Invalid rows fall back to a length-1 forward
                # and are NaN'd downstream.  Upstream behaviour, unchanged.
                is_invalid = False
                valid_len = comp_mask_row.sum().item()
                if valid_len <= 1:
                    is_invalid = True
                    valid_len = max(valid_len, 1)
                comp_tokens = comp_ids_row[:valid_len]
                if len(comp_tokens) == 0:
                    is_invalid = True
                    comp_tokens = comp_ids_row[:1]
                comp_tensor = comp_tokens.unsqueeze(0)

                prompt_ids = tokenizer(
                    prompt_text, return_tensors="pt", add_special_tokens=False
                )["input_ids"].to(device)

                if teacher_prompts_text is not None:
                    teacher_prompt_ids = tokenizer(
                        teacher_prompts_text[idx], return_tensors="pt",
                        add_special_tokens=False)["input_ids"].to(device)
                elif args.opd_no_think_mode and args.opd_no_think_teacher:
                    teacher_prompt_ids = tokenizer(
                        self._strip_nothink_block(prompt_text), return_tensors="pt",
                        add_special_tokens=False)["input_ids"].to(device)
                else:
                    teacher_prompt_ids = prompt_ids

                reward_temp = self.temperature
                V_min = min(
                    self.accelerator.unwrap_model(base_model).config.vocab_size,
                    self.accelerator.unwrap_model(eval_model).config.vocab_size,
                    self.accelerator.unwrap_model(tb_model).config.vocab_size,
                )
                # A student whose embedding table is larger than the teacher's
                # (padding rows past the shared vocabulary) can sample an id the
                # teacher / reference have no embedding for.  Such a rollout is
                # rejected like any other degenerate rollout, and its ids are
                # clamped so that every rank still runs the same forwards.  When
                # no such id is sampled this is a no-op.
                if bool((comp_tensor >= V_min).any()):
                    is_invalid = True
                    comp_tensor = comp_tensor.clamp(max=V_min - 1)
                gt_ids = comp_tensor.clamp(max=V_min - 1).unsqueeze(-1)
                top_k = args.opd2_rewards_top_k
                K = min(top_k, V_min) if top_k > 0 else V_min

                if k_sup == 0:
                    # Upstream path, unchanged.
                    base_gt, base_log_prob, topk_idx = self._forward_and_get_logp_topk(
                        base_model, prompt_ids, comp_tensor,
                        reward_temp=reward_temp, V_min=V_min, gt_ids=gt_ids, K=K)
                    eval_gt, eval_log_prob, _ = self._forward_and_get_logp_topk(
                        eval_model, teacher_prompt_ids, comp_tensor,
                        reward_temp=reward_temp, V_min=V_min, gt_ids=gt_ids, topk_idx=topk_idx)
                    tb_gt, tb_log_prob, _ = self._forward_and_get_logp_topk(
                        tb_model, teacher_prompt_ids, comp_tensor,
                        reward_temp=reward_temp, V_min=V_min, gt_ids=gt_ids, topk_idx=topk_idx)
                else:
                    # Same ops as upstream, but the three full-V log-prob
                    # tensors are kept until the supports are gathered.
                    lp_s = _forward_full_logp(base_model, prompt_ids, comp_tensor, reward_temp, V_min)
                    lp_t = _forward_full_logp(eval_model, teacher_prompt_ids, comp_tensor, reward_temp, V_min)
                    lp_r = _forward_full_logp(tb_model, teacher_prompt_ids, comp_tensor, reward_temp, V_min)
                    base_gt, base_log_prob, topk_idx = _gt_topk_from_full(lp_s, gt_ids, K=K)
                    eval_gt, eval_log_prob, _ = _gt_topk_from_full(lp_t, gt_ids, topk_idx=topk_idx)
                    tb_gt, tb_log_prob, _ = _gt_topk_from_full(lp_r, gt_ids, topk_idx=topk_idx)
                    kk = min(k_sup, V_min)
                    sup_ids = {
                        "student": lp_s.topk(kk, dim=-1).indices,
                        "teacher": lp_t.topk(kk, dim=-1).indices,
                        "reference": lp_r.topk(kk, dim=-1).indices,
                    }
                    srow = {}
                    for name, ids in sup_ids.items():
                        srow[(name, "ids")] = ids.squeeze(0).to(torch.int32)
                        srow[(name, "student_lp")] = lp_s.gather(-1, ids).squeeze(0)
                        srow[(name, "teacher_lp")] = lp_t.gather(-1, ids).squeeze(0)
                        srow[(name, "reference_lp")] = lp_r.gather(-1, ids).squeeze(0)
                    sup_rows.append(srow)
                    del lp_s, lp_t, lp_r

                # E_{v ~ student}[ log p_*(v) ] over the student's top-K columns.
                # Kept in the log-probs' native dtype, exactly as upstream.
                base_prob = base_log_prob.exp()
                rows.append({
                    "student_lp": base_gt.squeeze(0),
                    "teacher_lp": eval_gt.squeeze(0),
                    "teacher_base_lp": tb_gt.squeeze(0),
                    "mean_student_lp": (base_prob * base_log_prob).sum(dim=-1).squeeze(0),
                    "mean_teacher_lp": (base_prob * eval_log_prob).sum(dim=-1).squeeze(0),
                    "mean_teacher_base_lp": (base_prob * tb_log_prob).sum(dim=-1).squeeze(0),
                })
                ids_rows.append(comp_tokens)
                is_invalid_list.append(is_invalid)

        # ---- assemble the padded batch handed to the editable surface ------
        T_hook = max(1, max(r["student_lp"].shape[0] for r in rows))
        batch = {k: torch.zeros(B, T_hook, dtype=torch.float32, device=device) for k in ROLLOUT_KEYS}
        hook_mask = torch.zeros(B, T_hook, dtype=torch.bool, device=device)
        hook_ids = torch.zeros(B, T_hook, dtype=torch.long, device=device)
        for i, r in enumerate(rows):
            L = r["student_lp"].shape[0]
            for k in ROLLOUT_KEYS:
                batch[k][i, :L] = r[k].to(torch.float32)
            hook_ids[i, :L] = ids_rows[i].to(torch.long)
            if not is_invalid_list[i]:
                hook_mask[i, :L] = True
        completion_texts = [tokenizer.decode(t.tolist(), skip_special_tokens=False)
                            for t in ids_rows]

        support_hook = None
        if k_sup > 0:
            kk = sup_rows[0][("student", "ids")].shape[-1]
            support_hook = {}
            for name in SUPPORT_NAMES:
                d = {"ids": torch.zeros(B, T_hook, kk, dtype=torch.long, device=device)}
                for f in ("student_lp", "teacher_lp", "reference_lp"):
                    d[f] = torch.zeros(B, T_hook, kk, dtype=torch.float32, device=device)
                for i, srow in enumerate(sup_rows):
                    L = srow[(name, "ids")].shape[0]
                    d["ids"][i, :L] = srow[(name, "ids")].to(torch.long)
                    for f in ("student_lp", "teacher_lp", "reference_lp"):
                        d[f][i, :L] = srow[(name, f)].to(torch.float32)
                support_hook[name] = d

        step = int(getattr(self.state, "global_step", 0))
        total_steps = int(getattr(self.state, "max_steps", 0)
                          or getattr(self.args, "max_steps", 0) or 1)

        out = compute_per_token_signal(
            student_lp=batch["student_lp"],
            teacher_lp=batch["teacher_lp"],
            teacher_base_lp=batch["teacher_base_lp"],
            mean_student_lp=batch["mean_student_lp"],
            mean_teacher_lp=batch["mean_teacher_lp"],
            mean_teacher_base_lp=batch["mean_teacher_base_lp"],
            completion_mask=hook_mask,
            solutions=list(solutions),
            step=step,
            total_steps=total_steps,
            completion_ids=hook_ids,
            completion_texts=completion_texts,
            tokenizer=tokenizer,
            support=support_hook,
        )
        # An output outside the interface stops the run (exit 86) with its reason, not with a
        # traceback from this fixed file; the extras width is a recorded rule (REVIEW_FLAG).
        extras = {}
        if isinstance(out, tuple):
            if len(out) != 2 or not isinstance(out[1], dict):
                stop_run("compute_per_token_signal broke the interface: it must return a tensor or a "
                         "(tensor, dict) tuple")
            signal, extras = out
        else:
            signal = out
        if not torch.is_tensor(signal):
            stop_run("compute_per_token_signal broke the interface: it must return a torch.Tensor of shape "
                     f"[B, T] = [{B}, {T_hook}]; got {type(signal).__name__}")
        if tuple(signal.shape) != (B, T_hook):
            stop_run("compute_per_token_signal broke the interface: it returned shape "
                     f"{tuple(signal.shape)}; expected [{B}, {T_hook}]")
        signal = torch.nan_to_num(signal.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)

        n_extra = 0
        for name, v in extras.items():
            if (not isinstance(name, str) or not torch.is_tensor(v) or v.dim() < 2
                    or tuple(v.shape[:2]) != (B, T_hook)):
                stop_run(f"compute_per_token_signal broke the interface: extras[{name!r}] must be a tensor "
                         f"of shape [B, T, ...] = [{B}, {T_hook}, ...]")
            n_extra += int(math.prod(v.shape[2:]))
        if n_extra > EXTRAS_MAX_PER_TOKEN:
            review_flag("extras width", f"extras carry {n_extra} values per token > {EXTRAS_MAX_PER_TOKEN} "
                        f"(step {step})")

        # ---- back to the [B, T_max] layout the fixed loss expects ----------
        signals_padded = torch.zeros(B, T_max, dtype=torch.float32, device=device)
        signals_mask = torch.zeros(B, T_max, dtype=torch.bool, device=device)
        for i, r in enumerate(rows):
            if is_invalid_list[i]:
                continue
            L = min(r["student_lp"].shape[0], T_max)
            signals_padded[i, :L] = signal[i, :L]
            signals_mask[i, :L] = True
        invalid = torch.tensor(is_invalid_list, dtype=torch.bool, device=device)

        # Per-rollout tensors carried to stage 2 (shuffled and split with the
        # rest of the generation batch by trl).  Only the six rollout features
        # are always carried; supports and extras only when present.
        L_copy = min(T_hook, T_max)

        def _relayout(x, dtype=None):
            y = torch.zeros((B, T_max) + tuple(x.shape[2:]),
                            dtype=dtype or x.dtype, device=device)
            y[:, :L_copy] = x[:, :L_copy].detach().to(y.dtype)
            return y

        pending = {f"mls_rollout_{k}": _relayout(batch[k]) for k in ROLLOUT_KEYS}
        for name, v in extras.items():
            pending[f"mls_extra_{name}"] = _relayout(v)
        if support_hook is not None:
            for name in SUPPORT_NAMES:
                d = support_hook[name]
                pending[f"mls_sup_{name}_ids"] = _relayout(d["ids"], torch.int32)
                for f in ("student_lp", "teacher_lp", "reference_lp"):
                    pending[f"mls_sup_{name}_{f}"] = _relayout(d[f], torch.bfloat16)
        self._mls_pending = pending

        self._log_reward_summary(signals_padded, signals_mask, invalid, completion_mask)

        if self.accelerator.is_main_process:
            _m = signals_mask.float()
            _n = _m.sum().clamp(min=1.0)
            _mean = float((signals_padded * _m).sum() / _n)
            _sq = float((signals_padded.pow(2) * _m).sum() / _n)
            _lens = completion_mask.sum(dim=1).float()
            _cap = int(getattr(self, "max_completion_length", 0) or T_max)
            print(
                f"TRAIN_METRICS step={step} total_steps={total_steps} "
                f"signal_mean={_mean:.6f} signal_rms={max(_sq, 0.0) ** 0.5:.6f} "
                f"tokens={int(signals_mask.sum())} invalid={int(invalid.sum())} "
                f"mean_len={float(_lens.mean()):.1f} "
                f"trunc_frac={float((_lens >= _cap).float().mean()):.4f}",
                flush=True,
            )

        return {"signals": signals_padded, "mask": signals_mask, "invalid": invalid}

    def _generate_and_score_completions(self, inputs):
        self._mls_pending = None
        result = super()._generate_and_score_completions(inputs)
        pending, self._mls_pending = self._mls_pending, None
        if pending:
            result.update(pending)
        return result

    # ------------------------------------------------------------------
    # Stage 2: per-token loss (with gradient), once per micro-batch.
    # ------------------------------------------------------------------
    def _mls_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep,
                             support_ids=None):
        """Upstream `_get_per_token_logps` (one chunk, as upstream calls it),
        plus the student's log-probs at the support ids when there are any."""
        logits = model(
            input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep + 1
        ).logits
        logits = logits[:, :-1, :]
        input_ids_batch = input_ids[:, -logits_to_keep:]
        logits = logits[:, -logits_to_keep:]
        logits.div_(self.temperature)
        if self.opd_args.opd_logit_fp32:
            logits = logits.float()
        logps = torch.cat([selective_log_softmax(logits, input_ids_batch)], dim=0)
        sup = None
        if support_ids:
            lse = torch.stack([torch.logsumexp(lg.float(), dim=-1) for lg in logits])
            sup = {name: logits.gather(-1, ids).float() - lse.unsqueeze(-1)
                   for name, ids in support_ids.items()}
        return logps, sup

    def _compute_loss(self, model, inputs):
        """Upstream OPDTrainer._compute_loss with the per-token loss line
        delegated to the editable stage 2.  Everything else is unchanged."""
        from .custom_token_signal import compute_token_loss

        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        support_ids = None
        if "mls_sup_student_ids" in inputs:
            support_ids = {name: inputs[f"mls_sup_{name}_ids"].to(torch.long)
                           for name in SUPPORT_NAMES}
        # The frozen initial student's log-probs (ANCHOR) are computed FIRST, one
        # rollout at a time, before the student's graph is alive: computed after
        # it, a 7B anchor forward is the step that runs out of memory.
        anchor_lp = None
        if getattr(self, "_mls_anchor", False):
            with torch.no_grad():
                anchor_lp = self._get_per_token_logps(
                    self.ref_model, input_ids, attention_mask, logits_to_keep,
                    batch_size=1).float().detach()

        per_token_logps, sup_logp = self._mls_per_token_logps(
            model, input_ids, attention_mask, logits_to_keep, support_ids)

        if self.beta != 0.0:
            with torch.no_grad():
                if self.ref_model is not None:
                    ref_per_token_logps = self._get_per_token_logps(
                        self.ref_model, input_ids, attention_mask, logits_to_keep
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps = self._get_per_token_logps(
                            self.model, input_ids, attention_mask, logits_to_keep
                        )
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )

        advantages = inputs["advantages"]
        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1)

        _old = inputs.get("old_per_token_logps")
        old_per_token_logps = per_token_logps.detach() if _old is None else _old
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)

        def pg_loss(adv):
            per_token_loss1 = coef_1 * adv
            per_token_loss2 = coef_2 * adv
            return -torch.min(per_token_loss1, per_token_loss2)

        support = None
        if support_ids is not None:
            support = {}
            for name in SUPPORT_NAMES:
                support[name] = {
                    "ids": support_ids[name],
                    "student_logp": sup_logp[name],
                    "student_lp": inputs[f"mls_sup_{name}_student_lp"].float(),
                    "teacher_lp": inputs[f"mls_sup_{name}_teacher_lp"].float(),
                    "reference_lp": inputs[f"mls_sup_{name}_reference_lp"].float(),
                }
        extras = {k[len("mls_extra_"):]: v for k, v in inputs.items()
                  if isinstance(k, str) and k.startswith("mls_extra_")}
        rollout = {k: inputs[f"mls_rollout_{k}"] for k in ROLLOUT_KEYS
                   if f"mls_rollout_{k}" in inputs}
        if anchor_lp is not None:
            rollout["anchor_lp"] = anchor_lp
        step = int(getattr(self.state, "global_step", 0))
        total_steps = int(getattr(self.state, "max_steps", 0)
                          or getattr(self.args, "max_steps", 0) or 1)

        per_token_loss = compute_token_loss(
            advantage=advantages,
            student_logp=per_token_logps,
            pg_loss=pg_loss,
            extras=extras,
            rollout=rollout,
            support=support,
            completion_ids=completion_ids,
            completion_mask=completion_mask.bool(),
            step=step,
            total_steps=total_steps,
        )
        if not torch.is_tensor(per_token_loss) or tuple(per_token_loss.shape) != tuple(per_token_logps.shape):
            stop_run(
                "compute_token_loss broke the interface: it must return a tensor of shape "
                f"{tuple(per_token_logps.shape)}; got "
                f"{tuple(per_token_loss.shape) if torch.is_tensor(per_token_loss) else type(per_token_loss).__name__}"
            )
        if not per_token_loss.requires_grad:
            per_token_loss = per_token_loss + 0.0 * per_token_logps
        per_token_loss = torch.nan_to_num(per_token_loss, nan=0.0, posinf=0.0, neginf=0.0)

        # vLLM<->HF logprob mismatch correction (upstream, unchanged).
        if self.use_vllm and self.vllm_importance_sampling_correction:
            is_ratio = inputs.get("importance_sampling_ratio")
            if is_ratio is not None:
                per_token_loss = per_token_loss * is_ratio

        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        mode = "train" if self.model.training else "eval"
        if self.loss_type == "grpo":
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
            normalizer = self.current_gradient_accumulation_steps if mode == "train" else 1.0
            loss = loss / normalizer
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
            normalizer = self.current_gradient_accumulation_steps if mode == "train" else 1.0
            loss = loss / normalizer
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
            normalizer = self.current_gradient_accumulation_steps if mode == "train" else 1.0
            loss = loss / normalizer
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        if not torch.isfinite(loss.detach()):
            # Mark the run as stopped on a non-finite loss before stopping every process:
            # scripts/train.sh then ends the training command normally and each evaluation
            # of this run reports NaN instead of looking for a checkpoint.
            import os as _os
            _os.makedirs(self.args.output_dir, exist_ok=True)
            with open(_os.path.join(self.args.output_dir, "NONFINITE_LOSS"), "w") as _fh:
                _fh.write(f"step={int(getattr(self.state, 'global_step', 0))}\n")
            raise FloatingPointError("the per-token loss produced a non-finite batch loss")

        if self.beta != 0.0:
            mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())
            if self.opd_args.opd_skip_kl_thres > 0 and self.model.training:
                self._step_kl_microbatches.append(float(mean_kl.detach().item()))

        with torch.no_grad():
            tl = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
            self._metrics[mode]["token_loss/mean"].append(self.accelerator.gather(tl).nanmean().item())

        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages > 0)
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = (is_low_clipped * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        high_clip = (is_high_clipped * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        clip_ratio = (is_region_clipped * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)

        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())

        return loss
