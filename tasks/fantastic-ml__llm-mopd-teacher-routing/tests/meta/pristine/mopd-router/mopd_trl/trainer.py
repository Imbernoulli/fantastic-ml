"""Fixed pipeline of the multi-teacher on-policy distillation task (READ-ONLY).

Part of the fixed harness.  Do not edit: the
editable surface is `custom_routing.py` (stage 1 `route`, stage 2 `token_loss`
and the start-up options SUPPORT_K / SUPPORTS / STAGE2_SUPPORT / ANCHOR /
RECIPE).  The interface is documented in `routing_api.py`.

Objective. The student pi_theta samples a completion y for a prompt x and is
updated with the PPO clipped surrogate whose per-token advantage A_t stage 1
computes from the teachers. MOPD-Router writes every multi-teacher rule it
compares as


    A_t = sum_i w_{i,t} * (log p_i(y_t | h_t) - log pi_old(y_t | h_t))

(standard MOPD: w one-hot on the prompt's domain teacher; Mean: w = 1/M;
Entropy / Novelty / ExpertAlign: token-level weights), PPO clip 0.2, no KL
term, token-mean loss aggregation, one update per rollout batch.  This file is
a TRL port of that pipeline: the rollout, the scoring forwards of every model
(each in its own chat context), the supports, the verifier, the PPO surrogate
and the loss aggregation are fixed; the two calls into the editable module are
the only places the arms differ.

Derived in part from naver-ai/opd2 @2dac53fb `src/open_r1/trainers/opd_trainer.py`
(the per-row scoring forward, the padding of completions for cross-rank
gathers, the NaN-logit hook around generation) and from huggingface/trl 1.4
`GRPOTrainer._compute_loss`; both Apache-2.0.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from accelerate.utils import gather, gather_object
from trl import GRPOTrainer
from trl.trainer.utils import selective_log_softmax

from . import routing_api as api
from .verifiers import verify_batch


def _rank0_rng_states(dev):
    """Rank 0's CPU and device RNG states, on every rank (None outside a distributed run)."""
    if not (dist.is_available() and dist.is_initialized()):
        return None
    cuda = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
    obj = [(torch.get_rng_state(), cuda)]
    dist.broadcast_object_list(obj, src=0)
    return obj[0]


class _stage1_rng:
    """On a non-main rank: run the block under rank 0's RNG state and restore this rank's own state after."""

    def __init__(self, is_main, states, dev):
        self.on = (not is_main) and states is not None
        self.states, self.dev = states, dev

    def __enter__(self):
        if self.on:
            self.fork = torch.random.fork_rng(devices=[self.dev] if self.dev.type == "cuda" else [])
            self.fork.__enter__()
            torch.set_rng_state(self.states[0])
            if self.states[1] is not None and self.dev.type == "cuda":
                torch.cuda.set_rng_state(self.states[1], self.dev)
        return self

    def __exit__(self, *exc):
        if self.on:
            self.fork.__exit__(*exc)
        return False

NOTHINK_BLOCK = "<think>\n\n</think>\n\n"
_PROBE = [{"role": "user", "content": "What is 1+1?"}]
_CHUNK = int(os.environ.get("MOPD_SCORE_CHUNK", "512"))

# Written into the output directory when training stops on a non-finite loss; train.sh then exits 0
# without a checkpoint and every evaluation of this run reports its score as nan.
NONFINITE_MARKER = "NONFINITE_TRAINING"


def mark_nonfinite(output_dir: str, what: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, NONFINITE_MARKER), "w") as fh:
        fh.write(f"non-finite {what}\n")
    print(f"WARNING: non-finite value (NaN/Inf) in the {what}; training stopped, and at evaluation every "
          f"setting scored on this run would receive its worst value.", flush=True)


# The routing interface's size rules (extras and token_features values per token, stage-1 / sampling
# state elements) are recorded, not enforced: a breach prints one REVIEW_FLAG line
# (routing_api.review_flag) and training continues.  A start-up option or a hook return value outside
# the interface stops the run on every process with its reason and exit 86 (routing_api.stop_run).


def template_kind(tok) -> str:
    """hybrid (Qwen3: enable_thinking=False appends the empty think block),
    think_only (generation prompt opens a think block), or no_think (native)."""
    r_def = tok.apply_chat_template(_PROBE, tokenize=False, add_generation_prompt=True)
    r_nt = tok.apply_chat_template(_PROBE, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    if r_nt != r_def and r_nt.endswith(NOTHINK_BLOCK):
        return "hybrid"
    if r_def.rstrip().endswith("<think>"):
        return "think_only"
    return "no_think"


def render_kwargs(kind: str, mode: str) -> dict:
    """Chat-template kwargs that put a model of this template kind in `mode`."""
    if mode == "no_think":
        if kind == "hybrid":
            return {"enable_thinking": False}
        if kind == "no_think":
            return {}
    if mode == "think":
        if kind == "hybrid":
            return {"enable_thinking": True}
        if kind == "think_only":
            return {}
    raise ValueError(f"a model with a {kind} chat template cannot run in mode={mode}")


def _placeholder_reward(prompts, completions, completion_ids, **kw):
    return [0.0] * len(completions)


_placeholder_reward.__name__ = "mopd_placeholder"


def check_route_output(out, B: int, T: int):
    """What route() returned -> (advantage, extras, extras values per token); raises
    routing_api.InterfaceError when it is not a [B, T] tensor or (tensor, dict of [B, T, ...] tensors)."""
    extras = {}
    if isinstance(out, tuple):
        if len(out) != 2 or not isinstance(out[1], dict):
            raise api.InterfaceError("route must return a tensor or a (tensor, dict) tuple")
        adv, extras = out
    else:
        adv = out
    if not torch.is_tensor(adv) or tuple(adv.shape) != (B, T):
        raise api.InterfaceError(f"route must return a [B, T] = [{B}, {T}] tensor; got "
                                 f"{tuple(adv.shape) if torch.is_tensor(adv) else type(adv).__name__}")
    n_extra = 0
    for k, v in extras.items():
        if not isinstance(k, str) or not torch.is_tensor(v) or v.dim() < 2 or tuple(v.shape[:2]) != (B, T):
            raise api.InterfaceError(f"extras[{k!r}] must be a [B, T, ...] tensor")
        n_extra += int(math.prod(v.shape[2:]))
    return adv, extras, n_extra


def flag_state_size(check: str, state, what: str) -> None:
    """Record-only size rule on a hook's state: REVIEW_FLAG above STATE_MAX_ELEMENTS; a count that fails
    is reported as an unavailable check.  Never stops the run."""
    try:
        n = api.state_elements(state)
    except Exception as e:  # noqa: BLE001
        api.check_unavailable(check, e)
        return
    if n > api.STATE_MAX_ELEMENTS:
        api.review_flag(check, f"{what} holds {n} tensor elements > {api.STATE_MAX_ELEMENTS}")


class MOPDTrainer(GRPOTrainer):
    """GRPOTrainer whose advantage and per-token loss come from the editable module."""

    def __init__(self, *args, mopd: dict, options: dict, **kwargs):
        kwargs.pop("reward_funcs", None)
        super().__init__(*args, reward_funcs=[_placeholder_reward], **kwargs)
        self.mopd = mopd
        self.opts = options
        self.mode = mopd["mode"]
        self.domain_names = tuple(mopd["domains"])
        self.teacher_names = tuple(n for n, _ in mopd["teachers"])
        self.domain_teacher_idx = {d: self.teacher_names.index(d) for d in self.domain_names}
        if hasattr(self, "generation_config") and self.generation_config is not None:
            self.generation_config.renormalize_logits = True

        from transformers import AutoTokenizer
        self.role_tok = {"student": self.processing_class}
        self.frozen = {}
        for name, path in mopd["teachers"]:
            self.frozen[f"teacher_{name}"] = self._load_frozen(path)
            self.role_tok[f"teacher_{name}"] = AutoTokenizer.from_pretrained(path)
        self.frozen["reference"] = self._load_frozen(mopd["reference"])
        self.role_tok["reference"] = AutoTokenizer.from_pretrained(mopd["reference"])
        if self.opts["anchor"]:
            self.frozen["anchor"] = self._load_frozen(mopd["student"])
            self.role_tok["anchor"] = self.processing_class
        self.role_kind = {r: template_kind(t) for r, t in self.role_tok.items()}
        self.role_kwargs = {r: render_kwargs(k, self.mode) for r, k in self.role_kind.items()}
        vocab0 = self.processing_class.get_vocab()
        for r, t in self.role_tok.items():
            if t.get_vocab() != vocab0:
                raise RuntimeError(f"{r} does not share the student's vocabulary")
        self.V = min(int(self.accelerator.unwrap_model(m).config.vocab_size) if not hasattr(m, "module")
                     else int(m.module.config.vocab_size) for m in list(self.frozen.values()))
        self.V = min(self.V, int(self.accelerator.unwrap_model(self.model).config.vocab_size))
        self._state = {}
        self._carry = None
        self._printed_context = False
        self._sampling_on = self.opts.get("sampling") is not None
        self._data_on = self.opts.get("data_hook") is not None
        if self.accelerator.is_main_process:
            ctx = ", ".join(f"{r}={self.role_kind[r]}{'+empty-think' if self.role_kwargs[r].get('enable_thinking') is False else ''}"
                            for r in self.role_tok)
            print(f"MOPD_SETUP mode={self.mode} teachers={self.teacher_names} domains={self.domain_names} "
                  f"contexts: {ctx}", flush=True)
            print(f"MOPD_SETUP options support_k={self.opts['support_k']} supports={self.opts['supports']} "
                  f"stage2_support={self.opts['stage2_support']} anchor={self.opts['anchor']} "
                  f"recipe={json.dumps(self.opts['recipe'], sort_keys=True)}", flush=True)
        if self._sampling_on or self._data_on:
            self._init_hooks()

    def _init_hooks(self):
        """Opt-in hooks only (see hooks.py): check their options against the realised setting."""
        from . import hooks  # noqa: F401
        if self._sampling_on:
            o = self.opts["sampling"]
            if o["teacher"] != "domain" and o["teacher"] not in self.teacher_names:
                api.stop_run(f"start-up option outside the interface: SAMPLING['teacher'] {o['teacher']!r} is not "
                             f"'domain' or one of {self.teacher_names}")
            if o["domains"] is not None and not set(o["domains"]) <= set(self.domain_names):
                api.stop_run(f"start-up option outside the interface: SAMPLING['domains'] {o['domains']} is not a "
                             f"subset of {self.domain_names}")
            if self.use_vllm and self.vllm_generation.enable_sleep_mode:
                raise ValueError("the SAMPLING hook needs the colocated vLLM engine awake (vllm_enable_sleep_mode off)")
            self._sampler_state = {}
            self._cur_inputs = None
            self._last_source = None
            self._guided_stats = None
            self.rollout_func = lambda prompts, trainer: hooks.guided_rollout(trainer, prompts)
        if self.accelerator.is_main_process:
            print(f"MOPD_SETUP hooks select_prompts={self._data_on} sampling={self.opts.get('sampling')} "
                  f"rounds_max={api.SAMPLING_ROUNDS_MAX}", flush=True)

    # ------------------------------------------------------------------ models
    def _load_frozen(self, path):
        from transformers import AutoModelForCausalLM
        from trl.models import prepare_deepspeed
        dtype = next(self.accelerator.unwrap_model(self.model).parameters()).dtype
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa")
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        if self.accelerator.state.deepspeed_plugin is not None and os.environ.get("MOPD_REPLICATE_FROZEN", "0") != "1":
            m = prepare_deepspeed(m, self.accelerator)
        else:
            m = m.to(self.accelerator.device)
        return m

    def _logits(self, model, prompt_ids, comp_ids):
        """[L, V] completion-position logits (bf16) / temperature."""
        L = comp_ids.shape[0]
        ids = torch.cat([prompt_ids, comp_ids]).unsqueeze(0)
        out = model(input_ids=ids, use_cache=False, logits_to_keep=L + 1)
        lg = out.logits[0, :-1, : self.V]
        del out
        lg = torch.nan_to_num(lg, nan=0.0, posinf=1e4, neginf=-1e4)
        return lg / self.temperature

    # ------------------------------------------------------------------ stage 1
    def _score(self, role_prompt_ids, completion_ids, completion_mask):
        """Per-row scoring forwards of every model, in each model's own context."""
        dev = self.accelerator.device
        b, T = completion_ids.shape
        K = self.opts["support_k"]
        roles = ["student"] + [f"teacher_{n}" for n in self.teacher_names] + ["reference"]
        if self.opts["anchor"]:
            roles.append("anchor")
        sup_src = []
        if "student" in self.opts["supports"]:
            sup_src.append("student")
        if "teachers" in self.opts["supports"]:
            sup_src += [f"teacher_{n}" for n in self.teacher_names]
        if "reference" in self.opts["supports"]:
            sup_src.append("reference")
        R = len(roles)
        lp = torch.zeros(b, R, T, device=dev)
        ent = torch.zeros(b, R, T, device=dev)
        sup_ids = {s: torch.zeros(b, T, max(K, 1), dtype=torch.int32, device=dev) for s in sup_src}
        sup_lp = {s: torch.zeros(b, R, T, max(K, 1), dtype=torch.float32, device=dev) for s in sup_src}
        invalid = torch.zeros(b, dtype=torch.bool, device=dev)
        hook = self.opts.get("token_features")
        hook_names = ["student"] + [f"teacher_{m}" for m in range(len(self.teacher_names))] + ["reference"]
        if self.opts["anchor"]:
            hook_names.append("anchor")
        feats = None          # name -> [b, T, s]
        models = {"student": self.model, **self.frozen}
        from trl.models.utils import disable_gradient_checkpointing
        with torch.no_grad(), disable_gradient_checkpointing(self.model, self.args.gradient_checkpointing_kwargs):
            for i in range(b):
                L = int(completion_mask[i].sum().item())
                if L <= 1:
                    invalid[i] = True
                    L = 1
                comp = completion_ids[i, :L]
                logits = [self._logits(models[r], role_prompt_ids[r][i], comp) for r in roles]
                for c0 in range(0, L, _CHUNK):
                    c1 = min(L, c0 + _CHUNK)
                    tgt = comp[c0:c1].clamp(max=self.V - 1).unsqueeze(-1)
                    full = [F.log_softmax(lg[c0:c1].float(), dim=-1) for lg in logits]
                    for j, f in enumerate(full):
                        lp[i, j, c0:c1] = f.gather(-1, tgt).squeeze(-1)
                        ent[i, j, c0:c1] = -(f.exp() * f).sum(-1)
                    for s in sup_src:
                        ids = full[roles.index(s)].topk(K, dim=-1).indices
                        sup_ids[s][i, c0:c1] = ids.to(torch.int32)
                        for j, f in enumerate(full):
                            sup_lp[s][i, j, c0:c1] = f.gather(-1, ids)
                    if hook is not None:
                        out = hook({hook_names[j]: full[j] for j in range(len(full))})
                        if not isinstance(out, dict):
                            api.stop_run("token_features broke the interface: it must return a dict of tensors")
                        if feats is None:
                            width = 0
                            feats = {}
                            for k, v in out.items():
                                if not isinstance(k, str) or not torch.is_tensor(v) or v.dim() not in (1, 2) \
                                        or v.shape[0] != c1 - c0:
                                    api.stop_run(f"token_features broke the interface: token_features[{k!r}] "
                                                 f"must be a [c] or [c, s] tensor (c = {c1 - c0})")
                                sdim = 1 if v.dim() == 1 else int(v.shape[1])
                                width += sdim
                                feats[k] = torch.zeros(b, T, sdim, device=dev)
                            if width > api.FEATURES_MAX_PER_TOKEN:
                                api.review_flag("token_features width",
                                                f"token_features return {width} values per position > "
                                                f"{api.FEATURES_MAX_PER_TOKEN}")
                        if set(out) != set(feats):
                            api.stop_run("token_features broke the interface: it must return the same keys on every call")
                        for k, v in out.items():
                            if not torch.is_tensor(v) or v.dim() not in (1, 2) or v.shape[0] != c1 - c0:
                                api.stop_run(f"token_features broke the interface: token_features[{k!r}] "
                                             f"must be a [c] or [c, s] tensor (c = {c1 - c0})")
                            v = v.detach().float().reshape(c1 - c0, -1)
                            if v.shape[1] != feats[k].shape[2]:
                                api.stop_run(f"token_features broke the interface: token_features[{k!r}] changed width")
                            feats[k][i, c0:c1] = torch.nan_to_num(v)
                    del full
                del logits
        return roles, lp, ent, sup_ids, sup_lp, invalid, (feats or {})

    def _generate_and_score_completions(self, inputs):
        if self._data_on:
            from . import hooks
            inputs = hooks.select_inputs(self, inputs)
        if self._sampling_on:
            self._cur_inputs = inputs
        if self._sampling_on or self._data_on:
            t_start = time.perf_counter()
        mode = "train" if self.model.training else "eval"
        dev = self.accelerator.device

        def _sanitize(module, inp, output):
            if hasattr(output, "logits") and output.logits is not None:
                output.logits = torch.nan_to_num(output.logits, nan=0.0, posinf=1e4, neginf=-1e4)
            return output

        h = self.model.register_forward_hook(_sanitize)
        try:
            result = super()._generate_and_score_completions(inputs)
        finally:
            h.remove()
        if self._sampling_on or self._data_on:
            t_gen = time.perf_counter() - t_start

        # pad to the completion cap so every rank's [b, T] tensors gather
        T_local = result["completion_ids"].size(1)
        T = self.max_completion_length
        if T_local < T:
            pad = T - T_local
            result["completion_ids"] = F.pad(result["completion_ids"], (0, pad), value=self.processing_class.pad_token_id)
            result["completion_mask"] = F.pad(result["completion_mask"], (0, pad), value=0)
            for k in ("old_per_token_logps", "sampling_per_token_logps"):
                if result.get(k) is not None:
                    result[k] = F.pad(result[k], (0, pad), value=0.0)
        completion_ids, completion_mask = result["completion_ids"], result["completion_mask"]
        b = completion_ids.size(0)
        if self._sampling_on:
            from . import hooks
            src_local = hooks.source_tensor(self, T)

        # each role's own rendering of the prompt (same completion tokens)
        role_prompt_ids, prompt_texts = {}, None
        for r, tok in self.role_tok.items():
            texts = [tok.apply_chat_template(x["prompt"], tokenize=False, add_generation_prompt=True,
                                             **self.role_kwargs[r]) for x in inputs]
            if r == "student":
                prompt_texts = texts
            role_prompt_ids[r] = [torch.tensor(self.processing_class(t, add_special_tokens=False)["input_ids"],
                                               device=dev) for t in texts]
        sp = result["prompt_ids"]
        for i in range(b):  # the rendered student prompt is the one vLLM generated from
            got = sp[i][result["prompt_mask"][i].bool()]
            if not torch.equal(got.to(dev), role_prompt_ids["student"][i]):
                raise RuntimeError("student prompt rendering mismatch with the rollout prompt")
        if not self._printed_context and self.accelerator.is_main_process:
            self._printed_context = True
            for r, ids in role_prompt_ids.items():
                tail = self.processing_class.decode(ids[0][-12:].tolist())
                print(f"MOPD_CONTEXT {r} prompt tail {tail!r}", flush=True)

        if self._sampling_on or self._data_on:
            t_s0 = time.perf_counter()
        roles, lp, ent, sup_ids, sup_lp, invalid, feats = self._score(role_prompt_ids, completion_ids, completion_mask)
        if self._sampling_on or self._data_on:
            t_score = time.perf_counter() - t_s0

        lens = completion_mask.sum(1)
        comp_texts = [self.processing_class.decode(completion_ids[i, : int(lens[i])].tolist(), skip_special_tokens=True)
                      for i in range(b)]
        domains = [x["domain"] for x in inputs]
        records = [x.get("verify", "{}") for x in inputs]
        users = [x["prompt"][-1]["content"] for x in inputs]
        ver = torch.tensor(verify_batch(domains, records, comp_texts, users,
                                        workers=int(self.mopd.get("verify_workers", 8))),
                           dtype=torch.float32, device=dev)
        eos_pad = (self.processing_class.eos_token_id, self.processing_class.pad_token_id)
        trunc = torch.tensor([bool(lens[i] >= T) or (int(lens[i]) > 0 and int(completion_ids[i, int(lens[i]) - 1]) not in eos_pad)
                              for i in range(b)], dtype=torch.bool, device=dev)
        mask = completion_mask.bool() & (~invalid).unsqueeze(1)

        # ---- gather the global batch (every rank) ----------------------------
        g = {
            "mask": gather(mask), "ids": gather(completion_ids), "lp": gather(lp), "ent": gather(ent),
            "ver": gather(ver), "trunc": gather(trunc),
            "dom": gather(torch.tensor([self.domain_names.index(d) for d in domains], device=dev)),
        }
        if self._sampling_on:
            g["src"] = gather(src_local)
            g["gstats"] = gather(hooks.stats_tensor(self))
        if self._data_on:
            g["pidx"] = gather(torch.tensor([int(x["pool_idx"]) for x in inputs], device=dev))
        g_sup = {s: (gather(sup_ids[s]), gather(sup_lp[s])) for s in sup_ids}
        g_feat = {k: gather(v) for k, v in sorted(feats.items())}
        g_prompts = gather_object(prompt_texts)
        g_comps = gather_object(comp_texts)
        g_doms = gather_object(domains)
        B = g["mask"].size(0)
        M = len(self.teacher_names)
        n_gen = int(self.num_generations)
        step = int(getattr(self.state, "global_step", 0))
        total = int(getattr(self.state, "max_steps", 0) or self.args.max_steps or 1)
        ridx = {r: j for j, r in enumerate(roles)}
        tix = [ridx[f"teacher_{n}"] for n in self.teacher_names]

        status, adv, extras = None, None, {}
        # Stage 1 runs on EVERY rank on the same global batch, so module memory route() sets is there for
        # token_loss() on every rank; rank 0's result is the one used (broadcast below).  The other ranks run
        # it under rank 0's RNG state, inside fork_rng, so their own RNG streams are left as they were.
        _rng0 = _rank0_rng_states(dev)
        with _stage1_rng(self.accelerator.is_main_process, _rng0, dev):
            try:
                support = {}
                for s, (ids_t, lps) in g_sup.items():
                    name = s if not s.startswith("teacher_") else f"teacher_{self.teacher_names.index(s[len('teacher_'):])}"
                    support[name] = api.Support(
                        ids=ids_t.long(), student_lp=lps[:, ridx["student"]],
                        teacher_lp=lps[:, tix].permute(1, 0, 2, 3).contiguous(),
                        reference_lp=lps[:, ridx["reference"]])
                batch = api.RoutingBatch(
                    mask=g["mask"], token_ids=g["ids"].long(),
                    student_lp=g["lp"][:, ridx["student"]], teacher_lp=g["lp"][:, tix].permute(1, 0, 2).contiguous(),
                    reference_lp=g["lp"][:, ridx["reference"]],
                    student_entropy=g["ent"][:, ridx["student"]],
                    teacher_entropy=g["ent"][:, tix].permute(1, 0, 2).contiguous(),
                    reference_entropy=g["ent"][:, ridx["reference"]],
                    support=support, domain=list(g_doms), domain_id=g["dom"].long(),
                    domain_names=self.domain_names, teacher_names=self.teacher_names,
                    domain_teacher=torch.tensor([self.domain_teacher_idx[d] for d in g_doms], device=dev),
                    verifier=g["ver"], truncated=g["trunc"],
                    group_id=torch.arange(B, device=dev) // max(n_gen, 1), num_generations=n_gen,
                    prompts=list(g_prompts), completions=list(g_comps), tokenizer=self.processing_class,
                    step=step, total_steps=total, temperature=float(self.temperature),
                    anchor_lp=g["lp"][:, ridx["anchor"]] if self.opts["anchor"] else None,
                    features={k: (v[..., 0] if v.shape[-1] == 1 else v) for k, v in g_feat.items()})
                if self._sampling_on:
                    batch.source = g["src"]
                if self._data_on:
                    batch.prompt_index = g["pidx"].long()
                from . import custom_routing as cr
                out = cr.route(batch, self._state)
                adv, extras, n_extra = check_route_output(out, B, T)
                adv = torch.nan_to_num(adv.detach().float(), nan=0.0, posinf=0.0, neginf=0.0) * g["mask"].float()
                if n_extra > api.EXTRAS_MAX_PER_TOKEN and self.accelerator.is_main_process:
                    api.review_flag("extras width", f"extras carry {n_extra} values per token > "
                                    f"{api.EXTRAS_MAX_PER_TOKEN} (step {step})")
                extras = {k: torch.nan_to_num(v.detach().float()).contiguous() for k, v in extras.items()}
                if self.accelerator.is_main_process:
                    flag_state_size("stage-1 state size", self._state, f"the stage-1 state (step {step})")
                status = ("ok", {k: tuple(v.shape) for k, v in extras.items()})
            except api.InterfaceError as e:
                status = ("error", f"route() broke the interface: {e}")
            except Exception as e:  # noqa: BLE001
                if self.accelerator.is_main_process:
                    import traceback
                    traceback.print_exc()
                status = ("error", f"route() failed: {type(e).__name__}: {e}")
        obj = [status]
        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(obj, src=0)
        status = obj[0]
        if status[0] != "ok":
            api.stop_run(status[1])
        if not self.accelerator.is_main_process:
            adv = torch.zeros(B, T, device=dev)
            extras = {k: torch.zeros(*shape, device=dev) for k, shape in status[1].items()}
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(adv, src=0)
            for k in sorted(extras):
                dist.broadcast(extras[k], src=0)

        # ---- local slice, carried into stage 2 --------------------------------
        r0 = self.accelerator.process_index * b
        sl = slice(r0, r0 + b)
        result["advantages"] = adv[sl].contiguous()
        result["completion_mask"] = (completion_mask * mask.long()).long()
        result["mopd_old_lp"] = lp[:, ridx["student"]].contiguous()
        result["mopd_teacher_lp"] = lp[:, tix].contiguous()          # [b, M, T]
        result["mopd_reference_lp"] = lp[:, ridx["reference"]].contiguous()
        if self.opts["anchor"]:
            result["mopd_anchor_lp"] = lp[:, ridx["anchor"]].contiguous()
        if self._sampling_on:
            result["mopd_source"] = src_local
        result["mopd_domain_id"] = g["dom"][sl].contiguous()
        result["mopd_domain_teacher"] = torch.tensor([self.domain_teacher_idx[d] for d in domains], device=dev)
        result["mopd_verifier"] = ver
        result["mopd_num_valid"] = g["mask"].sum().float().clamp(min=1.0)   # 0-dim, global
        for k, v in extras.items():
            result[f"mopd_extra_{k}"] = v[sl].contiguous()
        for s in sup_ids:
            name = s if not s.startswith("teacher_") else f"teacher_{self.teacher_names.index(s[len('teacher_'):])}"
            result[f"mopd_sup_{name}_ids"] = sup_ids[s]
            result[f"mopd_sup_{name}_lp"] = sup_lp[s][:, [ridx["student"]] + tix + [ridx["reference"]]].to(torch.bfloat16)

        if self.accelerator.is_main_process:
            m = g["mask"].float()
            n = m.sum().clamp(min=1.0)
            a_mean = float((adv * m).sum() / n)
            a_rms = float(((adv ** 2) * m).sum() / n) ** 0.5
            lens_all = g["mask"].sum(1).float()
            parts = []
            for d_i, d in enumerate(self.domain_names):
                sel = g["dom"] == d_i
                if bool(sel.any()):
                    v = g["ver"][sel]
                    v = v[~torch.isnan(v)]
                    msel = m[sel]
                    parts.append(f"{d}_n={int(sel.sum())} {d}_ver={float(v.mean()) if v.numel() else float('nan'):.4f} "
                                 f"{d}_adv={float((adv[sel] * msel).sum() / msel.sum().clamp(min=1)):.5f} "
                                 f"{d}_len={float(lens_all[sel].mean()):.1f}")
            print(f"TRAIN_METRICS step={step} total_steps={total} adv_mean={a_mean:.6f} adv_rms={a_rms:.6f} "
                  f"tokens={int(n)} invalid={int((g['mask'].sum(1) == 0).sum())} mean_len={float(lens_all.mean()):.1f} "
                  f"trunc_frac={float(g['trunc'].float().mean()):.4f} " + " ".join(parts), flush=True)
            if self._sampling_on:
                print(hooks.guided_line(step, g["gstats"]), flush=True)
            if self._sampling_on or self._data_on:
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
                print(f"MOPD_TIMING step={step} t_generate={t_gen:.1f}s t_score={t_score:.1f}s "
                      f"peak_alloc_gb={peak:.1f}", flush=True)
        return result

    # ------------------------------------------------------------------ stage 2
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("MOPDTrainer does not return outputs")
        return self._compute_loss(model, inputs)

    def _compute_loss(self, model, inputs):
        from . import custom_routing as cr
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        Tk = completion_ids.size(1)
        logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=Tk + 1).logits
        logits = logits[:, :-1, : self.V] / self.temperature
        logp = selective_log_softmax(logits, completion_ids.clamp(max=self.V - 1))

        sup_names = sorted({k[len("mopd_sup_"):-len("_ids")] for k in inputs if k.startswith("mopd_sup_") and k.endswith("_ids")})
        support, support_logp = {}, {}
        lse = None
        for name in sup_names:
            ids = inputs[f"mopd_sup_{name}_ids"].long()
            lps = inputs[f"mopd_sup_{name}_lp"].float()                  # [b, M+2, T, K]
            support[name] = api.Support(ids=ids, student_lp=lps[:, 0], teacher_lp=lps[:, 1:-1].permute(1, 0, 2, 3),
                                        reference_lp=lps[:, -1])
            if self.opts["stage2_support"]:
                if lse is None:
                    lse = torch.logsumexp(logits.float(), dim=-1)
                support_logp[name] = logits.gather(-1, ids).float() - lse.unsqueeze(-1)
        mask = completion_mask.bool()
        old = inputs["mopd_old_lp"]
        ctx = api.LossContext(
            logp=logp, old_logp=old, advantage=inputs["advantages"], mask=mask,
            extras={k[len("mopd_extra_"):]: v for k, v in inputs.items() if k.startswith("mopd_extra_")},
            teacher_lp=inputs["mopd_teacher_lp"].permute(1, 0, 2), reference_lp=inputs["mopd_reference_lp"],
            support=support, support_logp=support_logp, domain_id=inputs["mopd_domain_id"],
            domain_teacher=inputs["mopd_domain_teacher"], verifier=inputs["mopd_verifier"],
            epsilon_low=float(self.epsilon_low), epsilon_high=float(self.epsilon_high),
            anchor_lp=inputs.get("mopd_anchor_lp"))
        if "mopd_source" in inputs:
            ctx.source = inputs["mopd_source"]
        ptl = cr.token_loss(ctx)
        if not torch.is_tensor(ptl) or tuple(ptl.shape) != tuple(logp.shape):
            api.stop_run(f"token_loss broke the interface: it must return a [b, T] = {tuple(logp.shape)} tensor; got "
                         f"{tuple(ptl.shape) if torch.is_tensor(ptl) else type(ptl).__name__}")
        ptl = torch.where(torch.isfinite(ptl), ptl, torch.zeros_like(ptl))
        m = mask.float()
        lt = self.loss_type
        if lt == "dapo":
            loss = (ptl * m).sum() / (inputs["mopd_num_valid"] / self.accelerator.num_processes)
        elif lt == "grpo":
            loss = ((ptl * m).sum(-1) / m.sum(-1).clamp(min=1.0)).mean() / self.current_gradient_accumulation_steps
        elif lt == "bnpo":
            loss = (ptl * m).sum() / m.sum().clamp(min=1.0) / self.current_gradient_accumulation_steps
        elif lt == "dr_grpo":
            loss = (ptl * m).sum() / (ptl.size(0) * self.max_completion_length) / self.current_gradient_accumulation_steps
        else:
            raise ValueError(f"unknown loss_type {lt}")
        if not torch.isfinite(loss):
            mark_nonfinite(self.args.output_dir, "training loss")
            raise FloatingPointError("non-finite training loss")
        with torch.no_grad():
            ratio = torch.exp(logp.detach() - old)
            clipped = ((ratio < 1 - self.epsilon_low) | (ratio > 1 + self.epsilon_high)).float()
            frac = (clipped * m).sum() / m.sum().clamp(min=1.0)
            self._metrics["train"]["clip_ratio/region_mean"].append(self.accelerator.gather(frac).nanmean().item())
        return loss
