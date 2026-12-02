"""Fixed engine behind the optional hooks of the multi-teacher OPD task (READ-ONLY).

Installed next to `trainer.py`.  Nothing in
this module runs unless the editable `custom_routing.py` opts in to a hook (see
`routing_api.load_hook_options`); with every hook absent the trainer never calls into it
and the pipeline is the one described in `trainer.py`.

Two hooks, two trusted pieces of machinery.  The editable code only ever returns
small plain values (indices, integers, token ids); the loops, the model
forwards, the vLLM calls, the budgets and every check are here.  A return value outside
the interface stops the run on every process with its reason (routing_api.stop_run).

1. DATA   `select_prompts(info, state)`: which prompts of the fixed pool form each step's
          rollouts.  `select_inputs` runs it once per optimizer step on the main process,
          before any rollout of that step, and replaces the step's prompts with the
          chosen ones on every rank.  The number of rollouts per step, the step count
          and the pool are not touched.

2. SAMPLING  `SAMPLING` + `draft_decision(view, sstate)`: the teacher taking part in the
          generation of the student's rollouts, as a chunked draft-verify loop
          (`guided_rollout`).  Per round the student drafts a chunk with the same vLLM
          engine the pipeline always uses, the harness computes the FULL-vocabulary
          log-probabilities of the student and of the row's guide teacher at every
          drafted position, and the editable code decides how many drafted tokens to
          keep and whether to put ONE replacement token after them.  At most
          `routing_api.SAMPLING_ROUNDS_MAX` rounds are guided per rollout and step; the
          student then always finishes the answer on its own (no hook can truncate a
          rollout, so the rule verifiers see complete answers).  Every replacement
          token is recorded: `batch.source` / `ctx.source` mark it.

ZeRO-3 note.  The student and every frozen model are partitioned across the ranks, so a
forward is a collective: every rank must call the same models in the same order.  The
guided loop therefore keeps its rounds in lockstep (one all-reduce per round carries the
"any rank still guided", the per-teacher row counts and an error flag), and a rank with
nothing to do in a round feeds a dummy row.
"""
from __future__ import annotations

import time
import traceback
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from accelerate.utils import gather_object

from . import routing_api as api


def _dist_on() -> bool:
    return dist.is_available() and dist.is_initialized()


def _all_reduce(vec: torch.Tensor, op) -> torch.Tensor:
    if _dist_on():
        dist.all_reduce(vec, op=op)
    return vec


# ============================================================================ 1. DATA
def pool_view(trainer) -> api.PoolView:
    pv = getattr(trainer, "_pool_view", None)
    if pv is None:
        pv = trainer._pool_view = api.PoolView(trainer.train_dataset, trainer.domain_names)
    return pv


def select_inputs(trainer, inputs: list) -> list:
    """Replace this step's prompts by the ones `select_prompts` chose (every rank)."""
    acc = trainer.accelerator
    b = len(inputs)
    n_gen = max(int(trainer.num_generations), 1)
    default_local = [int(x["pool_idx"]) for x in inputs]
    default_global = gather_object(default_local)
    B = len(default_global)
    P = B // n_gen
    status = None
    if acc.is_main_process:
        try:
            step = int(getattr(trainer.state, "global_step", 0))
            total = int(getattr(trainer.state, "max_steps", 0) or trainer.args.max_steps or 1)
            pool = pool_view(trainer)
            info = api.DataInfo(
                step=step, total_steps=total, num_prompts=P, num_generations=n_gen, rollouts_per_step=B,
                pool=pool, default_indices=[default_global[g * n_gen] for g in range(P)],
                domain_names=trainer.domain_names, teacher_names=trainer.teacher_names)
            chosen = api.check_prompt_selection(trainer.opts["data_hook"](info, trainer._state), P, pool.size)
            from .trainer import flag_state_size
            flag_state_size("stage-1 state size", trainer._state, f"the stage-1 state after select_prompts (step {step})")
            status = ("ok", chosen)
        except api.InterfaceError as e:
            status = ("error", f"select_prompts() broke the interface: {e}")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            status = ("error", f"select_prompts() failed: {type(e).__name__}: {e}")
    obj = [status]
    if _dist_on():
        dist.broadcast_object_list(obj, src=0)
    status = obj[0]
    if status[0] != "ok":
        api.stop_run(status[1])
    chosen = status[1]
    r0 = acc.process_index * b
    rows = [chosen[g // n_gen] for g in range(r0, r0 + b)]
    new_inputs = []
    for i in rows:
        ex = trainer.train_dataset[int(i)]
        new_inputs.append({k: ex[k] for k in inputs[0]})
    return new_inputs


# ============================================================================ 2. SAMPLING
class _Stats:
    """Per-step accounting of the guided loop (printed by the trainer on the main process)."""

    def __init__(self):
        self.t = {"draft": 0.0, "student": 0.0, "teacher": 0.0, "decide": 0.0, "finish": 0.0}
        self.rounds = 0           # lockstep rounds executed
        self.rows = 0
        self.guided_rows = 0
        self.replaced = 0
        self.kept = 0
        self.released = 0         # rows that left the guided loop before finishing
        self.finished_guided = 0  # rows whose answer ended inside the guided loop


def _fwd_ctx(trainer):
    from trl.models.utils import disable_gradient_checkpointing
    return disable_gradient_checkpointing(trainer.model, trainer.args.gradient_checkpointing_kwargs)


def _chunk_logprobs(trainer, model, seqs: List[torch.Tensor], keep_last: int) -> torch.Tensor:
    """[n, keep_last, V] full-vocabulary log-probabilities (rollout temperature) at the last
    `keep_last` positions of each sequence.  Sequences are LEFT-padded so that every row's
    last positions line up; positions are numbered from each row's first real token, i.e. the
    same numbers an unpadded forward uses.  `seqs` may be empty (a rank with no rows this
    round): a dummy row is fed so the collective forward still happens, and None is returned."""
    dev = trainer.accelerator.device
    pad = trainer._tokenizer.pad_token_id
    if not seqs:
        ids = torch.full((1, 2), int(pad), dtype=torch.long, device=dev)
        mask = torch.ones_like(ids)
        pos = torch.arange(2, device=dev).unsqueeze(0)
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
        del out
        return None
    n = len(seqs)
    L = max(int(s.numel()) for s in seqs)
    ids = torch.full((n, L), int(pad), dtype=torch.long, device=dev)
    mask = torch.zeros((n, L), dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        ids[i, L - s.numel():] = s.to(dev)
        mask[i, L - s.numel():] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=keep_last)
    lg = out.logits[:, -keep_last:, : trainer.V]
    del out
    lg = torch.nan_to_num(lg, nan=0.0, posinf=1e4, neginf=-1e4)
    return F.log_softmax(lg.float() / trainer.temperature, dim=-1)


def _vllm_draft(trainer, seqs: List[List[int]], max_new: List[int]) -> List[List[int]]:
    """Student continuation of each sequence by up to max_new[i] tokens (stock vLLM, the
    pipeline's own engine and sampling settings; prefix caching makes a re-entry cheap)."""
    from vllm import SamplingParams
    g = trainer.vllm_generation
    sps = []
    for m in max_new:
        kw = {"n": 1, "repetition_penalty": g.repetition_penalty, "temperature": g.temperature, "top_p": g.top_p,
              "top_k": g.top_k, "min_p": 0.0 if g.min_p is None else g.min_p, "max_tokens": int(m)}
        kw.update(g.generation_kwargs)
        kw["max_tokens"] = int(m)
        sps.append(SamplingParams(**kw))
    outs = g.llm.generate([{"prompt_token_ids": s} for s in seqs], sampling_params=sps, use_tqdm=False)
    return [list(o.outputs[0].token_ids) for o in outs]


def _hf_draft(trainer, seqs: List[List[int]], max_new: List[int]) -> List[List[int]]:
    """Fallback for use_vllm=False (CPU tests): the pipeline's HF generation."""
    from trl.models import unwrap_model_for_generation
    from trl.trainer.utils import pad
    dev = trainer.accelerator.device
    tensors = [torch.tensor(s) for s in seqs]
    ids = pad(tensors, padding_value=trainer._tokenizer.pad_token_id, padding_side="left")
    am = pad([torch.ones_like(t) for t in tensors], padding_value=0, padding_side="left")
    with (unwrap_model_for_generation(trainer.model_wrapped, trainer.accelerator,
                                      gather_deepspeed3_params=trainer.args.ds3_gather_for_generation,
                                      generation_kwargs=trainer.generation_kwargs) as m, torch.no_grad()):
        out = m.generate(input_ids=ids.to(dev), attention_mask=am.to(dev), generation_config=trainer.generation_config,
                         max_new_tokens=int(max(max_new)))
    gen = out[:, ids.shape[1]:].cpu().tolist()
    eos = trainer._tokenizer.eos_token_id
    res = []
    for g, mx in zip(gen, max_new):
        g = g[:mx]
        if eos in g:
            g = g[: g.index(eos) + 1]
        res.append(g)
    return res


def guided_rollout(trainer, prompts: list) -> dict:
    """TRL `rollout_func`: the chunked draft-verify loop (see the module docstring)."""
    opts = trainer.opts["sampling"]
    hook = trainer.opts["draft_hook"]
    C = int(opts["chunk"])
    R = api.SAMPLING_ROUNDS_MAX
    acc = trainer.accelerator
    dev = acc.device
    tok = trainer._tokenizer
    eos = tok.eos_token_id
    cap = int(trainer.max_completion_length)
    n = len(prompts)
    inputs = trainer._cur_inputs
    domains = [x["domain"] for x in inputs]
    M = len(trainer.teacher_names)
    step = int(getattr(trainer.state, "global_step", 0))
    total = int(getattr(trainer.state, "max_steps", 0) or trainer.args.max_steps or 1)
    st = _Stats()
    st.rows = n

    prompt_ids, _, _ = trainer._tokenize_prompts(prompts)
    guide = [-1] * n                                    # guide teacher index per row, -1 = unguided
    allowed = opts.get("domains")
    for i, d in enumerate(domains):
        if allowed is not None and d not in allowed:
            continue
        t = opts["teacher"]
        guide[i] = trainer.domain_teacher_idx[d] if t == "domain" else trainer.teacher_names.index(t)
    st.guided_rows = sum(1 for g in guide if g >= 0)

    # each guide teacher's own rendering of the prompt (same completion tokens, its own context)
    tprompt: Dict[int, Dict[int, List[int]]] = {m: {} for m in range(M)}
    for i in range(n):
        m = guide[i]
        if m < 0:
            continue
        role = f"teacher_{trainer.teacher_names[m]}"
        text = trainer.role_tok[role].apply_chat_template(prompts[i], tokenize=False, add_generation_prompt=True,
                                                          **trainer.role_kwargs[role])
        tprompt[m][i] = trainer.processing_class(text, add_special_tokens=False)["input_ids"]
    prompt_texts = None

    prefix: List[List[int]] = [[] for _ in range(n)]
    source: List[List[int]] = [[] for _ in range(n)]
    done = [False] * n
    guided = [g >= 0 for g in guide]
    rounds = [0] * n
    draft_fn = _vllm_draft if trainer.use_vllm else _hf_draft
    sstate = trainer._sampler_state

    for rnd in range(R):
        act = [i for i in range(n) if guided[i] and not done[i]]
        cnt = torch.zeros(1 + M, device=dev)
        cnt[0] = float(len(act))
        for i in act:
            cnt[1 + guide[i]] += 1.0
        _all_reduce(cnt, dist.ReduceOp.SUM)
        if float(cnt[0]) == 0.0:
            break
        st.rounds += 1

        # ---- 1. the student drafts a chunk per active row (stock vLLM, local rows only)
        t0 = time.perf_counter()
        drafts: Dict[int, List[int]] = {}
        if act:
            mx = [min(C, cap - len(prefix[i])) for i in act]
            outs = draft_fn(trainer, [list(prompt_ids[i]) + prefix[i] for i in act], mx)
            for i, d in zip(act, outs):
                drafts[i] = d
        st.t["draft"] += time.perf_counter() - t0

        # ---- 2. full-vocabulary log-probs of the chunk: the student, then every needed guide teacher
        t0 = time.perf_counter()
        seq_s = [torch.tensor(list(prompt_ids[i]) + prefix[i] + drafts[i]) for i in act]
        kmax = max([len(drafts[i]) for i in act] + [1]) + 1
        with torch.no_grad(), _fwd_ctx(trainer):
            S = _chunk_logprobs(trainer, trainer.model, seq_s, kmax if act else 1)
        st.t["student"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        TL: Dict[int, tuple] = {}                       # teacher index -> (rows, [n_m, K_m, V])
        for m in range(M):
            if float(cnt[1 + m]) == 0.0:
                continue
            rows_m = [i for i in act if guide[i] == m]
            km = max([len(drafts[i]) for i in rows_m] + [1]) + 1
            seqs = [torch.tensor(tprompt[m][i] + prefix[i] + drafts[i]) for i in rows_m]
            with torch.no_grad():
                T_m = _chunk_logprobs(trainer, trainer.frozen[f"teacher_{trainer.teacher_names[m]}"], seqs,
                                      km if rows_m else 1)
            TL[m] = (rows_m, T_m)
        st.t["teacher"] += time.perf_counter() - t0

        # ---- 3. the editable decision per row (errors are synchronised, never left to hang a collective)
        t0 = time.perf_counter()
        decisions: Dict[int, tuple] = {}
        err = None
        pos_s = {i: k for k, i in enumerate(act)}
        for i in act:
            try:
                d = drafts[i]
                c = len(d)
                if c < 1:
                    raise RuntimeError("the student drafted no token")
                m = guide[i]
                rows_m, T_m = TL[m]
                if prompt_texts is None:
                    prompt_texts = {}
                if i not in prompt_texts:
                    prompt_texts[i] = tok.decode(prompt_ids[i], skip_special_tokens=False)
                view = api.DraftView(
                    row=i, step=step, total_steps=total, round=rnd, rounds_left=R - 1 - rnd,
                    domain=domains[i], domain_id=trainer.domain_names.index(domains[i]),
                    teacher=m, teacher_name=trainer.teacher_names[m], max_new=cap - len(prefix[i]),
                    prompt=prompt_texts[i],
                    prefix_ids=torch.tensor(prefix[i], dtype=torch.long, device=dev),
                    draft=torch.tensor(d, dtype=torch.long, device=dev),
                    student_lp=S[pos_s[i], S.shape[1] - (c + 1):],
                    teacher_lp=T_m[rows_m.index(i), T_m.shape[1] - (c + 1):],
                    tokenizer=tok, temperature=float(trainer.temperature))
                decisions[i] = api.check_decision(hook(view, sstate), c, trainer.V)
            except api.InterfaceError as e:
                err = f"draft_decision() broke the interface: {e}"
                break
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                err = f"draft_decision() failed: {type(e).__name__}: {e}"
                break
        flag = torch.tensor([1.0 if err else 0.0], device=dev)
        _all_reduce(flag, dist.ReduceOp.MAX)
        if float(flag[0]) > 0.0:
            api.stop_run(err or "draft_decision() failed on another process")
        st.t["decide"] += time.perf_counter() - t0
        del S, TL

        # ---- 4. apply the decisions
        for i in act:
            keep, repl, rel = decisions[i]
            new = list(drafts[i][:keep])
            src = [0] * len(new)
            if repl is not None:
                new.append(int(repl))
                src.append(1)
            if eos in new:
                cut = new.index(eos) + 1
                new, src = new[:cut], src[:cut]
                done[i] = True
            room = cap - len(prefix[i])
            if len(new) >= room:
                new, src = new[:room], src[:room]
                done[i] = True
            prefix[i] += new
            source[i] += src
            st.kept += sum(1 for s in src if s == 0)
            st.replaced += sum(1 for s in src if s == 1)
            rounds[i] += 1
            if done[i]:
                st.finished_guided += 1
                guided[i] = False
            elif rel or rounds[i] >= R:
                st.released += 1
                guided[i] = False

    # ---- 5. the student finishes every unfinished answer on its own, in one call
    t0 = time.perf_counter()
    rest = [i for i in range(n) if not done[i]]
    if rest:
        outs = draft_fn(trainer, [list(prompt_ids[i]) + prefix[i] for i in rest], [cap - len(prefix[i]) for i in rest])
        for i, d in zip(rest, outs):
            prefix[i] += d
            source[i] += [0] * len(d)
    st.t["finish"] += time.perf_counter() - t0

    # the per-process scratch dict has the same size rule as stage 1's state: recorded, not enforced
    # (each process flags its own; no collective)
    from .trainer import flag_state_size
    flag_state_size("sampling state size", sstate,
                    f"the sampling state on process {acc.process_index} (step {step})")

    trainer._last_source = source
    trainer._guided_stats = st
    trainer._guided_rounds = rounds
    return {"prompt_ids": [list(p) for p in prompt_ids], "completion_ids": prefix, "logprobs": None}


def source_tensor(trainer, T: int) -> torch.Tensor:
    """[b, T] long: 0 = student token, 1 = replacement token, 0 on padding."""
    dev = trainer.accelerator.device
    rows = trainer._last_source
    out = torch.zeros(len(rows), T, dtype=torch.long, device=dev)
    for i, s in enumerate(rows):
        if s:
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
    return out


_STAT_FIELDS = ("rows", "guided_rows", "rounds", "row_rounds", "kept", "replaced", "released", "finished_in_loop",
                "t_draft", "t_student", "t_teacher", "t_decide", "t_finish")


def stats_tensor(trainer) -> torch.Tensor:
    """This process's guided-loop numbers of the step, one float per _STAT_FIELDS entry (to be gathered)."""
    st: _Stats = trainer._guided_stats
    v = [st.rows, st.guided_rows, st.rounds, sum(trainer._guided_rounds), st.kept, st.replaced, st.released,
         st.finished_guided] + [st.t[k] for k in ("draft", "student", "teacher", "decide", "finish")]
    return torch.tensor(v, dtype=torch.float32, device=trainer.accelerator.device)


def guided_line(step: int, gathered: torch.Tensor) -> str:
    """One MOPD_GUIDED line for the step from every process's gathered numbers: counts are summed over
    processes, times are the slowest process's (the processes run in lockstep)."""
    a = gathered.reshape(-1, len(_STAT_FIELDS)).float().cpu()
    f = {k: i for i, k in enumerate(_STAT_FIELDS)}
    tot = lambda k: float(a[:, f[k]].sum())  # noqa: E731
    mx = lambda k: float(a[:, f[k]].max())   # noqa: E731
    g = max(tot("guided_rows"), 1.0)
    return (f"MOPD_GUIDED step={step} guided_rows={int(tot('guided_rows'))}/{int(tot('rows'))} "
            f"rounds_max={int(mx('rounds'))} rounds_per_guided_row={tot('row_rounds') / g:.2f} "
            f"kept={int(tot('kept'))} replaced={int(tot('replaced'))} released={int(tot('released'))} "
            f"finished_in_loop={int(tot('finished_in_loop'))} "
            + " ".join(f"{k}={mx(k):.2f}s" for k in _STAT_FIELDS if k.startswith("t_")))
