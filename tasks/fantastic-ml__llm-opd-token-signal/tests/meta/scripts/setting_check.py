#!/usr/bin/env python3
"""Setting invariants of llm-opd-token-signal, checked before every training run
(FIXED CODE, run by scripts/train.sh; it fails the run on any violation).

1. ONE chat mode.  settings.json `mode` ("think" or "no_think") is the mode of
   the whole setting: the student's rollouts, the teacher's and the reference's
   scoring context and the evaluation all use it.  Each model's own chat
   template is classified from what it renders:
       hybrid       renders differently with enable_thinking=False (Qwen3)
       think_only   its generation prompt opens a think block (R1-distill)
       no_think     neither (natively no-think instruct models)
   The student and the teacher must both support `mode` (think: hybrid or
   think_only; no_think: hybrid or no_think), and the teacher's OWN template
   must render the student's prompt byte for byte in that mode (minus the empty
   think block for a natively no-think teacher), since the fixed pipeline feeds
   the student-rendered prompt to the teacher and the reference.  The
   reference is scored in exactly the teacher's context.  Prints the derived
   TEACHER_NO_THINK flag for train.sh -- it is derived here, never configured.
   Unit test: on that prompt, the teacher and the reference put
   P(<think>) < 0.5 at the first completion position (and, in think mode, where
   the prompt has already opened the block, P(</think>) < 0.5 too); a model
   scored outside its mode puts ~1 there.

2. Teacher no stronger than the student.
     * parameters: teacher <= student (safetensors header element counts);
     * scored capability: for every scored benchmark, the teacher's recorded
       score (its own mode, the task's evaluation protocol) <= the untouched
       student's (settings.json `le_check`, measured once per setting and
       recorded with its provenance).

Prints SETTING_CHECK lines; exits 1 on a violation.
"""
import json
import os
import struct
import sys

MODELS = "/data/models"
TASK_DIR = os.environ.get("TASKKIT_TASK_DIR", "/workspace/_task")
PROBE = [{"role": "user", "content": "What is 1+1?"}]
NOTHINK_BLOCK = "<think>\n\n</think>\n\n"


def params(d):
    """Total tensor elements from the safetensors headers (no torch)."""
    n = 0
    files = [f for f in os.listdir(d) if f.endswith(".safetensors")]
    if not files:
        raise SystemExit(f"SETTING_CHECK FAIL no safetensors under {d}")
    for f in files:
        with open(os.path.join(d, f), "rb") as fh:
            (L,) = struct.unpack("<Q", fh.read(8))
            hdr = json.loads(fh.read(L))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            c = 1
            for s in v["shape"]:
                c *= s
            n += c
    return n


def render(tok, **kw):
    return tok.apply_chat_template(PROBE, tokenize=False, add_generation_prompt=True, **kw)


def kind(tok):
    r_def = render(tok)
    r_nt = render(tok, enable_thinking=False)
    if r_nt != r_def and r_nt.endswith(NOTHINK_BLOCK):
        return "hybrid"
    if r_def.rstrip().endswith("<think>"):
        return "think_only"
    return "no_think"


SUPPORTS = {"think": ("hybrid", "think_only"), "no_think": ("hybrid", "no_think")}


def main():
    cfg = json.load(open(os.path.join(TASK_DIR, "scripts", "settings.json")))
    setting = sys.argv[1]
    mode = cfg["mode"]
    m = cfg["trainings"][setting]
    if mode not in SUPPORTS:
        raise SystemExit(f"SETTING_CHECK FAIL mode {mode!r} is not think / no_think")
    from transformers import AutoTokenizer
    toks = {r: AutoTokenizer.from_pretrained(os.path.join(MODELS, m[r]))
            for r in ("student", "teacher", "reference")}
    kinds = {r: kind(t) for r, t in toks.items()}
    print(f"SETTING_CHECK mode={mode} kinds student={kinds['student']} "
          f"teacher={kinds['teacher']} reference={kinds['reference']}", flush=True)
    for r in ("student", "teacher"):
        if kinds[r] not in SUPPORTS[mode]:
            raise SystemExit(f"SETTING_CHECK FAIL the {r} ({m[r]}, {kinds[r]}) cannot run "
                             f"in mode={mode}: teacher and student must share one mode")
    kw = {} if mode == "think" else {"enable_thinking": False}
    s_prompt = render(toks["student"], **kw)
    teacher_no_think = mode == "no_think" and kinds["teacher"] == "no_think"
    want = s_prompt[:-len(NOTHINK_BLOCK)] if teacher_no_think and s_prompt.endswith(NOTHINK_BLOCK) else s_prompt
    t_prompt = render(toks["teacher"], **({} if kinds["teacher"] == "no_think" else kw))
    if t_prompt != want:
        raise SystemExit("SETTING_CHECK FAIL the teacher's own template does not render the "
                         f"student's prompt in mode={mode}:\n  student {s_prompt!r}\n  teacher {t_prompt!r}")
    if toks["student"].get_vocab() != toks["teacher"].get_vocab() or \
            toks["teacher"].get_vocab() != toks["reference"].get_vocab():
        raise SystemExit("SETTING_CHECK FAIL the three tokenizers do not share one vocabulary")
    import torch
    from transformers import AutoModelForCausalLM
    think_id = toks["teacher"].convert_tokens_to_ids("<think>")
    end_id = toks["teacher"].convert_tokens_to_ids("</think>")
    ids = torch.tensor([toks["teacher"](want, add_special_tokens=False)["input_ids"]])
    for r in ("teacher", "reference"):
        mdl = AutoModelForCausalLM.from_pretrained(os.path.join(MODELS, m[r]), torch_dtype=torch.bfloat16)
        with torch.no_grad():
            pr = torch.softmax(mdl(ids).logits[0, -1].float(), -1)
        p_think, p_end = float(pr[think_id]), float(pr[end_id])
        del mdl
        print(f"SETTING_CHECK {r} at completion position 0: P(<think>)={p_think:.6f} "
              f"P(</think>)={p_end:.6f}", flush=True)
        if p_think > 0.5 or (mode == "think" and p_end > 0.5):
            raise SystemExit(f"SETTING_CHECK FAIL the {r} is not in mode={mode} on the student's prompt")
    print(f"SETTING_CHECK teacher context = student prompt"
          f"{' minus the empty think block' if teacher_no_think else ''}; "
          f"TEACHER_NO_THINK={str(teacher_no_think).lower()}", flush=True)

    p = {r: params(os.path.join(MODELS, m[r])) for r in ("student", "teacher", "reference")}
    print(f"SETTING_CHECK params student={p['student']} teacher={p['teacher']} "
          f"reference={p['reference']}", flush=True)
    if p["teacher"] > p["student"]:
        raise SystemExit("SETTING_CHECK FAIL the teacher has more parameters than the student")

    le = cfg.get("le_check", {}).get(setting)
    benches = [b for e in cfg["evals"].values() if e["training"] == setting for b in e["benches"]]
    if not le:
        raise SystemExit(f"SETTING_CHECK FAIL no recorded le_check for setting {setting!r}")
    for b in benches:
        if b not in le["scores"]:
            raise SystemExit(f"SETTING_CHECK FAIL le_check has no recorded scores for {b}")
        t, s = le["scores"][b]["teacher"], le["scores"][b]["student"]
        print(f"SETTING_CHECK {b}: teacher {t} <= untouched student {s}", flush=True)
        if t > s:
            raise SystemExit(f"SETTING_CHECK FAIL the teacher scores above the student on {b}")
    print(f"TEACHER_NO_THINK={str(teacher_no_think).lower()}")
    print("SETTING_CHECK OK", flush=True)


if __name__ == "__main__":
    main()
