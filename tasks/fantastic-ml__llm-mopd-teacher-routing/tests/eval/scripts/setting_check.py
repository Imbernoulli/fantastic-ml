#!/usr/bin/env python3
"""Setting invariants of llm-mopd-teacher-routing, checked before every training
run (FIXED CODE, run by scripts/train.sh; it fails the run on any violation).

ONE chat mode.  settings.json `mode` ("no_think" or "think") is the mode of the
whole setting: the student's rollouts, every teacher's and the reference's
scoring context and the evaluation all use it.  Each model's OWN chat template
is classified from what it renders:

    hybrid       renders differently with enable_thinking=False and the
                 difference is the empty think block (Qwen3)
    think_only   its generation prompt opens a think block (R1-distill style)
    no_think     neither (natively non-thinking instruct models, e.g. *-2507)

Checks (exit 1 on any violation):
  1. every model's template kind supports `mode` (no_think: hybrid or no_think;
     think: hybrid or think_only);
  2. in `mode`, every hybrid model's own template renders the student's prompt
     byte for byte, and every natively no-think model's renders it minus the
     empty think block -- so every model scores the SAME completion tokens, each
     in its own correct context (the trainer renders each model's prompt with
     its own template; this check pins what that yields);
  3. one vocabulary for all five models;
  4. --probe (train.sh passes it): with each model on the GPU, the probability
     that its FIRST generated token is <think> under its own rendering in
     `mode` must be < 0.5 in no_think mode (a model whose template is wrong for
     the mode puts ~1 there) and > 0.5
     in think mode.

Prints SETTING_CHECK lines, then SETTING_CHECK OK.
"""
import json
import os
import sys

MODELS = os.environ.get("MOPD_MODELS_DIR", "/data/models")
TASK_DIR = os.environ.get("TASKKIT_TASK_DIR", "/workspace/_task")
NOTHINK_BLOCK = "<think>\n\n</think>\n\n"
PROBES = [
    [{"role": "user", "content": "What is 1+1?"}],
    [{"role": "user", "content": "Write a Python function that reverses a string."}],
    [{"role": "user", "content": "Describe the ocean in exactly three sentences, all in lowercase."}],
]
SUPPORTS = {"think": ("hybrid", "think_only"), "no_think": ("hybrid", "no_think")}


def render(tok, msgs, **kw):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def kind(tok):
    r_def = render(tok, PROBES[0])
    r_nt = render(tok, PROBES[0], enable_thinking=False)
    if r_nt != r_def and r_nt.endswith(NOTHINK_BLOCK):
        return "hybrid"
    if r_def.rstrip().endswith("<think>"):
        return "think_only"
    return "no_think"


def kwargs_for(k, mode):
    if k == "hybrid":
        return {"enable_thinking": mode == "think"}
    return {}


def main():
    cfg = json.load(open(os.path.join(TASK_DIR, "scripts", "settings.json")))
    mode = cfg["mode"]
    probe = "--probe" in sys.argv[1:]
    if mode not in SUPPORTS:
        raise SystemExit(f"SETTING_CHECK FAIL mode {mode!r} is not think / no_think")
    roles = {"student": cfg["student"], "reference": cfg["reference"]}
    roles.update({f"teacher_{d}": m for d, m in cfg["teachers"].items()})
    from transformers import AutoTokenizer
    toks = {r: AutoTokenizer.from_pretrained(os.path.join(MODELS, m)) for r, m in roles.items()}
    kinds = {r: kind(t) for r, t in toks.items()}
    print("SETTING_CHECK mode=" + mode + " kinds " + " ".join(f"{r}={k}" for r, k in kinds.items()), flush=True)
    for r, k in kinds.items():
        if k not in SUPPORTS[mode]:
            raise SystemExit(f"SETTING_CHECK FAIL {r} ({roles[r]}, {k} template) cannot run in mode={mode}: "
                             "the student, the teachers and the reference must share one mode")
    if mode == "no_think" and kinds["student"] != "hybrid":
        raise SystemExit("SETTING_CHECK FAIL the student must be a hybrid template in no_think mode")
    for msgs in PROBES:
        s = render(toks["student"], msgs, **kwargs_for(kinds["student"], mode))
        for r, t in toks.items():
            got = render(t, msgs, **kwargs_for(kinds[r], mode))
            want = s
            if mode == "no_think" and kinds[r] == "no_think":
                if not s.endswith(NOTHINK_BLOCK):
                    raise SystemExit("SETTING_CHECK FAIL the student's no_think prompt lacks the empty think block")
                want = s[: -len(NOTHINK_BLOCK)]
            if got != want:
                raise SystemExit(f"SETTING_CHECK FAIL {r}'s own template does not render the student's prompt "
                                 f"in mode={mode}:\n  want {want!r}\n  got  {got!r}")
    v0 = toks["student"].get_vocab()
    for r, t in toks.items():
        if t.get_vocab() != v0:
            raise SystemExit(f"SETTING_CHECK FAIL {r} does not share the student's vocabulary")
    print("SETTING_CHECK contexts: " + ", ".join(
        f"{r}={'student prompt' if kinds[r] == 'hybrid' or mode == 'think' else 'student prompt minus the empty think block'}"
        for r in toks), flush=True)

    if probe:
        import torch
        from transformers import AutoModelForCausalLM
        think_id = toks["student"].convert_tokens_to_ids("<think>")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for r, m in roles.items():
            model = AutoModelForCausalLM.from_pretrained(os.path.join(MODELS, m), torch_dtype=torch.bfloat16).to(dev).eval()
            ps = []
            for msgs in PROBES:
                txt = render(toks[r], msgs, **kwargs_for(kinds[r], mode))
                ids = toks[r](txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
                with torch.no_grad():
                    lg = model(input_ids=ids).logits[0, -1].float()
                ps.append(float(torch.softmax(lg, -1)[think_id]))
            del model
            if dev == "cuda":
                torch.cuda.empty_cache()
            pmax = max(ps)
            print(f"SETTING_CHECK {r}: P(<think> at position 0) = " + " / ".join(f"{p:.4f}" for p in ps), flush=True)
            if mode == "no_think" and pmax >= 0.5:
                raise SystemExit(f"SETTING_CHECK FAIL {r} puts {pmax:.3f} of its first-token mass on <think> in "
                                 "no_think mode: its context is not a no-think context")
            if mode == "think" and min(ps) <= 0.5 and kinds[r] == "hybrid":
                raise SystemExit(f"SETTING_CHECK FAIL {r} does not open a think block in think mode")
    print("SETTING_CHECK OK", flush=True)


if __name__ == "__main__":
    main()
