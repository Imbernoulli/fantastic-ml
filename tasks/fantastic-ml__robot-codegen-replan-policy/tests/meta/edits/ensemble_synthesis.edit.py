"""Baseline `ensemble_synthesis` -- CaP-Agent0 with parallel candidates + synthesis (M3 + ensemble).

Port of cap-x's `use_parallel_ensemble` (single-model) path,
`capx/llm/client.py::query_single_model_ensemble`, on top of the M3 tier: every query (initial
program and every decision) samples 9 candidates at temperatures 0.1..0.9 in parallel and a
10th call synthesises them with the repo's synthesis prompts (verbatim below, including the
REGENERATE/FINISH vote summary for decisions).  At least 5 candidates must succeed, as in the
repo (`CAPX_ENSEMBLE_MIN_OK`).  Cost: 10 model calls per turn + 1 VDM call.

M3's initial scene description is part of the tier: with `use_img_differencing: true`
`capx/envs/trial.py:278-285` asks the frozen model to describe the initial render
(`_describe_initial_scene`, :292-329, prompt verbatim) and appends "The initial state of the
environment is described as follows:\n<description>" to the task prompt before the first query,
where it stays for every later decision prompt; here `describe_initial_scene()` (one charged
call) does exactly that.
"""
from pathlib import Path

_FILE = "cap-x/capx/policy/custom_coding_policy.py"
_START = "# ============================ EDITABLE REGION START ============================"
_END = "# ============================= EDITABLE REGION END ============================="


def region_op(body: str) -> dict:
    """Line-range replace of the template's editable region (the file is created by mid_edit
    from custom_template.py next to this file, so its line numbers are fixed)."""
    lines = (Path(__file__).resolve().parent / "custom_template.py").read_text().splitlines()
    start = lines.index(_START) + 2
    end = lines.index(_END)
    assert start <= end, "empty editable region"
    return {"op": "replace", "file": _FILE, "start_line": start, "end_line": end, "content": body}

_BODY = '''\
M3_SUFFIX = ("After this code executes, you will be able to get a new observation of the "
             "environment and write new code to complete the task if needed.")
M3_TEMPLATE = """The following code blocks were just executed:
```python
{executed_code}
```
The current console stdout is:
```
{console_stdout}
```
The current console stderr is:
```
{console_stderr}
```
If there were no errors during compilation or execution, the console stderr will be empty. If there were errors, consider regenerating the code.
Please respond with EXACTLY ONE of the following:
- The word 'REGENERATE' followed immediately by new Python code in a fenced code block (```python...```) if you want to modify the code.
- The word 'FINISH' if the task appears to be complete
"""
TEMPERATURES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_OK = 5


def _strip_think(s):
    return s.rsplit("</think>", 1)[1] if s and "</think>" in s else (s or "")


def _prompt_text(messages):
    out = ""
    for m in messages:
        if m["role"] == "user":
            c = m["content"]
            out += "".join(x.get("text", "") for x in c if isinstance(x, dict)) if isinstance(c, list) else str(c)
    return out


def _synthesize(llm, prompt, candidates, is_multiturn):
    cands = "\\n\\n".join(f"--- Candidate (temp={t}) ---\\n{c}" for t, c in candidates)
    if is_multiturn:
        regen = sum(1 for _, c in candidates if "REGENERATE" in c)
        fin = sum(1 for _, c in candidates if "FINISH" in c)
        system = f"""You are synthesizing {len(candidates)} candidate responses for a multi-turn robot control task.
    DECISION ANALYSIS:
    - {regen} candidates voted REGENERATE
    - {fin} candidates voted FINISH
    SYNTHESIS RULES:
    1. Analyze critically and assume no candidate is fully correct
    2. Prefer explicit checks over assumptions
    3. Combine the best ideas from multiple candidates when appropriate
    4. If candidates disagree fundamentally, choose the more robust approach
    5. Combine best code ideas from REGENERATE candidates
    OUTPUT FORMAT (strict):
    - You may include brief reasoning first
    - Then output "REGENERATE" on its own line followed by exactly ONE fenced code block, OR output "FINISH" on its own line
    """
    else:
        system = f"""You are synthesizing {len(candidates)} candidate Python solutions into one optimal program.
    SYNTHESIS RULES:
    1. Analyze critically and assume no candidate is fully correct
    2. Prefer explicit checks over assumptions
    3. Combine the best ideas from multiple candidates when appropriate
    4. If candidates disagree fundamentally, choose the more robust approach
    OUTPUT FORMAT (strict):
    You may include reasoning before the fenced code block.
    Output ONLY ONE fenced code block (```python...```) containing the complete final solution.
    Do NOT include any other code blocks or code snippets outside this single block.
    """
    user = f"""Synthesize the best solution.
    <original_task_description>
    {_prompt_text(prompt)}
    </original_task_description>
    <candidate_solutions>
    {cands}
    </candidate_solutions>
    """
    return llm.chat([{"role": "system", "content": system},
                     {"role": "user", "content": [{"type": "text", "text": user}]}])


def _ensemble(llm, prompt, is_multiturn):
    outs = llm.chat_many(prompt, TEMPERATURES)
    cands = [(t, _strip_think(o)) for t, o in zip(TEMPERATURES, outs) if o and _strip_think(o).strip()]
    if len(cands) < MIN_OK:
        raise RuntimeError(f"ensemble: only {len(cands)}/{len(TEMPERATURES)} candidates succeeded")
    return _synthesize(llm, prompt, cands, is_multiturn)


class CustomCodingPolicy:
    """CaP-Agent0 M3 + 9-candidate ensemble with synthesis at every query."""

    def __init__(self) -> None:
        self.initial_messages = None

    def initial_program(self, messages: list[dict], llm: LLMClient, budget: Budget) -> str:
        messages[-1]["content"][0]["text"] += "\\n" + M3_SUFFIX + "\\n"
        # M3's initial scene description (trial.py, use_img_differencing): appended to the task
        # prompt before the first query and kept in it for every later decision
        description = describe_initial_scene(messages[-1]["content"][0]["text"])
        if description is not None:
            messages[-1]["content"][0]["text"] += (
                "\\n\\nThe initial state of the environment is described as follows:\\n" + description)
        self.initial_messages = [dict(m) for m in messages]
        return _ensemble(llm, messages, is_multiturn=False)

    def decide(
        self, messages: list[dict], feedback: TurnFeedback, llm: LLMClient, budget: Budget
    ) -> tuple[str, str | None]:
        if feedback.regenerations_left <= 0 or budget.remaining < len(TEMPERATURES) + 2:
            return "finish", None
        if self.initial_messages is not None:
            messages = self.initial_messages   # the prompt the initial query saw (suffix + scene)
        else:
            messages[-1]["content"][0]["text"] += "\\n" + M3_SUFFIX + "\\n"
        diff = feedback.visual_diff()
        prompt = decision_messages(messages, feedback, template=M3_TEMPLATE, visual_diff=diff)
        decision, text = parse_decision(_ensemble(llm, prompt, is_multiturn=True))
        if decision == "regenerate" and extract_code(text or ""):
            return "regenerate", text
        return "finish", None
'''

OPS = [region_op(_BODY)]
