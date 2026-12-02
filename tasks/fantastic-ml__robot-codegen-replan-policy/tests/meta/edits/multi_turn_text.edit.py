"""Baseline `multi_turn_text` -- CaP-Agent0 multi-turn with console feedback (tier M1).

Port of cap-x's `franka_robosuite_*_multiturn.yaml` cell: the task prompt carries the
multi-turn sentence; after each executed block the model receives the executed code and the
console stdout/stderr (the M1 decision template) and answers REGENERATE + code or FINISH.
No visual differencing, no ensemble.  Identical to the starter template.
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
class CustomCodingPolicy:
    """CaP-Agent0 M1: one query per turn on console feedback; REGENERATE/FINISH."""

    def initial_program(self, messages: list[dict], llm: LLMClient, budget: Budget) -> str:
        messages[-1]["content"][0]["text"] += "\\n" + MULTI_TURN_SUFFIX + "\\n"
        return llm.chat(messages)

    def decide(
        self, messages: list[dict], feedback: TurnFeedback, llm: LLMClient, budget: Budget
    ) -> tuple[str, str | None]:
        if feedback.regenerations_left <= 0:
            return "finish", None
        messages[-1]["content"][0]["text"] += "\\n" + MULTI_TURN_SUFFIX + "\\n"
        prompt = decision_messages(messages, feedback)
        decision, text = parse_decision(llm.chat(prompt))
        if decision == "regenerate" and extract_code(text or ""):
            return "regenerate", text
        return "finish", None
'''

OPS = [region_op(_BODY)]
