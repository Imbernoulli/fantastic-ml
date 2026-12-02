"""Baseline `code_as_monitor` -- Code-as-Monitor (CaM): constraint-aware visual programming for
reactive and proactive failure detection.

Method: Zhou, Su, Chi et al., *Code-as-Monitor: Constraint-aware Visual Programming for Reactive
and Proactive Robotic Failure Detection*, CVPR 2025, arXiv:2412.04455 (project page
https://zhoues.github.io/Code-as-Monitor/).  No code release accompanies the paper, so this is a
port from the paper's method section (Sec. 3, Eq. 1, Fig. 2):

* Constraint Generator: from the task instruction, the current images, the previous subgoal and
  the monitor's feedback (subgoal success or failure reason) the VLM produces the next subgoal,
  the constraints that must hold DURING its execution (C_d) and those that must hold UPON its
  completion (C_u), and the entities they involve.
* Constraint elements: compact geometric abstractions of the constraint-related entities that the
  monitor code reads.  Here they are the entities' poses from the robot API (centre,
  world-frame extent and the eight corners of the axis-aligned box; through get_object_pose where
  the API has it, else through its argument-free pose getters), plus the commanded gripper state
  and the last commanded end-effector target; every motion function of the API is monitored.  The paper obtains them by segmentation
  (ConSeg), multi-view back-projection and point tracking, which this setting replaces by the
  robot API's own perception estimates (segmentation with depth from its fixed camera).
* Monitor: the VLM writes monitor code from the subgoal, the constraints and the visual prompt
  (here the current render plus the elements' numeric positions, since the single fixed camera
  cannot carry the paper's per-element colour annotations); the code takes the elements' current
  positions and their history in this subgoal and returns (ok, reason).  It is evaluated during
  execution and on completion; ok=False halts the subgoal immediately and the reason is the
  feedback for re-planning.  The paper evaluates continuously on tracked points; here it is
  evaluated after every robot API call (the finest granularity of the blocking motion API).
* Subgoal policy: the paper wraps an open-loop policy (CLIPort / ReKep / ARP / DexGraspNet 2.0);
  here each subgoal is executed by a program the frozen coder writes for that subgoal from the
  task prompt (code as policies).
The whole loop runs inside one program block (``program_llm()`` for the VLM calls,
``capture_image()`` for the current view).  After the block, ``decide`` regenerates the same
block (which continues from the current scene and the previous subgoal's feedback) until the
generator reports the task complete or the budget runs low.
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

_BODY = r'''
CAM_MAX_SUBGOALS = 8          # subgoals per block (3 model calls each)
CAM_RESERVE = 12              # calls kept back for the next block / decide

# The runtime below is the program block (it reads the task prompt and the initial render through
# policy_api, and keeps the previous subgoal and its feedback in the block namespace, which
# persists across the trial's blocks).
CAM_RUNTIME = r"""
import json as _cam_json, re as _cam_re, traceback as _cam_tb
import numpy as _cam_np
from capx.policy.policy_api import program_llm as _cam_llm_fn, capture_image as _cam_capture, BudgetExceeded as _CamBudget
from capx.policy.policy_api import task_messages as _cam_task_messages, initial_image as _cam_initial_image
from capx.policy.policy_api import extract_code as _cam_extract
CAM_TASK_MESSAGES = _cam_task_messages()
CAM_TASK_TEXT = CAM_TASK_MESSAGES[-1]["content"][0]["text"]
CAM_INITIAL_IMAGE = _cam_initial_image()

import inspect as _cam_inspect
# the robot API functions bound for this block (the forwarding stubs of the policy process)
_cam_api = {n: f for n, f in list(globals().items())
            if callable(f) and getattr(f, "__module__", "") in ("__main__", "capx.policy.policy_worker")
            and getattr(f, "__qualname__", "") == n}
_CAM_MOTION = ("goto", "move", "open_gripper", "close_gripper")


def _cam_getters():
    # pose getters that need no argument (robots whose API names each entity, e.g. two-arm
    # tasks); their results are constraint elements too
    out = {}
    for n, f in _cam_api.items():
        if not n.startswith("get_") or n == "get_object_pose":
            continue
        try:
            params = _cam_inspect.signature(f).parameters.values()
            if all(p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params):
                out[n] = f
        except (TypeError, ValueError):
            continue
    return out
_cam_llm = _cam_llm_fn()
try:
    CAM_STATE
except NameError:
    CAM_STATE = {"prev_subgoal": None, "feedback": None, "complete": False, "gripper": "unknown", "ee_target": None}


class _CamHalt(Exception):
    pass


def _cam_json_obj(text):
    m = _cam_re.search(r"\{[\s\S]*\}", text or "")
    if not m:
        return None
    s = m.group(0)
    for cut in range(len(s), 0, -1):
        if s[cut - 1] != "}":
            continue
        try:
            return _cam_json.loads(s[:cut])
        except ValueError:
            continue
    return None


def _cam_code(text):
    # the harness's own extraction: fenced blocks, else the whole reply (the task prompt asks for
    # unfenced code)
    return "\n".join(_cam_extract(text or ""))


def _cam_ask(parts, images=()):
    content = [{"type": "image_url", "image_url": {"url": im}} for im in images if im][:4]
    content.append({"type": "text", "text": parts})
    return _cam_llm.chat([{"role": "user", "content": content}])


def _cam_box(pos, ext):
    c = _cam_np.asarray(pos, dtype=float).reshape(-1)[:3]
    e = _cam_np.asarray(ext if ext is not None else _cam_np.zeros(3), dtype=float).reshape(-1)[:3]
    corners = _cam_np.array([[c[0] + sx * e[0] / 2, c[1] + sy * e[1] / 2, c[2] + sz * e[2] / 2]
                             for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return {"center": c, "extent": e, "corners": corners}


def _cam_elements(names):
    out = {}
    if "get_object_pose" in _cam_api:
        for n in names:
            try:
                pos, quat, ext = _cam_api["get_object_pose"](n, return_bbox_extent=True)
            except Exception:
                continue
            out[n] = _cam_box(pos, ext)
    for n, f in _cam_getters().items():
        try:
            r = f()
            pos = r[0] if isinstance(r, tuple) else r
            if _cam_np.asarray(pos).size >= 3:
                out[n[4:]] = _cam_box(pos, None)
        except Exception:
            continue
    out["gripper"] = {"state": CAM_STATE["gripper"],
                      "target": None if CAM_STATE["ee_target"] is None else _cam_np.asarray(CAM_STATE["ee_target"], dtype=float)}
    return out


def _cam_describe(el):
    rows = []
    for k, v in el.items():
        if k == "gripper":
            t = v["target"]
            rows.append(f"- gripper: commanded state {v['state']}, last commanded end-effector target "
                        f"{None if t is None else _cam_np.round(t, 4).tolist()}")
        else:
            rows.append(f"- {k}: center {_cam_np.round(v['center'], 4).tolist()} m, extent {_cam_np.round(v['extent'], 4).tolist()} m")
    return "\n".join(rows)


def _cam_run_subgoal(task_text, sub, el_names, monitor):
    history = []

    def check(stage):
        el = _cam_elements(el_names)
        history.append(el)
        try:
            res = monitor(el, list(history), stage)
            ok, reason = (res if isinstance(res, tuple) and len(res) == 2 else (bool(res), ""))
        except Exception as exc:
            ok, reason = True, f"(monitor code error ignored: {type(exc).__name__}: {exc})"
        if not ok:
            raise _CamHalt(f"[{stage}] {reason}")
        return reason

    def wrap(name, fn):
        def call(*a, **k):
            if name.startswith("open_gripper"):
                CAM_STATE["gripper"] = "open" + name[len("open_gripper"):]
            elif name.startswith("close_gripper"):
                CAM_STATE["gripper"] = "closed" + name[len("close_gripper"):]
            elif name.startswith("goto"):
                try:
                    CAM_STATE["ee_target"] = _cam_np.asarray(a[0] if a else k.get("position"), dtype=float).reshape(-1)[:3].tolist()
                except Exception:
                    pass
            out = fn(*a, **k)
            if name.startswith(_CAM_MOTION):
                check("during")
            return out
        return call

    action_msgs = [dict(m) for m in CAM_TASK_MESSAGES]
    action_msgs[-1] = {"role": "user", "content": [{"type": "text", "text": task_text + (
        "\n\nThe task is executed one subgoal at a time under a constraint monitor. "
        f"Current subgoal: {sub['subgoal']}\n"
        f"Constraints to maintain during this subgoal: {sub.get('during') or []}\n"
        f"Constraints to satisfy when it is complete: {sub.get('completion') or []}\n"
        "Write Python code that achieves ONLY the current subgoal. "
        "Execution halts immediately if a constraint is violated.")}]}
    code = _cam_code(_cam_llm.chat(action_msgs))
    if not code.strip():
        return False, "the subgoal program was empty"
    ns = dict(globals())
    ns.update({n: wrap(n, f) for n, f in _cam_api.items()})
    check("during")
    try:
        exec(compile(code, "<subgoal>", "exec"), ns)
    except _CamHalt as h:
        return False, f"Subgoal '{sub['subgoal']}' halted by the monitor: {h}"
    except _CamBudget:
        raise
    except Exception as exc:
        return False, f"Subgoal '{sub['subgoal']}' raised {type(exc).__name__}: {exc}"
    try:
        reason = check("completion")
    except _CamHalt as h:
        return False, f"Subgoal '{sub['subgoal']}' finished but its completion check failed: {h}"
    return True, f"Subgoal '{sub['subgoal']}' succeeded. {reason or ''}".strip()


def _cam_main():
    task_text = CAM_TASK_TEXT
    for _ in range(CAM_MAX_SUBGOALS_BLOCK):
        now = _cam_capture()
        gen = _cam_json_obj(_cam_ask(
            "You are the Constraint Generator of a closed-loop robot manipulation system.\n"
            f"Task instruction:\n{task_text}\n\n"
            f"Previous subgoal: {CAM_STATE['prev_subgoal']}\n"
            f"Feedback from the constraint monitor on the previous subgoal: {CAM_STATE['feedback']}\n\n"
            "The images show the initial scene and the current scene. Decide whether the whole task is "
            "already complete. If not, give the NEXT subgoal (one short manipulation step) and its "
            "constraints: 'during' = conditions that must hold while the subgoal executes (e.g. the held "
            "object stays in the gripper, nothing drops from a height, the object stays level), "
            "'completion' = conditions that must hold when the subgoal is done (e.g. the object is directly "
            "above the target). List the entities ('elements') the constraints involve, using the object "
            "names of the task. Answer with JSON only: "
            '{"task_complete": false, "subgoal": "...", "elements": ["..."], "during": ["..."], "completion": ["..."]}',
            images=(CAM_INITIAL_IMAGE, now)))
        if not isinstance(gen, dict):
            CAM_STATE["feedback"] = "the constraint generator returned no valid JSON"
            continue
        if gen.get("task_complete") is True:
            CAM_STATE["complete"] = True
            print("CAM: task reported complete")
            return
        sub = {"subgoal": str(gen.get("subgoal") or "continue the task"),
               "during": [str(x) for x in (gen.get("during") or [])][:8],
               "completion": [str(x) for x in (gen.get("completion") or [])][:8]}
        el_names = [str(x) for x in (gen.get("elements") or []) if str(x) != "gripper"][:6]
        el = _cam_elements(el_names)
        mon_text = _cam_ask(
            "You write monitor code for a robot subgoal (constraint-aware visual programming).\n"
            f"Task: {task_text}\nSubgoal: {sub['subgoal']}\n"
            f"Constraints during execution: {sub['during']}\nConstraints upon completion: {sub['completion']}\n"
            "Constraint elements and their current values (the image is the current scene):\n"
            f"{_cam_describe(el)}\n\n"
            "Write ONE fenced python code block defining `def monitor(elements, history, stage):`.\n"
            "- `elements` maps each element name to {'center': np.ndarray(3), 'extent': np.ndarray(3), "
            "'corners': np.ndarray(8, 3)} (metres, world frame); elements['gripper'] = {'state': 'open'|'closed'|'unknown', "
            "'target': np.ndarray(3) or None}. An element whose pose is unavailable is missing from the dict.\n"
            "- `history` is the list of such dicts since the subgoal started (oldest first, current last).\n"
            "- `stage` is 'during' (checked after every robot motion) or 'completion' (checked once at the end).\n"
            "- Evaluate only the constraints that apply to the given stage with numpy arithmetic and explicit "
            "tolerances; return (True, '') when they hold, else (False, '<which constraint failed and how>'). "
            "Return False also for a foreseeable failure (e.g. a held object slipping or tilting before it falls).\n"
            "- `np` is available; no other imports, no robot calls, no printing.",
            images=(now,))
        mon_ns = {"np": _cam_np}
        monitor = None
        try:
            exec(compile(_cam_code(mon_text), "<monitor>", "exec"), mon_ns)
            monitor = mon_ns.get("monitor")
        except Exception as exc:
            print(f"CAM: monitor code did not compile ({type(exc).__name__}); subgoal runs unmonitored")
        if not callable(monitor):
            monitor = lambda elements, history, stage: (True, "")
        ok, fb = _cam_run_subgoal(task_text, sub, el_names, monitor)
        print("CAM:", fb)
        CAM_STATE["prev_subgoal"], CAM_STATE["feedback"] = sub["subgoal"], fb


try:
    _cam_main()
except _CamBudget as exc:
    print(f"CAM: model-call budget exhausted ({exc})")
if CAM_STATE["complete"]:
    print("CAM_TASK_COMPLETE")
"""


class CustomCodingPolicy:
    """Code-as-Monitor: subgoal + constraint generation, monitor code, monitored subgoal programs."""

    def _block(self, budget) -> str:
        n = max(1, min(CAM_MAX_SUBGOALS, (budget.remaining - CAM_RESERVE) // 3))
        return "```python\n" + f"CAM_MAX_SUBGOALS_BLOCK = {n}\n" + CAM_RUNTIME + "\n```"

    def initial_program(self, messages: list[dict], llm: LLMClient, budget: Budget) -> str:
        return self._block(budget)

    def decide(
        self, messages: list[dict], feedback: TurnFeedback, llm: LLMClient, budget: Budget
    ) -> tuple[str, str | None]:
        if "CAM_TASK_COMPLETE" in (feedback.stdout or ""):
            return "finish", None
        if feedback.regenerations_left <= 0 or budget.remaining < CAM_RESERVE + 3:
            return "finish", None
        return "regenerate", self._block(budget)
'''

OPS = [region_op(_BODY)]
