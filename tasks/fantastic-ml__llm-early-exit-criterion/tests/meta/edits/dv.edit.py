"""Draft & Verify (Zhang et al., ACL 2024, arXiv:2309.08168).























"""
_FILE = "layerskip-ee-lab/mlsee/draft_policy.py"

_CONTENT = '''EXIT_LAYER = 3
D_MAX = 18
BETA_1, BETA_2, ALPHA, EPS = 0.5, 0.9, 0.8, 0.01


def calibrate(cal, n_layers, seed, simulate):
    return {"AR": 0.0, "cs": 0.6}


def begin(prompt, state):
    state["matches"] = 0
    state["drafted"] = 0


def plan(state, ops):
    return {"exit": EXIT_LAYER, "max_draft": D_MAX, "feedback": True}


def step(feat, state):
    p = float(np.exp(np.float64(feat["top_val"][0, 0]) - np.float64(feat["lse"][0])))
    return not (p < state["cs"])


def tree(steps, state):
    raise NotImplementedError


def observe(result, state):
    state["matches"] += result["accepted"]
    state["drafted"] += result["n_draft"]
    if state["drafted"] == 0:
        return
    accr = state["matches"] / state["drafted"]
    if state["AR"] == 0:
        state["AR"] = accr
    else:
        state["AR"] = BETA_1 * state["AR"] + (1 - BETA_1) * accr
    new = state["cs"] + EPS if state["AR"] < ALPHA else state["cs"] - EPS
    state["cs"] = BETA_2 * state["cs"] + (1 - BETA_2) * new
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 99, "end_line": 132, "content": _CONTENT}]
