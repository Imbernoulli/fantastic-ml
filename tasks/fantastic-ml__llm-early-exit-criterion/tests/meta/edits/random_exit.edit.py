"""Random exit layer.



"""
_FILE = "layerskip-ee-lab/mlsee/draft_policy.py"

_CONTENT = '''GAMMA = 6


def calibrate(cal, n_layers, seed, simulate):
    return {"L": int(n_layers), "seed": int(seed)}


def begin(prompt, state):
    state["seq"] = int(prompt["seq"])
    state["round"] = 0


def plan(state, ops):
    rs = np.random.RandomState((state["seed"] * 1000003 + state["seq"] * 7919 + state["round"]) % (2 ** 31))
    state["round"] += 1
    return {"exit": int(rs.randint(1, state["L"])), "max_draft": GAMMA}


def step(feat, state):
    return True


def tree(steps, state):
    raise NotImplementedError


def observe(result, state):
    pass
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 99, "end_line": 132, "content": _CONTENT}]
