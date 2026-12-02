"""SWIFT (Xia et al., ICLR 2025, arXiv:2410.06916).









































"""
_FILE = "layerskip-ee-lab/mlsee/draft_policy.py"

_CONTENT = '''SKIP_RATIO = 0.45
OPT_INTERVAL = 1
BAYES_INTERVAL = 25
MAX_OPT_ITER = 1000
MAX_TOLERANCE_ITER = 300
MAX_SCORE = 0.93
CONTEXT_WINDOW = 50
MAX_STEP_DRAFT = 25
STOP_THRESHOLD = 0.8
CANDIDATE_SET = (3, 5, 8, 10)


def _mask(L, attn_skip, mlp_skip):
    keep = np.ones(2 * L, dtype=bool)
    for l in attn_skip:
        keep[2 * int(l)] = False
    for l in mlp_skip:
        keep[2 * int(l) + 1] = False
    return keep


def _point(attn_skip, mlp_skip, L):
    """get_next_point_to_probe."""
    p = {}
    for i in range(L - 2):
        p["x%d" % i] = 1.0 if (i + 1) in attn_skip else 0.0
    for i in range(L - 2, (L - 2) * 2):
        p["x%d" % i] = 1.0 if (i - (L - 2) + 1) in mlp_skip else 0.0
    return p


def _split(chosen, L):
    attn = [i + 1 for i in range(L - 2) if i in chosen]
    mlp = [i - (L - 2) + 1 for i in range(L - 2, (L - 2) * 2) if i in chosen]
    return attn, mlp


def calibrate(cal, n_layers, seed, simulate):
    from bayes_opt import BayesianOptimization, UtilityFunction
    L = int(n_layers)
    pb = {"x%d" % i: (0, 1) for i in range((L - 2) * 2)}
    opt = BayesianOptimization(f=None, pbounds=pb, random_state=1, verbose=0,
                               allow_duplicate_points=True)
    opt.set_gp_params(alpha=1e-2)
    util = UtilityFunction(kind="ucb", kappa=2.5, xi=0.0)
    init = list(range(1, L - 1, 2))
    return {"L": L, "opt": opt, "util": util, "rng": np.random.RandomState(int(seed)),
            "attn_skip": list(init), "mlp_skip": list(init),
            "origin_score": 0.0, "opt_iter": 0, "tolerance_iter": 0, "optimization": True}


def begin(prompt, state):
    state["new_tokens"] = 1
    state["idx"] = 0
    state["gen"] = [int(prompt["context"][-1])]


def _optimise(state, ops):
    """swift_optimization."""
    L = state["L"]
    n_skip = int((L - 2) * 2 * SKIP_RATIO)
    if (state["opt_iter"] + 1) % BAYES_INTERVAL == 0:
        pt = state["opt"].suggest(state["util"])
        order = sorted(pt.items(), reverse=True, key=lambda kv: kv[1])
        chosen = set(int(k[1:]) for k, _ in order[:n_skip])
        attn, mlp = _split(chosen, L)
    else:
        chosen = set(state["rng"].choice((L - 2) * 2, n_skip, replace=False).tolist())
        attn, mlp = _split(chosen, L)
        pt = _point(attn, mlp, L)
    step_end = CONTEXT_WINDOW + 1
    r = ops.probe(_mask(L, attn, mlp), 0, step_end)
    pred = np.asarray(r["top_id"][:, 0])
    gen = state["gen"][:step_end]
    score = float((pred[:-1] == np.asarray(gen[1:step_end])).sum()) / float(step_end - 1)
    state["opt"].register(params=pt, target=score)
    if score > state["origin_score"]:
        state["origin_score"] = score
        state["tolerance_iter"] = 0
        state["attn_skip"], state["mlp_skip"] = attn, mlp
        if score > MAX_SCORE:
            state["optimization"] = False
    else:
        state["tolerance_iter"] += 1
    state["opt_iter"] += 1
    if state["tolerance_iter"] > MAX_TOLERANCE_ITER:
        state["optimization"] = False
    if state["opt_iter"] > MAX_OPT_ITER:
        state["optimization"] = False


def plan(state, ops):
    if (state["idx"] > 0 and state["new_tokens"] > CONTEXT_WINDOW + 1 and state["optimization"]
            and (state["idx"] - 1) % OPT_INTERVAL == 0):
        _optimise(state, ops)
    return {"mask": _mask(state["L"], state["attn_skip"], state["mlp_skip"]),
            "max_draft": MAX_STEP_DRAFT, "feedback": True, "tree": True}


def step(feat, state):
    p = float(np.exp(np.float64(feat["top_val"][0, 0]) - np.float64(feat["lse"][0])))
    return not (p < STOP_THRESHOLD)


def tree(steps, state):
    """get_choices_list (greedy candidate set) as a parent/token node list."""
    tv = np.asarray(steps["top_val"], dtype=np.float64)
    ti = np.asarray(steps["top_id"])
    p1 = np.exp(tv[:, 0] - np.asarray(steps["lse"], dtype=np.float64))
    parent, token = [], []
    chain_parent = -1
    for idx in range(ti.shape[0]):
        p = p1[idx]
        c = CANDIDATE_SET[0] if p > 0.95 else CANDIDATE_SET[1] if p > 0.8 else \\
            CANDIDATE_SET[2] if p > 0.5 else CANDIDATE_SET[3]
        here = len(parent)
        for i in range(c):
            parent.append(chain_parent)
            token.append(int(ti[idx, i]))
        chain_parent = here
    return parent, token


def observe(result, state):
    state["gen"].extend(int(x) for x in result["tokens"])
    state["idx"] += 1
    state["new_tokens"] += int(result["accepted"]) + 1
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 99, "end_line": 132, "content": _CONTENT}]
