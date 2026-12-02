"""DEL (Entezari Zarch et al., COLM 2025, arXiv:2504.05598).































"""
_FILE = "layerskip-ee-lab/mlsee/draft_policy.py"

_CONTENT = '''GAMMA_MAX = 18
OMEGA = 0.95
D_MAX = 18


def calibrate(cal, n_layers, seed, simulate):
    return {"L": int(n_layers)}


def _probs(val, lse):
    """Probability of each layer's greedy token: (rows, positions)."""
    return np.exp(np.asarray(val[..., 0], dtype=np.float64) - np.asarray(lse, dtype=np.float64))


def _update(state, sid, sval, slse, context=False):
    """DEL.update_acceptance_and_confidence_stats with the shadow table of
    shape (L, positions): rows 0..L-2 = eligible layers, row L-1 = target."""
    L = state["L"]
    toks = np.asarray(sid[..., 0])
    conf = _probs(sval, slse)[:-1]
    match = toks[:-1] == toks[-1][None, :]
    if not context and state["gamma"] > 0:
        row = state["exit"] - 1                     # exit_layer - 1 - eligible[0]
        bad = np.nonzero(~match[row])[0]
        if bad.size:
            k = int(bad[0]) + 1
            match, conf = match[:, :k], conf[:, :k]
    t_conf = (conf * match).sum(1)
    f_conf = (conf * ~match).sum(1)
    state["conf_sums"][:L - 1] = OMEGA * state["conf_sums"][:L - 1] + np.stack([t_conf, f_conf], 1)
    t = match.sum(1).astype(np.float64)
    state["counts"][:L - 1] = OMEGA * state["counts"][:L - 1] + np.stack([t, match.shape[1] - t], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        state["avg_conf"] = state["conf_sums"] / state["counts"]


def _select(state):
    """DEL.select_optimal_exit_and_gamma."""
    L = state["L"]
    c = state["counts"][:L - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        probs = c[:, 0] / c.sum(1)
    probs = np.where(np.isnan(probs), -np.inf, probs)
    gp = np.zeros((L - 1, GAMMA_MAX))
    for i in range(GAMMA_MAX):
        gp[:, i] = 1.0 if i == 0 else 1.0 + probs * gp[:, i - 1]
    draft_cost = np.arange(L - 1) + 1.0
    verify_cost = L - draft_cost
    costs = np.stack([verify_cost + (i + 1) * draft_cost for i in range(GAMMA_MAX)], 1)
    with np.errstate(invalid="ignore"):
        tpl = gp / costs
    flat = np.where(np.isnan(tpl), -np.inf, tpl).reshape(-1)
    lay, gam = divmod(int(np.argmax(flat)), GAMMA_MAX)
    state["exit"] = lay + 1
    state["gamma"] = gam


def begin(prompt, state):
    L = state["L"]
    state["counts"] = np.zeros((L, 2))
    state["conf_sums"] = np.zeros((L, 2))
    state["avg_conf"] = np.zeros((L, 2))
    state["exit"] = 1
    state["gamma"] = 1
    _update(state, prompt["shadow_id"], prompt["shadow_val"], prompt["shadow_lse"], context=True)
    _select(state)


def plan(state, ops):
    return {"exit": state["exit"], "max_draft": D_MAX, "feedback": True}


def step(feat, state):
    p = float(np.exp(np.float64(feat["top_val"][0, 0]) - np.float64(feat["lse"][0])))
    a = state["avg_conf"][state["exit"] - 1]
    tau = (a[0] + a[1]) / 2.0
    return not (p < tau)


def tree(steps, state):
    raise NotImplementedError


def observe(result, state):
    _update(state, result["shadow_id"], result["shadow_val"], result["shadow_lse"])
    _select(state)
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 99, "end_line": 132, "content": _CONTENT}]
