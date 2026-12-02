"""Acceptance #2 (wiring): the realised continuation, replayed through lobengine as each of the R
rollouts, must score es = l1 = 0. A negative control (rollouts = another context's realised
continuation) must score es > 0 and l1 > 0.

  python accept2.py DIR SYM[,SYM...] --date YYYY-MM-DD [--n 32] [--r 4] [--rows 500]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

try:
    from . import scorer
    from .lobengine import Engine
    from .replay import NS_H, l3_before, last_trade_state, row_to_action
except ImportError:
    import scorer
    from lobengine import Engine
    from replay import NS_H, l3_before, last_trade_state, row_to_action


def realised(msg, book, c, n_rows):
    """Rows from c (types 1-5 only) until the n_rows-th type 1-4 row."""
    out = []
    cnt = 0
    i = c
    while i < len(msg) and cnt < n_rows:
        t = msg[i, 1]
        if 1 <= t <= 5:
            out.append(i)
            if t <= 4:
                cnt += 1
        elif t == 7:
            return None  # trading action inside the continuation: cut dropped by pre-cut rule
        i += 1
    if cnt < n_rows:
        return None
    idx = np.array(out)
    return msg[idx, :6].copy(), np.asarray(book[idx]).copy()


def cut_info(msg, book, c, l3):
    b = book[c - 1]
    mid = (b[0] + b[2]) / 2.0 if (b[0] != scorer.ASK_DUMMY and b[2] != scorer.BID_DUMMY) else None
    bq = {oid: s for oid, sd, p, s in l3 if sd > 0 and p == b[2]}
    aq = {oid: s for oid, sd, p, s in l3 if sd < 0 and p == b[0]}
    return {"t": int(msg[c - 1, 0]), "mid": mid, "bid_q": bq, "ask_q": aq}


def engine_rollout(msg, c, l3, real_rows, seed):
    ltp, lps = last_trade_state(msg, c)
    eng = Engine.from_l3(l3, t=int(msg[c - 1, 0]), tick=100, seed=seed,
                         last_trade_px=(ltp or None), last_p_sign=lps)
    idmap = {oid: oid for oid, *_ in l3}
    rows, books, rejects = [], [], 0
    for r in real_rows:
        a = row_to_action(r, idmap)
        em, rej = eng.apply(a)
        if rej is not None:
            rejects += 1
            continue
        for g in em:
            rows.append(g)
            books.append(eng.top(10))
        if r[1] == 1 and len(em) == 1:
            idmap[int(r[2])] = em[0][2]
    return np.array(rows, dtype=np.int64), np.array(books, dtype=np.int64), rejects


def build(d, syms, n, n_rows, seed):
    rng = np.random.default_rng(seed)
    ctxs = []
    for sym in syms:
        msg = np.load(f"{d}/{sym}.msg.npy")
        book = np.load(f"{d}/{sym}.book10.npy", mmap_mode="r")
        t = msg[:, 0]
        lo = np.searchsorted(t, 10 * NS_H)
        hi = np.searchsorted(t, 15.75 * NS_H)
        hi = min(hi, len(msg) - 4 * n_rows)
        if hi <= lo:
            continue
        for c in np.sort(rng.integers(lo, hi, size=n)):
            c = int(c)
            rr = realised(msg, book, c, n_rows)
            if rr is None:
                continue
            l3 = l3_before(msg, c)
            ctxs.append({"sym": sym, "c": c, "msg": msg, "l3": l3, "real": rr,
                         "cut": cut_info(msg, book, c, l3), "tick": 100})
    return ctxs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("syms")
    ap.add_argument("--date", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--rows", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ks = [10, 100, a.rows] if a.rows > 100 else [10, a.rows]
    ctxs = build(a.dir, a.syms.split(","), a.n, a.rows, a.seed)
    rej_total = 0
    for c in ctxs:
        ros = []
        for r in range(a.r):
            rows, books, rej = engine_rollout(c["msg"], c["c"], c["l3"], c["real"][0], seed=1000 + r)
            rej_total += rej
            ros.append((rows, books))
        c["rollouts"] = ros
        # engine ids for new orders are fresh by design; compare every other column
        cols = [0, 1, 3, 4, 5]
        c["identical"] = all(ro[0].shape == c["real"][0].shape
                             and np.array_equal(ro[0][:, cols], c["real"][0][:, cols])
                             and np.array_equal(ro[1], c["real"][1]) for ro in ros)
    res = {"contexts": len(ctxs), "rollouts_identical_to_real": int(sum(c["identical"] for c in ctxs)),
           "engine_rejects": rej_total}
    for k in ks:
        res[f"es{k}"] = scorer.es_setting(ctxs, k)[0]
    l1, per, frz = scorer.l1_setting([c["real"] for c in ctxs],
                                     [ro for c in ctxs for ro in c["rollouts"]], date=a.date)
    res["l1"] = l1
    res["l1_max_score"] = max(per.values())
    # negative control: each context gets the realised continuation of the next context
    neg = []
    for i, c in enumerate(ctxs):
        other = ctxs[(i + 1) % len(ctxs)]
        neg.append({**c, "rollouts": [other["real"]] * a.r})
    for k in ks:
        res[f"neg_es{k}"] = scorer.es_setting(neg, k)[0]
    # pooled L1 is invariant to permuting contexts (that is why it is only a guard), so its
    # negative control uses the realised continuations of cuts 3000 rows later instead
    shifted = []
    for c in ctxs:
        rr = realised(c["msg"], np.load(f"{a.dir}/{c['sym']}.book10.npy", mmap_mode="r"),
                      c["c"] + 3000, a.rows)
        if rr is not None:
            shifted += [rr] * a.r
    nl1, nper, _ = scorer.l1_setting([c["real"] for c in ctxs], shifted, date=a.date, frozen=frz)
    res["neg_l1_shifted_cuts"] = nl1
    print(json.dumps(res, indent=1))
