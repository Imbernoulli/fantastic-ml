"""Replay real LOBSTER rows through lobengine (acceptance #1, engine half).

The real continuation is turned into engine Actions exactly as a generator would submit them
(fresh engine ids for new orders; real ids are mapped), so this exercises the same path generated
messages take. After every real row the engine's top-N book is compared with itch2lobster's.

  python replay.py DIR SYM [--cuts 50] [--k 2000] [--start 10:00] [--end 15:50] [--seed 0]
  python replay.py DIR SYM --fullday
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

import numpy as np

try:
    from .lobengine import Engine
except ImportError:  # run as a script
    from lobengine import Engine

NS_H = 3_600_000_000_000


def l3_before(msg, row):
    """L3 book (time priority) implied by rows [0, row): list of (id, side, price, size)."""
    orders = {}
    typ = msg[:row, 1]
    ids = msg[:row, 2]
    sz = msg[:row, 3]
    px = msg[:row, 4]
    dr = msg[:row, 5]
    for i in range(row):
        t = typ[i]
        if t == 1:
            orders[int(ids[i])] = [int(dr[i]), int(px[i]), int(sz[i])]
        elif 2 <= t <= 4:
            oid = int(ids[i])
            o = orders[oid]
            o[2] -= int(sz[i])
            if o[2] == 0:
                del orders[oid]
    return [(oid, o[0], o[1], o[2]) for oid, o in orders.items()]


def last_trade_state(msg, row):
    """(last_trade_px, last_p_sign) as itch2lobster's P-signing state just before `row`."""
    sub = msg[:row]
    trades = np.nonzero(np.isin(sub[:, 1], [4, 5]))[0]
    ltp = 0
    if len(trades):
        r = sub[trades[-1]]
        ltp = int(r[4])
    ps = np.nonzero(sub[:, 1] == 5)[0]
    lps = int(sub[ps[-1], 5]) if len(ps) else 1
    return ltp, lps


def row_to_action(r, idmap):
    t, typ, rid, size, price, d = (int(x) for x in r[:6])
    if typ == 1:
        return ("LIMIT", t, d, price, size)
    if typ == 2:
        return ("CANCEL", t, idmap.get(rid, -1), size)
    if typ == 3:
        return ("DELETE", t, idmap.get(rid, -1))
    if typ == 4:
        return ("EXECUTE", t, idmap.get(rid, -1), size)
    if typ == 5:
        return ("HIDDEN_EXEC", t, price, size)
    return None  # 6 cross, 7 trading action: not generator actions


def replay(msg, book, start_row, end_row, eng, idmap, levels=10, stats=None):
    """Replay rows [start_row, end_row). Returns dict of counts."""
    st = stats if stats is not None else Counter()
    for i in range(start_row, end_row):
        r = msg[i]
        a = row_to_action(r, idmap)
        if a is None:
            st["skipped_type%d" % int(r[1])] += 1
            continue
        st["actions"] += 1
        rows, rej = eng.apply(a)
        if rej is not None:
            st["rejected"] += 1
            st["reject:" + rej] += 1
            # keep the engine aligned with reality where possible: nothing applied
        else:
            st["accepted"] += 1
            if len(rows) != 1:
                st["row_count_mismatch"] += 1
            else:
                g = rows[0]
                if int(r[1]) == 1:
                    idmap[int(r[2])] = g[2]
                same = (g[1] == r[1] and g[3] == r[3] and g[4] == r[4] and g[5] == r[5]
                        and g[0] == r[0])
                if not same:
                    st["row_field_mismatch"] += 1
                    if st["row_field_mismatch"] <= 3:
                            print("  row mismatch", i, "real", r[:6].tolist(), "engine", g)
        if book is not None:
            if not np.array_equal(eng.top(levels), book[i]):
                st["book_mismatch"] += 1
                if st["book_mismatch"] <= 3:
                    print("  book mismatch at row", i, "real", r[:6].tolist(), "rej", rej)
                    print("    real top2", book[i][:8].tolist())
                    print("    eng  top2", eng.top(levels)[:8].tolist())
            st["books_compared"] += 1
    return st


def tick_for(msg):
    """Grid at/above $1 (Rule 612 one cent); the engine applies $0.0001 below $1 itself."""
    return 100


def run_cuts(d, sym, n_cuts, k, start_h, end_h, seed, levels=10):
    msg = np.load(f"{d}/{sym}.msg.npy")
    book = np.load(f"{d}/{sym}.book{levels}.npy", mmap_mode="r")
    tick = tick_for(msg)
    t = msg[:, 0]
    lo = np.searchsorted(t, int(start_h * NS_H))
    hi = np.searchsorted(t, int(end_h * NS_H))
    rng = np.random.default_rng(seed)
    cuts = np.sort(rng.integers(lo, max(lo + 1, hi - k), size=n_cuts))
    tot = Counter()
    per_cut = []
    for c in cuts:
        c = int(c)
        l3 = l3_before(msg, c)
        ltp, lps = last_trade_state(msg, c)
        eng = Engine.from_l3(l3, t=int(msg[c - 1, 0]), tick=tick, seed=seed,
                             last_trade_px=(ltp or None), last_p_sign=lps)
        # the real top-N before the cut must equal the engine's starting book
        if not np.array_equal(eng.top(levels), book[c - 1]):
            tot["start_book_mismatch"] += 1
        idmap = {oid: oid for oid, *_ in l3}
        st = replay(msg, book, c, min(c + k, len(msg)), eng, idmap, levels)
        per_cut.append({"cut_row": c, "accepted": st["accepted"], "actions": st["actions"],
                        "book_mismatch": st["book_mismatch"]})
        tot.update({kk: v for kk, v in st.items() if isinstance(v, int)})
    return tot, per_cut, tick


def run_fullday(d, sym, levels=10):
    msg = np.load(f"{d}/{sym}.msg.npy")
    book = np.load(f"{d}/{sym}.book{levels}.npy", mmap_mode="r")
    # The book is built from an empty 04:00 state, where real sides are often empty; the
    # empty-side rule is a generation constraint, so this diagnostic replay switches it off.
    eng = Engine(tick=tick_for(msg), seed=0, allow_empty_side=True)
    st = replay(msg, book, 0, len(msg), eng, {}, levels)
    return st


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("sym")
    ap.add_argument("--cuts", type=int, default=50)
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--start", type=float, default=10.0)
    ap.add_argument("--end", type=float, default=15.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fullday", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.fullday:
        st = run_fullday(a.dir, a.sym)
        out = {k: v for k, v in st.items() if isinstance(v, int)}
    else:
        st, per_cut, tick = run_cuts(a.dir, a.sym, a.cuts, a.k, a.start, a.end, a.seed)
        out = {k: v for k, v in st.items() if isinstance(v, int)}
        out["tick"] = tick
    acc = out.get("accepted", 0) / max(1, out.get("actions", 0))
    out["accept_rate"] = acc
    out["book_identical_rate"] = 1 - out.get("book_mismatch", 0) / max(1, out.get("books_compared", 0))
    print(json.dumps({"sym": a.sym, **out}, indent=None))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"sym": a.sym, **out}, f)
