"""Per ticker-day statistics used for settings design: rows, ITCH message count, regime label from
the time-weighted 09:35-10:00 spread (spec: < 1.3 ticks large-tick, >= 2 ticks small-tick,
otherwise unlabelled), mid price, round lot.

  python daystats.py CONV_DIR SYM [SYM...] [--json out.json]   (needs SYM.book10.npy)
"""
import json
import sys

import numpy as np

NS_H = 3_600_000_000_000
ASK_DUMMY = 9999999999


def regime_stats(msg, book, t0=9 + 35 / 60, t1=10.0):
    t = msg[:, 0]
    lo, hi = np.searchsorted(t, int(t0 * NS_H)), np.searchsorted(t, int(t1 * NS_H))
    if hi - lo < 2 or lo == 0:
        return None
    # state in force at each interval [t_i, t_{i+1}): the book after row i
    idx = np.arange(lo - 1, hi)
    tt = np.concatenate([[int(t0 * NS_H)], t[lo:hi], [int(t1 * NS_H)]])
    dt = np.diff(tt).astype(float)
    b = np.asarray(book[idx])
    ok = (b[:, 0] != ASK_DUMMY) & (b[:, 2] > 0)
    spr = (b[:, 0] - b[:, 2]).astype(float)
    mid = (b[:, 0] + b[:, 2]) / 2.0
    tick = np.where(mid >= 10000, 100.0, 1.0)
    w = dt * ok
    if w.sum() <= 0:
        return None
    s = float(np.sum(w * spr / tick) / w.sum())
    m = float(np.sum(w * mid) / w.sum())
    label = "large" if s < 1.3 else ("small" if s >= 2.0 else "none")
    return {"spread_ticks_0935_1000": s, "mid_0935_1000": m / 10000.0, "regime": label}


def main(d, syms):
    meta = json.load(open(f"{d}/meta.json"))
    out = {}
    for sym in syms:
        info = meta["symbols"].get(sym, {})
        rec = {"rows": info.get("rows", 0), "itch_msgs": sum(info.get("itch_counts", {}).values()),
               "round_lot": info.get("round_lot"), "trading_actions": info.get("trading_actions"),
               "market_category": info.get("market_category")}
        try:
            msg = np.load(f"{d}/{sym}.msg.npy")
            book = np.load(f"{d}/{sym}.book10.npy", mmap_mode="r")
            r = regime_stats(msg, book)
            if r:
                rec.update(r)
            rec["rows_type1_4_0930_1600"] = int(np.sum((msg[:, 1] <= 4) & (msg[:, 0] >= 9.5 * NS_H) & (msg[:, 0] < 16 * NS_H)))
        except FileNotFoundError:
            pass
        out[sym] = rec
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    js = None
    if "--json" in args:
        i = args.index("--json")
        js = args[i + 1]
        args = args[:i] + args[i + 2:]
    res = main(args[0], args[1:])
    if js:
        json.dump(res, open(js, "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v))
