"""Per-setting raw metrics for one trial. Lower is better everywhere.

  es_k     fair energy score at k (lobkit.scorer), k = 10/100/500 (long: 500/1000/2000)
  l1       LOB-Bench 24-score L1, same contexts, bins frozen from real data
           (long-2026: rows 1,501-2,000)
  dr       LOB-Bench price-impact distance (Eq. 7): for the six Bouchaud events, the sum over
           the 21 lags of |R_real - R_gen|, divided by the 21 lags, averaged over events
           (long-2026: rows 1,001-1,800). Events are classified once per sequence.
  reject_pct  100 * (rejected actions + fallback rows) / (actions + fallback rows)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import scorer

LAGS = (10 ** np.arange(0.3, 2.4, step=0.1)).astype(int)  # impact.py:400, 21 lags
EVENTS = ("MO_0", "MO_1", "LO_0", "LO_1", "CA_0", "CA_1")


def _window(rows, books, lo, hi):
    """Rows whose running type 1-4 count is in [lo, hi] (1-based), types 5 kept in between."""
    cnt = np.cumsum((rows[:, 1] >= 1) & (rows[:, 1] <= 4))
    m = (cnt >= lo) & (cnt <= hi)
    return rows[m], books[m]


def _cut_dict(ctx):
    b = ctx["cut"]["book"]
    l3 = ctx["cut"]["l3"]
    mid = (b[0] + b[2]) / 2.0 if (b[0] != scorer.ASK_DUMMY and b[2] != scorer.BID_DUMMY) else None
    bq = {int(o): int(z) for o, s, p, z in l3 if s > 0 and p == b[2]}
    aq = {int(o): int(z) for o, s, p, z in l3 if s < 0 and p == b[0]}
    return {"t": 0, "mid": mid, "bid_q": bq, "ask_q": aq}


# ---------------------------------------------------------------- impact (port of impact.py)
def _classified(rows, books, p0):
    m = pd.DataFrame({"time": pd.to_datetime(rows[:, 0], unit="ns"), "event_type": rows[:, 1],
                      "order_id": rows[:, 2], "size": rows[:, 3], "price": rows[:, 4] + p0,
                      "direction": rows[:, 5]})
    b = pd.DataFrame(np.asarray(books, dtype=np.int64)[:, :4].copy())
    for c in (0, 2):
        real = (b[c] != scorer.ASK_DUMMY) & (b[c] != scorer.BID_DUMMY)
        b.loc[real, c] = b.loc[real, c] + p0
    # _filter_touch_events (impact.py:75-83)
    idx = (~b[[0, 1, 2, 3]].eq(0).any(axis=1) & ~b[[0, 1, 2, 3]].diff().eq(0).all(axis=1)
           & m["event_type"].isin([1, 2, 3, 4]) & m["direction"].isin([-1, 1]))
    m, b = m.loc[idx], b.loc[idx]
    if m.empty:
        return None
    df = pd.concat([m, b], axis=1)
    # _classify_event_types (impact.py:124-174), vectorised
    ad, bd = df[0].diff(), df[2].diff()
    moved = (ad != 0) | (bd != 0)
    et = df["event_type"]
    cls = np.where(et == 4, np.where(moved, "MO_1", "MO_0"),
                   np.where(et.isin([2, 3]), np.where(moved, "CA_1", "CA_0"),
                            np.where(moved, "LO_1", "LO_0")))
    df["bouchaud_event"] = cls
    df["eps"] = np.where(et == 1, df["direction"], -df["direction"])
    df["midprice"] = ((df[0] + df[2]) / 2).astype(int)
    # merge_MOs (impact.py:233-242)
    g = ((df["time"].diff() > pd.Timedelta(microseconds=1)) | (df["event_type"] != 4)
         | (df["direction"] != df["direction"].shift(1)) | (df["price"] != df["price"].shift(1))).cumsum()
    gb = df.groupby(g)
    cols = df.columns.difference(["size"])
    return gb.agg({"size": "sum"}).join(gb[cols].last())


def _responses(dfs, event, lag, tick):
    out = []
    for df in dfs:
        pc = (df["midprice"].shift(periods=-(lag - 1)) - df["midprice"].shift(periods=+1)) * df["eps"] / tick
        out.append(pc[df["bouchaud_event"].eq(event)])
    s = pd.concat(out) if out else pd.Series(dtype=float)
    return float(s.mean()) if len(s.dropna()) else np.nan


def impact_distance(real_seqs, gen_seqs, tick):
    """real_seqs/gen_seqs: lists of (rows, books, p0)."""
    R = [d for d in (_classified(r, b, p) for r, b, p in real_seqs) if d is not None]
    G = [d for d in (_classified(r, b, p) for r, b, p in gen_seqs) if d is not None]
    per = {}
    for ev in EVENTS:
        rr = np.array([_responses(R, ev, l, tick) for l in LAGS])
        gg = np.array([_responses(G, ev, l, tick) for l in LAGS])
        d = np.abs(rr - gg)
        per[ev] = float(np.nansum(d) / len(LAGS)) if np.isfinite(d).any() else np.nan
    vals = [v for v in per.values() if np.isfinite(v)]
    return (float(np.mean(vals)) if vals else np.nan), per


# ---------------------------------------------------------------- per setting
def score_setting(ctxs, long=False):
    ks = (500, 1000, 2000) if long else (10, 100, 500)
    sc_ctx = [dict(real=c["real"], rollouts=c["rollouts"], cut=_cut_dict(c), tick=c["index"]["tick"]) for c in ctxs]
    out = {}
    for k in ks:
        out[f"es{k}"] = scorer.es_setting(sc_ctx, k)[0]
    if long:
        lw, dw = (1501, 2000), (1001, 1800)
    else:
        lw = dw = (1, 10 ** 9)
    real_l = [_window(*c["real"], *lw) for c in ctxs]
    gen_l = [_window(*ro, *lw) for c in ctxs for ro in c["rollouts"]]
    out["l1"], out["l1_per_score"], _ = scorer.l1_setting(real_l, gen_l)
    ticks = sorted({c["index"]["tick"] for c in ctxs})
    p0 = {c["index"]["key"]: c.get("p0", 0) for c in ctxs}
    dr = []
    for t in ticks:
        sub = [c for c in ctxs if c["index"]["tick"] == t]
        rs = [(*_window(*c["real"], *dw), c["p0"]) for c in sub]
        gs = [(*_window(*ro, *dw), c["p0"]) for c in sub for ro in c["rollouts"]]
        d, _ = impact_distance(rs, gs, t)
        if np.isfinite(d):
            dr.append((d, len(sub)))
    out["dr"] = float(sum(d * n for d, n in dr) / sum(n for _, n in dr)) if dr else np.nan
    a = sum(c["acc"]["actions"] for c in ctxs)
    rj = sum(c["acc"]["rejected"] for c in ctxs)
    fb = sum(c["acc"]["fallback_rows"] for c in ctxs)
    out["reject_pct"] = 100.0 * (rj + fb) / max(1, a + fb)
    out["fallback_pct"] = 100.0 * fb / max(1, sum(c["acc"]["rows"] for c in ctxs))
    reasons = {}
    for c in ctxs:
        for k, v in c["acc"]["reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    out["reject_reasons"] = reasons
    out["n_contexts"] = len(ctxs)
    return out


def score_all(data, cuts):
    by = {}
    for key, c in data.items():
        by.setdefault(c["index"]["setting"], []).append(c)
    return {s: score_setting(v, long=(s == "long-2026")) for s, v in by.items()}
