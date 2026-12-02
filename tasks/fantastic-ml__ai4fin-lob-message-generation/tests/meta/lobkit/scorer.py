"""Scorer adapter. PROVISIONAL: weights, floors and the worst-case values are frozen in
Phase B from the measured anchors.

Inputs per context c of a setting:
  real    : the realised continuation (rows, books) from itch2lobster, starting after the cut
  rollouts: R independent rollouts (rows, books) emitted by lobengine
  cut     : the book and L3 queue ids at the cut
Rows are int64 [n, 6] (time_ns, type, id, size, price, direction); books int64 [n, 40]
(LOBSTER layout, state after each row). Only type 1-4 rows count towards k.

es_k : fair energy score of the R rollouts' summary vectors against the realised one at row k,
       dispersion over cross-replica pairs only (Gneiting & Raftery 2007; Ferro 2014):
         ES = mean_r |x_r - y| - 1/(2R(R-1)) sum_{r != s} |x_r - x_s|
       Summary (each feature divided by its frozen real mean absolute deviation, floored):
         mid change (ticks), spread (ticks), log elapsed seconds, signed traded volume,
         trade / cancel / hidden fractions, L1 imbalance, bid and ask depth L1-L5,
         fraction of the cut-time best bid / ask queue consumed.
l1   : LOB-Bench's L1 (0.5 * sum |p - q| over bins) for its 24 scores (21 unconditional +
       3 conditional), real vs pooled rollouts of the same contexts, bins frozen from real data.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

ASK_DUMMY = 9999999999
BID_DUMMY = -9999999999
FEATURES = ("mid_change", "spread", "log_dt", "signed_vol", "frac_trade", "frac_cancel",
            "frac_hidden", "imb_l1", "depth_bid_5", "depth_ask_5", "q_bid_consumed",
            "q_ask_consumed")
WORST_MADS = 20.0  # an undefined summary takes mean + 20 MAD (frozen worst case)


# ---------------------------------------------------------------- summaries
def count_index(rows, k):
    """Row index (inclusive) of the k-th type 1-4 row, or None if the rollout is shorter."""
    m = (rows[:, 1] >= 1) & (rows[:, 1] <= 4)
    idx = np.nonzero(m)[0]
    return int(idx[k - 1]) if len(idx) >= k else None


def summary(rows, books, cut, k, tick=100):
    """Raw (unscaled) feature vector at k, NaN where undefined."""
    out = np.full(len(FEATURES), np.nan)
    j = count_index(rows, k)
    if j is None:
        return out
    b = books[j]
    a1, b1 = b[0], b[2]
    two = a1 != ASK_DUMMY and b1 != BID_DUMMY
    mid0 = cut["mid"]
    if two and mid0 is not None:
        out[0] = ((a1 + b1) / 2.0 - mid0) / tick
        out[1] = (a1 - b1) / tick
    dt = (rows[j, 0] - cut["t"]) / 1e9
    out[2] = math.log(max(dt, 0.0) + 1e-6)
    r = rows[: j + 1]
    ex = (r[:, 1] == 4) | (r[:, 1] == 5)
    out[3] = float(np.sum(-r[ex, 5] * r[ex, 3]))  # aggressor-signed volume
    cnt = (r[:, 1] >= 1) & (r[:, 1] <= 4)
    out[4] = np.sum(r[:, 1] == 4) / k
    out[5] = np.sum((r[:, 1] == 2) | (r[:, 1] == 3)) / k
    out[6] = np.sum(r[:, 1] == 5) / k
    av, bv = b[1], b[3]
    out[7] = (bv - av) / (bv + av) if (av + bv) > 0 else np.nan
    out[8] = float(b[3:20:4].sum())
    out[9] = float(b[1:20:4].sum())
    for f, key in ((10, "bid_q"), (11, "ask_q")):
        q = cut[key]  # dict id -> size of the cut-time best queue
        tot = sum(q.values())
        if tot <= 0:
            continue
        rem = dict(q)
        for row in r[cnt]:
            oid = int(row[2])
            if oid in rem and 2 <= row[1] <= 4:
                rem[oid] = max(0, rem[oid] - int(row[3]))
        out[f] = 1.0 - sum(rem.values()) / tot
    return out


FLOOR = {"mid_change": 1.0, "spread": 1.0, "log_dt": 1e-3, "signed_vol": 1.0,
         "imb_l1": 1e-3, "depth_bid_5": 1.0, "depth_ask_5": 1.0}


def freeze_scales(real_summaries, k):
    """real_summaries: [N, F] raw. Returns (mean, mad) with floors (1 tick / 1/k)."""
    X = np.asarray(real_summaries, dtype=float)
    mean = np.nanmean(X, axis=0)
    mad = np.nanmean(np.abs(X - mean), axis=0)
    floors = np.array([FLOOR.get(f, 1.0 / k) for f in FEATURES])
    mad = np.where(np.isfinite(mad), np.maximum(mad, floors), floors)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return mean, mad


def scale(x, mean, mad):
    z = (np.asarray(x, dtype=float) - mean) / mad
    return np.where(np.isfinite(z), z, WORST_MADS)


def fair_es(X, y):
    """X: [R, F] scaled rollouts, y: [F] scaled realised. Cross-replica pairs only."""
    X = np.asarray(X, dtype=float)
    R = len(X)
    t1 = np.mean(np.linalg.norm(X - y[None, :], axis=1))
    if R < 2:
        return float(t1)
    d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    t2 = d.sum() / (2.0 * R * (R - 1))
    return float(t1 - t2)


def es_setting(contexts, k):
    """contexts: list of dicts with 'real':(rows,books), 'rollouts':[(rows,books)...], 'cut', 'tick'.
    Returns mean fair ES over contexts at k (scales frozen from the real continuations)."""
    real = np.array([summary(*c["real"], c["cut"], k, c["tick"]) for c in contexts])
    mean, mad = freeze_scales(real, k)
    es = []
    for c, y in zip(contexts, real):
        X = np.array([summary(*ro, c["cut"], k, c["tick"]) for ro in c["rollouts"]])
        es.append(fair_es(scale(X, mean, mad), scale(y, mean, mad)))
    return float(np.mean(es)), np.array(es)


# ---------------------------------------------------------------- LOB-Bench scores
def _lob_bench():
    p = os.environ.get("LOB_BENCH_DIR")
    if p and p not in sys.path:
        sys.path.insert(0, p)
    import eval as lbe  # lob_bench/eval.py @ 276baf3
    return lbe


def lob_frames(rows, books, date="2025-12-11"):
    import pandas as pd
    m = pd.DataFrame({
        "time": pd.Timestamp(date) + pd.to_timedelta(rows[:, 0], unit="ns"),
        "event_type": rows[:, 1].astype(np.int64),
        "order_id": rows[:, 2].astype(np.int64),
        "size": rows[:, 3].astype(np.int64),
        "price": rows[:, 4].astype(np.int64),
        "direction": rows[:, 5].astype(np.int64),
    })
    b = pd.DataFrame(np.asarray(books, dtype=np.int64))
    return m, b


def lb_score_fns():
    """LOB-Bench's default 21 + 3 conditional score functions (run_bench.py @ 276baf3), bound
    explicitly (no late-binding closures). Returns (unconditional, conditional) dicts."""
    lbe = _lob_bench()
    U = {
        "spread": (lambda m, b: lbe.spread(m, b).values, True),
        "orderbook_imbalance": (lambda m, b: lbe.orderbook_imbalance(m, b).values, False),
        "log_inter_arrival_time": (lambda m, b: np.log(lbe.inter_arrival_time(m).replace({0: 1e-9}).values.astype(float)), False),
        "log_time_to_cancel": (lambda m, b: np.log(lbe.time_to_cancel(m).dt.total_seconds().replace({0: 1e-9}).values.astype(float)), False),
        "ask_volume_touch": (lambda m, b: lbe.l1_volume(m, b).ask_vol.values, False),
        "bid_volume_touch": (lambda m, b: lbe.l1_volume(m, b).bid_vol.values, False),
        "ask_volume": (lambda m, b: lbe.total_volume(m, b, 10).ask_vol_10.values, False),
        "bid_volume": (lambda m, b: lbe.total_volume(m, b, 10).bid_vol_10.values, False),
        "limit_ask_order_depth": (lambda m, b: lbe.limit_order_depth(m, b)[0].values, False),
        "limit_bid_order_depth": (lambda m, b: lbe.limit_order_depth(m, b)[1].values, False),
        "ask_cancellation_depth": (lambda m, b: lbe.cancellation_depth(m, b)[0].values, False),
        "bid_cancellation_depth": (lambda m, b: lbe.cancellation_depth(m, b)[1].values, False),
        "limit_ask_order_levels": (lambda m, b: lbe.limit_order_levels(m, b)[0].values, True),
        "limit_bid_order_levels": (lambda m, b: lbe.limit_order_levels(m, b)[1].values, True),
        "ask_cancellation_levels": (lambda m, b: lbe.cancel_order_levels(m, b)[0].values, True),
        "bid_cancellation_levels": (lambda m, b: lbe.cancel_order_levels(m, b)[1].values, True),
        "vol_per_min": (lambda m, b: lbe.volume_per_minute(m, b).values, False),
        "ofi": (lambda m, b: lbe.orderflow_imbalance(m, b).values, False),
        "ofi_up": (lambda m, b: lbe.orderflow_imbalance_cond_tick(m, b, 1).values, False),
        "ofi_stay": (lambda m, b: lbe.orderflow_imbalance_cond_tick(m, b, 0).values, False),
        "ofi_down": (lambda m, b: lbe.orderflow_imbalance_cond_tick(m, b, -1).values, False),
    }
    C = {
        "ask_volume | spread": ((lambda m, b: lbe.l1_volume(m, b).ask_vol.values, False),
                                (lambda m, b: lbe.spread(m, b).values, True, None)),
        "spread | time": ((lambda m, b: lbe.spread(m, b).values, False),
                          (lambda m, b: lbe.time_of_day(m).values, False, np.linspace(0, 24 * 3600, 24))),
        "spread | volatility": ((lambda m, b: lbe.spread(m, b).values, True),
                                (lambda m, b: np.repeat(lbe.volatility(m, b, "0.1s"), len(m)), False, None)),
    }
    return U, C


def _vals(fn, frames):
    out = []
    for m, b in frames:
        try:
            v = np.asarray(fn(m, b), dtype=float).ravel()
        except Exception:
            v = np.array([], dtype=float)
        out.append(v[np.isfinite(v)])
    return out


def _thresholds(real_vals, discrete):
    x = np.concatenate(real_vals) if real_vals else np.array([])
    if len(x) == 0:
        return np.array([0.0])
    if discrete:
        return np.unique(x)
    return np.histogram_bin_edges(x, bins="fd")


def _l1(real, gen, thr):
    if len(real) == 0 or len(gen) == 0:
        return 1.0
    gr = np.searchsorted(thr, real, side="right")
    gg = np.searchsorted(thr, gen, side="right")
    n = max(gr.max(initial=0), gg.max(initial=0)) + 1
    p = np.bincount(gr, minlength=n) / len(gr)
    q = np.bincount(gg, minlength=n) / len(gg)
    return float(np.abs(p - q).sum() / 2.0)


def l1_setting(real_frames, gen_frames, date="2025-12-11", frozen=None):
    """real_frames: list of (rows, books); gen_frames: list of (rows, books) (all rollouts).
    Returns (mean L1 over 24 scores, per-score dict, frozen thresholds)."""
    R = [lob_frames(r, b, date) for r, b in real_frames]
    G = [lob_frames(r, b, date) for r, b in gen_frames]
    U, C = lb_score_fns()
    per = {}
    frz = {} if frozen is None else frozen
    for name, (fn, disc) in U.items():
        rv, gv = _vals(fn, R), _vals(fn, G)
        thr = frz.get(name)
        if thr is None:
            thr = frz[name] = _thresholds(rv, disc)
        per[name] = _l1(np.concatenate(rv), np.concatenate(gv), thr)
    for name, ((efn, edisc), (cfn, cdisc, cthr)) in C.items():
        rv, gv = _vals(efn, R), _vals(efn, G)
        rc, gc = _vals(cfn, R), _vals(cfn, G)
        key = name + "#cond"
        thr_c = frz.get(key)
        if thr_c is None:
            thr_c = frz[key] = (cthr if cthr is not None else
                                (np.unique(np.concatenate(rc)) if cdisc else
                                 np.quantile(np.concatenate(rc), np.arange(0.1, 1.0, 0.1))))
        rv_, gv_ = np.concatenate(rv), np.concatenate(gv)
        rc_, gc_ = np.concatenate(rc), np.concatenate(gc)
        if len(rv_) != len(rc_) or len(gv_) != len(gc_) or len(rv_) == 0:
            per[name] = 1.0
            continue
        grc = np.searchsorted(thr_c, rc_, side="right")
        ggc = np.searchsorted(thr_c, gc_, side="right")
        tot = 0.0
        for g in np.unique(grc):
            w = np.mean(grc == g)
            thr_e = frz.get(f"{name}#eval{g}")
            if thr_e is None:
                thr_e = frz[f"{name}#eval{g}"] = _thresholds([rv_[grc == g]], edisc)
            tot += w * _l1(rv_[grc == g], gv_[ggc == g], thr_e)
        per[name] = tot
    return float(np.mean(list(per.values()))), per, frz
