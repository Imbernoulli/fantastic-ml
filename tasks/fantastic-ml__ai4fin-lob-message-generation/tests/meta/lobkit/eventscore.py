"""Scoring of event-locked cuts. Trusted; lower is better.

  react   class-balanced fair ES over the per-class response features (lobkit.events), R
          replicas, scales = frozen real MAD per class x regime (S1, no caps), floors per feature,
          undefined values take the frozen worst case (mean + 20 MAD)
  guards  on rows 1-100 of every scored cut: reject_pct, l1 (LOB-Bench 24 scores), es100c (the
          continuation summary at k=100 with type shares as log-ratios); dr (ΔR, Eq. 7) on rows
          1-500 of the secret guard cuts
SE: two-way clustered jackknife, ticker-day x (day, 30-min bucket of tau).

Context dicts (from the event-cut collector): index{key, setting, day, ticker, t_cut_ns, cls, low,
regime, horizon, tick}, real (rows, books), rollouts [(rows, books)...], ev (event in the context's
relative frame: cls, eps, side, price, oid, depl, b_tau, spread_med, depth_med, tick), acc, cut, p0.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from . import scorer
from .events import CLASSES, features, floors

WORST = 20.0
MIN_CELL = 30
FEATURES_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "event_features.json")


def load_feature_lists(path=FEATURES_JSON):
    return json.load(open(path))["features"]


def _window(rows, books, lo, hi):
    cnt = np.cumsum((rows[:, 1] >= 1) & (rows[:, 1] <= 4))
    m = (cnt >= lo) & (cnt <= hi)
    return rows[m], books[m]


def react(ctxs, flist):
    """Returns (class-balanced mean ES, per-class {mean, n}, per-context es array, keys)."""
    by = {}
    for c in ctxs:
        cn = CLASSES[c["ev"]["cls"]] if not isinstance(c["ev"]["cls"], str) else c["ev"]["cls"]
        by.setdefault(cn, []).append(c)
    per_ctx, keys, per_cls = [], [], {}
    for cn, lst in by.items():
        names = flist[cn]
        real = np.array([[features(*c["real"], c["ev"]).get(f, np.nan) for f in names] for c in lst], float)
        gen = [np.array([[features(*ro, c["ev"]).get(f, np.nan) for f in names] for ro in c["rollouts"]], float)
               for c in lst]
        regimes = np.array([c["index"].get("regime", "none") for c in lst])
        # a class x regime cell with fewer than MIN_CELL real contexts takes the class-wide scale
        # (a MAD from a handful of values makes the floors bind)
        small = {rg for rg in np.unique(regimes) if np.sum(regimes == rg) < MIN_CELL}
        es = np.zeros(len(lst))
        for rg in np.unique(regimes):
            m = regimes == rg
            ref = np.ones(len(lst), bool) if rg in small else m  # scale reference set
            X = real[ref]
            mean = np.nanmean(X, axis=0) if np.isfinite(X).any() else np.zeros(len(names))
            mad = np.nanmean(np.abs(X - mean), axis=0)
            sm = np.median([max(c["ev"]["spread_med"], c["ev"]["tick"]) for c, k in zip(lst, ref) if k])
            tk = np.median([c["ev"]["tick"] for c, k in zip(lst, ref) if k])
            fl = np.array([floors(f, tk, sm) for f in names])
            mad = np.where(np.isfinite(mad), np.maximum(mad, fl), fl)
            mean = np.where(np.isfinite(mean), mean, 0.0)
            for i in np.flatnonzero(m):
                y = (real[i] - mean) / mad
                Xg = (gen[i] - mean) / mad
                y = np.where(np.isfinite(y), y, WORST)
                Xg = np.where(np.isfinite(Xg), Xg, WORST)
                es[i] = scorer.fair_es(Xg, y)
        per_cls[cn] = {"mean": float(es.mean()), "n": len(lst),
                       "low": float(es[[c["index"].get("low", False) for c in lst]].mean())
                       if any(c["index"].get("low", False) for c in lst) else None,
                       "any": float(es[[not c["index"].get("low", False) for c in lst]].mean())
                       if any(not c["index"].get("low", False) for c in lst) else None}
        per_ctx += es.tolist()
        keys += [c["index"]["key"] for c in lst]
    gain = float(np.mean([v["mean"] for v in per_cls.values()])) if per_cls else float("nan")
    return gain, per_cls, np.array(per_ctx), keys


def summary_logratio(rows, books, cut, k, tick):
    """The continuation summary at k with the three type shares as log-ratios to new orders."""
    s = scorer.summary(rows, books, cut, k, tick)
    j = scorer.count_index(rows, k)
    if j is None:
        return s
    r = rows[: j + 1]
    n_new = np.sum(r[:, 1] == 1) + 0.5
    for f, m in ((4, r[:, 1] == 4), (5, (r[:, 1] == 2) | (r[:, 1] == 3)), (6, r[:, 1] == 5)):
        s[f] = math.log((np.sum(m) + 0.5) / n_new)
    return s


def guards(ctxs, cutdict):
    """reject_pct, l1 and es100c on rows 1-100 of every scored cut; dr on rows 1-500 of guard cuts."""
    from .score import impact_distance
    out = {}
    a = sum(c["acc"]["actions"] for c in ctxs)
    rj = sum(c["acc"]["rejected"] for c in ctxs)
    fb = sum(c["acc"]["fallback_rows"] for c in ctxs)
    out["reject_pct"] = 100.0 * (rj + fb) / max(1, a + fb)
    out["fallback_pct"] = 100.0 * fb / max(1, sum(c["acc"]["rows"] for c in ctxs))
    real_l = [_window(*c["real"], 1, 100) for c in ctxs]
    gen_l = [_window(*ro, 1, 100) for c in ctxs for ro in c["rollouts"]]
    out["l1"], _, _ = scorer.l1_setting(real_l, gen_l)
    real = np.array([summary_logratio(*c["real"], cutdict(c), 100, c["index"]["tick"]) for c in ctxs])
    mean, mad = scorer.freeze_scales(real, 100)
    es = []
    for c, y in zip(ctxs, real):
        X = np.array([summary_logratio(*ro, cutdict(c), 100, c["index"]["tick"]) for ro in c["rollouts"]])
        es.append(scorer.fair_es(scorer.scale(X, mean, mad), scorer.scale(y, mean, mad)))
    out["es100c"] = float(np.mean(es))
    gc = [c for c in ctxs if c["index"].get("horizon", 100) >= 500]
    dr = []
    for t in sorted({c["index"]["tick"] for c in gc}):
        sub = [c for c in gc if c["index"]["tick"] == t]
        rs = [(*_window(*c["real"], 1, 500), c["p0"]) for c in sub]
        # under the one-replica guard (ladder step 2) rows 101-500 exist for replica 0 only
        one = os.environ.get("LOB_GUARD_ONE_REPLICA", "0") == "1"
        gs = [(*_window(*ro, 1, 500), c["p0"]) for c in sub for ro in (c["rollouts"][:1] if one else c["rollouts"])]
        d, _ = impact_distance(rs, gs, t)
        if np.isfinite(d):
            dr.append((d, len(sub)))
    out["dr"] = float(sum(d * n for d, n in dr) / sum(n for _, n in dr)) if dr else float("nan")
    out["n_guard_cuts"] = len(gc)
    return out


def clusters(ctxs):
    td = [f"{c['index']['day']}/{c['index']['ticker']}" for c in ctxs]
    bk = [f"{c['index']['day']}/{int(c['index']['t_cut_ns'] // (1800 * 10**9))}" for c in ctxs]
    return td, bk


def score_setting(ctxs, flist, cutdict):
    gain, per_cls, per_ctx, keys = react(ctxs, flist)
    out = {"react": gain, "per_class": per_cls}
    out.update(guards(ctxs, cutdict))
    out["n_contexts"] = len(ctxs)
    return out, dict(zip(keys, per_ctx.tolist()))
