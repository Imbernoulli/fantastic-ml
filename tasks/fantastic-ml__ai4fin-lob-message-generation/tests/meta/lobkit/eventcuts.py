"""Event-locked evaluation cuts. Trusted; host-side.

Each cut, from a SECRET seed:
  * a class c (stratified: equal counts per kept class) and a stratum (half "low-analogue": the
    event must have fewer than q earlier same-session same-class events with the same post-event
    book key; half unrestricted);
  * a ticker-day drawn uniformly among the setting's eligible ones;
  * a uniform time T in [10:00, close) and a thinning probability p_c ~ U(P_LO, P_HI);
  * tau = the end of the nanosecond of the first event after T that has class c (and meets the
    stratum) and is accepted by an independent Bernoulli(p_c). The context holds every row up to
    and including that nanosecond (t_cut_ns = event time + 1), so the stimulus is in the context and
    the continuation is the response. Selection uses only data up to tau: tau is a stopping time.
  * the horizon is 100 type 1-4 rows, except a secret ~GUARD_FRAC of cuts that run to 500 rows (the
    ΔR guard); the horizon is never revealed to the generator.
Pre-cut rules (lobkit.data.precut_ok, evaluated at the 500-row horizon for every cut so the guard
cuts are not identifiable) drop a candidate, which is then redrawn.
A class with fewer than MIN_CLASS projected dev-day events in a setting is dropped there and listed.

Cuts of one ticker-day are later served in time order by one ticker-sequential shard per replica.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from .data import CUT_START_S, NS, ensure_books, precut_ok
from .events import CLASSES, analogue_counts, classify

P_LO, P_HI = 0.2, 0.6
GUARD_FRAC = 0.15
H_SCORE, H_GUARD = 100, 500
MIN_CLASS = 100

SETTINGS = {
    # name: (eval days, ticker set, regime filter, N events)
    "nextday-1212": (["E2"], "in", None, 1000),
    "largetick-2026": (["E3", "E4", "E5"], "in", "large", 1000),
    "smalltick-2026": (["E3", "E4", "E5"], "in", "small", 1000),
    "unseen-2026": (["E3", "E4", "E5"], "unseen", None, 1000),
    "halfday-1128": (["E1"], "all", None, 1000),
}


def _rng(secret, *parts):
    h = hashlib.sha256(("|".join([secret, "events", *map(str, parts)])).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


class _TickerDay:
    def __init__(self, root, day, tok, close_s, rows2books, cache):
        p = os.path.join(root, day, f"{tok}.msg.npy")
        self.msg = np.load(p, mmap_mode="r")
        self.books = np.load(ensure_books(p, rows2books, cache, f"{day}_{tok}"), mmap_mode="r")
        self.close_s = close_s
        self.ev = classify(np.asarray(self.msg), np.asarray(self.books))
        self.an = analogue_counts(self.ev)


def freeze(root, secret, rows2books, cache, labels, kept_classes, q, settings=SETTINGS, n_override=None):
    """labels: {(day, tok): regime}. kept_classes: {setting: [class names]} (fixed in advance).
    Returns {setting: [cut dicts]} with exactly N cuts per setting."""
    with open(os.path.join(root, "days.json")) as f:
        days = {d["day"]: d for d in json.load(f)}
    cache_td = {}
    out = {}
    for name, (dlist, tset, regime, n_target) in settings.items():
        n_target = n_override or n_target
        elig = [(d, t) for d in dlist for t, m in sorted(days[d]["tickers"].items())
                if (tset == "all" or (tset == "in") == (not m.get("unseen", False)))
                and (regime is None or labels.get((d, t)) == regime)]
        cls_list = kept_classes[name]
        cuts, used = [], set()
        i = tries = 0
        while len(cuts) < n_target and tries < 200 * n_target:
            tries += 1
            rng = _rng(secret, name, i, tries)
            c = cls_list[i % len(cls_list)]
            low = (i // len(cls_list)) % 2 == 1
            d, tok = elig[int(rng.integers(len(elig)))]
            if (d, tok) not in cache_td:
                cache_td[(d, tok)] = _TickerDay(root, d, tok, days[d]["close_s"], rows2books, cache)
            td = cache_td[(d, tok)]
            T = int(rng.uniform(CUT_START_S, td.close_s) * NS)
            p_c = float(rng.uniform(P_LO, P_HI))
            ci = CLASSES.index(c)
            cand = np.flatnonzero((td.ev["t"] > T) & (td.ev["cls"] == ci) & ((td.an < q) if low else True))
            if not len(cand):
                continue
            acc = cand[rng.random(len(cand)) < p_c]
            if not len(acc):
                continue
            j = int(acc[0])
            t_cut = int(td.ev["t"][j]) + 1
            if (d, tok, t_cut) in used:
                continue
            if not precut_ok(td.msg, td.books, t_cut, td.close_s, H_GUARD):
                continue
            used.add((d, tok, t_cut))
            horizon = H_GUARD if rng.random() < GUARD_FRAC else H_SCORE
            cuts.append({"day": d, "ticker": tok, "t_cut_ns": t_cut, "cls": c, "low": bool(low),
                         "regime": labels.get((d, tok), "none"),
                         "analogues": int(td.an[j]), "p_c": round(p_c, 4), "horizon": horizon,
                         "event": {k: (td.ev[k][j].item() if hasattr(td.ev[k][j], "item") else td.ev[k][j])
                                   for k in ("end", "t", "cls", "eps", "side", "price", "oid", "foot", "depl", "tick")}})
            i += 1
        out[name] = sorted(cuts, key=lambda x: (x["day"], x["ticker"], x["t_cut_ns"]))
    return out


def sequential_shards(cuts, replicas):
    """One shard per (ticker-day, replica) holding that ticker-day's cuts in time order, across
    settings (a ticker-day can serve several settings)."""
    by = {}
    for s, lst in cuts.items():
        for k, c in enumerate(lst):
            by.setdefault((c["day"], c["ticker"]), []).append((c["t_cut_ns"], s, k))
    out = []
    for (d, t), lst in sorted(by.items()):
        lst.sort()
        for r in range(replicas):
            out.append({"day": d, "ticker": t, "replica": r, "cuts": [(s, k) for _, s, k in lst]})
    return out
