"""Frozen evaluation cuts.

Cut times are drawn uniformly in CONTINUOUS time from a secret seed (not a public grid), so a
per-ticker-day summary table of the sealed sessions cannot be keyed to the cuts.

Blocks: on each (setting, day) the cuts come in blocks; every eligible ticker of the day is cut at
the block's common time t*. A sampling process only ever holds whole blocks and never two blocks of
the same day, so no context can see another ticker's same-day data past its own cut. Pre-cut rules
(lobkit.data.precut_ok) drop individual ticker-cuts silently; blocks are added until the setting has
N contexts, and the last block is trimmed at random to exactly N.

Regime labels per ticker-day come from the time-weighted 09:35-10:00 spread (< 1.3 ticks large,
>= 2 ticks small, otherwise unlabelled), i.e. from data before any cut.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from .data import CUT_START_S, NS, ensure_books, precut_ok
from .daystats import regime_stats

SETTINGS = {
    # name: (eval days, ticker set, regime filter, N, horizon)
    "nextday-1212": (["E2"], "in", None, 256, 500),
    "largetick-2026": (["E3", "E4", "E5"], "in", "large", 256, 500),
    "smalltick-2026": (["E3", "E4", "E5"], "in", "small", 256, 500),
    "unseen-2026": (["E3", "E4", "E5"], "unseen", None, 256, 500),
    "halfday-1128": (["E1"], "all", None, 256, 500),
    "long-2026": (["E3", "E4", "E5"], "in", None, 64, 2000),
}


def _rng(secret: str, *parts) -> np.random.Generator:
    h = hashlib.sha256(("|".join([secret, *map(str, parts)])).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def regime_labels(root, days_json, rows2books, cache):
    out = {}
    for d in days_json:
        for tok in d["tickers"]:
            m = np.load(os.path.join(root, d["day"], f"{tok}.msg.npy"), mmap_mode="r")
            b = np.load(ensure_books(os.path.join(root, d["day"], f"{tok}.msg.npy"), rows2books,
                                     cache, f"{d['day']}_{tok}"), mmap_mode="r")
            r = regime_stats(m, b)
            out[(d["day"], tok)] = (r or {}).get("regime", "none")
    return out


def freeze(root: str, secret: str, rows2books: str, cache: str, settings=SETTINGS):
    """Returns {setting: [ {day, t_cut_ns, tickers[], horizon}, ... ]} with exactly N contexts."""
    with open(os.path.join(root, "days.json")) as f:
        days = {d["day"]: d for d in json.load(f)}
    labels = regime_labels(root, list(days.values()), rows2books, cache)
    out = {}
    for name, (dlist, tset, regime, n_target, horizon) in settings.items():
        blocks = []
        total = 0
        per_day_quota = {d: n_target / len(dlist) for d in dlist}
        made = {d: 0 for d in dlist}
        rounds = 0
        while total < n_target and rounds < 400:
            rounds += 1
            # next block on the day furthest below its quota
            d = min(dlist, key=lambda x: made[x] / per_day_quota[x])
            info = days[d]
            elig = [t for t, m in sorted(info["tickers"].items())
                    if (tset == "all" or (tset == "in") == (not m.get("unseen", False)))
                    and (regime is None or labels[(d, t)] == regime)]
            if not elig:
                made[d] = 1e18
                continue
            rng = _rng(secret, name, d, rounds)
            t_star = int(rng.uniform(CUT_START_S, info["close_s"]) * NS)
            kept = []
            for t in elig:
                m = np.load(os.path.join(root, d, f"{t}.msg.npy"), mmap_mode="r")
                b = np.load(ensure_books(os.path.join(root, d, f"{t}.msg.npy"), rows2books, cache, f"{d}_{t}"),
                            mmap_mode="r")
                if precut_ok(m, b, t_star, info["close_s"], horizon):
                    kept.append(t)
            if not kept:
                continue
            blocks.append({"day": d, "t_cut_ns": t_star, "tickers": kept, "horizon": horizon})
            made[d] += len(kept)
            total += len(kept)
        # trim to exactly N
        extra = total - n_target
        rng = _rng(secret, name, "trim")
        while extra > 0:
            last = blocks[-1]
            if len(last["tickers"]) <= extra:
                blocks.pop()
                extra -= len(last["tickers"])
            else:
                drop = set(rng.choice(len(last["tickers"]), size=extra, replace=False).tolist())
                last["tickers"] = [t for i, t in enumerate(last["tickers"]) if i not in drop]
                extra = 0
        out[name] = blocks
    return out, {f"{d}/{t}": v for (d, t), v in labels.items()}


def shards(cuts: dict, max_streams: int = 256):
    """Pack blocks into sampling shards: no shard holds two blocks of the same day."""
    allb = [(s, i, b) for s, bl in cuts.items() for i, b in enumerate(bl)]
    allb.sort(key=lambda x: -len(x[2]["tickers"]))
    out = []
    for s, i, b in allb:
        for sh in out:
            if b["day"] not in sh["days"] and sh["n"] + len(b["tickers"]) <= max_streams:
                sh["blocks"].append((s, i))
                sh["days"].add(b["day"])
                sh["n"] += len(b["tickers"])
                break
        else:
            out.append({"blocks": [(s, i)], "days": {b["day"]}, "n": len(b["tickers"])})
    return [{"blocks": sh["blocks"], "n": sh["n"]} for sh in out]
