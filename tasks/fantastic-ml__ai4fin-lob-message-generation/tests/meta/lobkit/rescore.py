"""Re-score saved rollouts host-side and compute paired SEs.

Rollout rows (types 1-5, engine ids) are replayed from each context's cut L3 to rebuild the books,
so a trial only has to ship its rows. Per-context es values are kept for the acceptance tests:

  SE = sqrt(SE_cluster^2 + SD_seed^2 * (1/n_a + 1/n_b)),
  SE_cluster = jackknife over ticker-days of the mean paired per-context difference.

  python -m lobkit.rescore --runs NAME=ROLLOUT_ROOT ... --shard-cache DIR --cuts cuts.json --out per_context.json
  (ROLLOUT_ROOT holds shards/sXXX/rN/<key>.rows.npy, i.e. an extracted rollouts.tar.zst or a trial work dir)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import driver, scorer
from .score import _cut_dict, score_setting


def rebuild_books(meta, l3, rows):
    e = driver._engine_from(meta, l3, seed=0)
    from .replay import row_to_action
    books = np.empty((len(rows), 40), dtype=np.int64)
    out_rows = []
    k = 0
    for r in rows:
        a = row_to_action(r, {})
        if a is None:
            continue
        if a[0] in ("CANCEL", "DELETE", "EXECUTE"):
            a = (a[0], a[1], int(r[2])) + tuple(a[3:])
        em, rej = e.apply(a)
        if rej is not None:
            raise RuntimeError(f"replay rejected a generated row ({rej}): {r.tolist()}")
        books[k] = e.top(10)
        out_rows.append(r)
        k += 1
    return np.array(out_rows, dtype=np.int64).reshape(-1, 6), books[:k]


def load_run(root, shard_cache, replicas=4):
    """Rollouts of one trial (rows-only archives are fine), completed with the same CST fallback
    and seeds as the trial itself."""
    from types import SimpleNamespace
    from .trial import collect
    idx_all = []
    for sdir in sorted(os.listdir(os.path.join(shard_cache, "shards"))):
        idx = json.load(open(os.path.join(shard_cache, "shards", sdir, "index_full.json")))
        for x in idx:
            x["shard"] = int(sdir[1:])
        idx_all += idx
    args = SimpleNamespace(work=root, shard_cache=shard_cache, replicas=replicas)
    return collect(args, idx_all)


def per_context_es(data, setting, k):
    ctxs = [c for c in data.values() if c["index"]["setting"] == setting]
    ctxs.sort(key=lambda c: c["index"]["key"])
    sc = [dict(real=c["real"], rollouts=c["rollouts"], cut=_cut_dict(c), tick=c["index"]["tick"]) for c in ctxs]
    m, per = scorer.es_setting(sc, k)
    groups = [f"{c['index']['day']}/{c['index']['token']}" for c in ctxs]
    keys = [c["index"]["key"] for c in ctxs]
    blocks = [f"{c['index']['day']}/{c['index']['t_cut_ns']}" for c in ctxs]
    return keys, groups, per, blocks


def jackknife_se(diff, groups):
    """Delete-one-cluster jackknife SE of the mean of `diff` (clusters = ticker-days)."""
    diff = np.asarray(diff, float)
    g = np.asarray(groups)
    ug = np.unique(g)
    if len(ug) < 2:
        return float("nan")
    est = np.array([diff[g != u].mean() for u in ug])
    G = len(ug)
    return float(np.sqrt((G - 1) / G * np.sum((est - est.mean()) ** 2)))


def twoway_se(diff, groups, blocks):
    """Two-way clustered jackknife SE (Cameron-Gelbach-Miller): ticker-day x (day, cut block).
    All tickers of a block share one cut time, so market-wide moves correlate contexts across
    tickers; V = V_ticker_day + V_block - V_intersection, floored at the larger one-way V."""
    if blocks is None:
        return jackknife_se(diff, groups)
    g, b = np.asarray(groups), np.asarray(blocks)
    inter = np.char.add(np.char.add(g.astype(str), "|"), b.astype(str))
    vg, vb, vi = (jackknife_se(diff, x) ** 2 for x in (g, b, inter))
    if np.isnan(vi):
        vi = 0.0
    return float(np.sqrt(max(vg + vb - vi, vg, vb)))


def paired_se(per_a, per_b, groups, sd_seed=0.0, n_a=1, n_b=1, blocks=None):
    d = np.asarray(per_a) - np.asarray(per_b)
    se_c = twoway_se(d, groups, blocks)
    return float(np.mean(d)), float(np.sqrt(se_c ** 2 + sd_seed ** 2 * (1.0 / n_a + 1.0 / n_b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=ROOT")
    ap.add_argument("--shard-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replicas", type=int, default=4)
    a = ap.parse_args()
    res = {}
    for spec in a.runs:
        name, root = spec.split("=", 1)
        data = load_run(root, a.shard_cache, a.replicas)
        settings = sorted({c["index"]["setting"] for c in data.values()})
        res[name] = {"scores": {}, "per_context": {}}
        for s in settings:
            sub = [c for c in data.values() if c["index"]["setting"] == s]
            res[name]["scores"][s] = {k: v for k, v in score_setting(sub, long=(s == "long-2026")).items()
                                      if k != "l1_per_score"}
            for k in ((500, 1000, 2000) if s == "long-2026" else (10, 100, 500)):
                keys, groups, per, blocks = per_context_es(data, s, k)
                res[name]["per_context"][f"{s}/es{k}"] = dict(keys=keys, groups=groups, blocks=blocks,
                                                              es=per.tolist())
        print(name, json.dumps({s: {k: round(v, 4) for k, v in d.items() if isinstance(v, float)}
                                for s, d in res[name]["scores"].items()}))
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
