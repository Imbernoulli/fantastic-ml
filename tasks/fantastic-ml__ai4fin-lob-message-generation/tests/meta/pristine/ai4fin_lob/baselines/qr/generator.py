"""Queue-Reactive model (Noble, Rosenbaum & Souilmi 2026, arXiv 2603.24137) as a generator arm
for the order-book message generator interface.

Port of SaadSouilmi/Queue-Reactive @ 3080096 (MIT). File:line references below are to that commit;
PROVENANCE.md lists every ported piece and every deviation.

Model (cpp/include/qr_model.h, cpp/src/qr_model.cpp, cpp/src/simulation.cpp:216-300):
  state Phi = (imbalance bin of the best queues, spread state {1 tick, >=2 ticks});
  event  ~ Categorical(p^e(Phi)) over Add/Cancel at q+-1, q+-2 and Trade at q+-1 when the spread
           is one tick, Create_Bid/Create_Ask (one tick inside) when it is wider;
  size   ~ empirical pmf in MES units (1..50) per (Phi, e, q), times the level's MES;
  dt     ~ 5-component Gaussian mixture of log10(dt[ns]) per (Phi, e, q) (sample.cpp default
           use_mixture=true), floored at 10 ns.
Estimation (src/qr/preprocessing.py, src/qr/estimations.py, scripts/estimate_qr_params.py):
  maximum-likelihood frequencies, mean waiting times and empirical size pmfs per state,
  symmetrised bid<->ask; GMM(k=5) on log10(dt).

Deviations (all named in PROVENANCE.md): the trusted L3 engine replaces QR's own 4-level L2 book
(so the invariant-distribution regeneration of depleted levels is not needed); aggregate-volume
cancels are mapped to one L3 order; parameters are a per-ticker training prior updated per cut by
the same estimator run on same-day history; GMMs are fitted by EM on a 0.02-decade histogram.
"""
from __future__ import annotations

import bisect
import json
import math
import os
import time

import numpy as np

try:
    from lobkit.api import Action, ASK_DUMMY, BID_DUMMY
except ImportError:  # pragma: no cover - dev layouts
    from ..lobkit.api import Action, ASK_DUMMY, BID_DUMMY  # type: ignore

NS = 1_000_000_000
NUM_IMB = 21            # qr_model.h:117 (21 imbalance bins -1.0 .. 1.0)
MAX_SIZE = 50           # estimations.py:415 / qr_model.h:17
K_GMM = 5               # scripts/estimate_qr_params.py:10
# slots: MixtureDeltaT layout (qr_model.h:476-481)
#   0-3 Add q={-2,-1,1,2}; 4-7 Cancel q={-2,-1,1,2}; 8-9 Trade q={-1,1}; 10 Create_Bid; 11 Create_Ask
N_SLOT = 12
ADD, CAN, TRD, CB, CA = 0, 1, 2, 3, 4
SLOT_TYPE = np.array([ADD] * 4 + [CAN] * 4 + [TRD] * 2 + [CB, CA])
SLOT_Q = np.array([-2, -1, 1, 2, -2, -1, 1, 2, -1, 1, 0, 0])
MIRROR = np.array([3, 2, 1, 0, 7, 6, 5, 4, 9, 8, 11, 10])   # q -> -q, Create_Bid <-> Create_Ask
IMB_MIRROR = np.arange(NUM_IMB)[::-1].copy()                 # qr_model.cpp:41-44 (20 - idx)
LDT_LO, LDT_HI, LDT_STEP = 0.0, 12.0, 0.02                   # log10(dt ns) histogram grid
N_LDT = int(round((LDT_HI - LDT_LO) / LDT_STEP))
LDT_MID = LDT_LO + (np.arange(N_LDT) + 0.5) * LDT_STEP
TRAIN_WIN = (10 * 3600, 15 * 3600 + 1800)                   # preprocessing.py:514 (10:00-15:30)
HIST_START_S = 9 * 3600 + 35 * 60                            # per-cut history window start (09:35)
HIST_MAX_ROWS = 1_000_000                                    # per-cut cost cap (last rows)
PRIOR_PSEUDO = 2000.0                                        # prior pseudo-events per cut


def _tick_of(price):
    return 100 if price >= 10000 else 1


# ============================================================================ estimation
def _extract(rows, books, tick, t_lo, t_hi, max_rows=None):
    """preprocessing.mbp10_to_qr + the side/queue part of estimations.preprocess, on LOBSTER
    rows and the post-row books (pre-event book of row i = books[i-1]).

    Returns a dict of per-event arrays (before MES normalisation) or None."""
    t_all = np.asarray(rows[:, 0])
    lo = int(np.searchsorted(t_all, t_lo, side="left"))
    hi = int(np.searchsorted(t_all, t_hi, side="right"))
    lo = max(lo, 1)
    if max_rows is not None and hi - lo > max_rows:
        lo = hi - max_rows
    if hi - lo < 10:
        return None
    r = np.asarray(rows[lo:hi, :6], dtype=np.int64)
    typ = r[:, 1]
    keep = (typ >= 1) & (typ <= 4)          # preprocessing.py:517 (A/C/T only; hidden 'N' trades dropped)
    idx = np.nonzero(keep)[0]
    if len(idx) < 10:
        return None
    r = r[idx]
    pb = np.asarray(books[lo - 1 + idx], dtype=np.int64)   # pre-event book (preprocessing.py:328-357)
    ap, bp = pb[:, 0], pb[:, 2]
    ok = (ap != ASK_DUMMY) & (bp != BID_DUMMY) & (ap > bp)
    r, pb, ap, bp = r[ok], pb[ok], ap[ok], bp[ok]
    if len(r) < 10:
        return None
    t, typ, size, price, d = r[:, 0], r[:, 1], r[:, 3], r[:, 4], r[:, 5]
    # aggregate_trades (preprocessing.py:195-223): trades with the same (ts, price, side) summed
    is_t = typ == 4
    dup = np.zeros(len(r), dtype=bool)
    dup[1:] = is_t[1:] & is_t[:-1] & (t[1:] == t[:-1]) & (price[1:] == price[:-1]) & (d[1:] == d[:-1])
    if dup.any():
        grp = np.cumsum(~dup) - 1
        size = np.bincount(grp, weights=size).astype(np.int64)
        first = np.nonzero(~dup)[0]
        t, typ, price, d = t[first], typ[first], price[first], d[first]
        pb, ap, bp = pb[first], ap[first], bp[first]
    side = np.where(d == 1, -1, 1)   # 'B' -> -1, 'A' -> 1; type-4 direction = resting side (:113-128)
    s = (ap - bp) // tick            # spread in ticks
    c = np.where(s % 2 == 1, s // 2, s // 2 - 1)
    # price grid P_i relative to the mid (preprocessing.py:370-390) and event_queue_nbr (:430-433)
    on_grid = ((price - bp) % tick) == 0
    bid_ref = bp + c * tick
    ask_ref = ap - c * tick
    nbr = np.full(len(t), 99, dtype=np.int64)
    m_b = price <= bid_ref
    nbr[m_b] = -((bid_ref[m_b] - price[m_b]) // tick + 1)
    m_a = price >= ask_ref
    nbr[m_a] = (price[m_a] - ask_ref[m_a]) // tick + 1
    m_0 = (s % 2 == 0) & (price == bp + (s // 2) * tick)
    nbr[m_0] = 0
    valid = on_grid & (np.abs(nbr) <= 10)                  # drop_nulls(event_queue_nbr) (:525)
    valid &= (side * nbr) >= 0                             # estimations.py:187-195
    # event_q relative to the best queue (estimations.py:196-201)
    ev_q = np.where(nbr < 0, (price - bp) // tick - 1, np.where(nbr > 0, (price - ap) // tick + 1, -c))
    act = np.where(typ == 1, 0, np.where(typ == 4, 2, 1))  # A / C / T
    # queue volumes at the 4 grid levels from each best (compute_queue_levels, estimations.py:104-135)
    bpx, bsz = pb[:, 2::4], pb[:, 3::4]
    apx, asz = pb[:, 0::4], pb[:, 1::4]
    qb = np.zeros((len(t), 4), dtype=np.int64)
    qa = np.zeros((len(t), 4), dtype=np.int64)
    for k in range(4):
        qb[:, k] = np.where(bpx == (bp - k * tick)[:, None], bsz, 0).sum(1)
        qa[:, k] = np.where(apx == (ap + k * tick)[:, None], asz, 0).sum(1)
    sel = np.nonzero(valid)[0]
    return dict(t=t[sel], act=act[sel], side=side[sel], price=price[sel], size=size[sel],
                ev_q=ev_q[sel], s=s[sel], bp=bp[sel], ap=ap[sel], qb=qb[sel], qa=qa[sel])


def _mes_counts(ex):
    """Per-level raw event sizes (compute_median_event_sizes, estimations.py:36-70)."""
    out = {}
    if ex is None:
        return out
    lvl = np.abs(ex["ev_q"])
    for q in range(1, 5):
        v = ex["size"][lvl == q]
        if len(v):
            u, cnt = np.unique(v, return_counts=True)
            out[q] = (u, cnt)
    return out


def _merge_counts(acc, new):
    for q, (u, c) in new.items():
        if q in acc:
            u0, c0 = acc[q]
            uu = np.concatenate([u0, u])
            cc = np.concatenate([c0, c])
            uq, inv = np.unique(uu, return_inverse=True)
            acc[q] = (uq, np.bincount(inv, weights=cc).astype(np.int64))
        else:
            acc[q] = (u, c)
    return acc


def _median_from_counts(acc, default=100):
    mes = np.full(4, default, dtype=np.int64)
    n = np.zeros(4, dtype=np.int64)
    for q in range(1, 5):
        if q in acc:
            u, c = acc[q]
            cs = np.cumsum(c)
            tot = cs[-1]
            n[q - 1] = tot
            # KLL get_quantile(0.5) returns a retained item: the lower median
            mes[q - 1] = int(u[np.searchsorted(cs, (tot + 1) // 2 if tot % 2 else tot // 2)])
    mes = np.maximum(mes, 1)
    return mes, n


def _imb_index(imb):
    """compute_imbalance (estimations.py:138-156) == QRModel::get_imbalance_bin (qr_model.h:677-692)."""
    imb = np.clip(imb, -1.0, 1.0)
    neg = np.clip(np.floor(imb * 10.0).astype(np.int64) + 10, 0, 9)
    pos = np.clip(np.ceil(imb * 10.0).astype(np.int64) + 10, 11, 20)
    return np.where(imb == 0.0, 10, np.where(imb < 0, neg, pos))


def _events(ex, mes):
    """Rest of estimations.preprocess (:202-289) + daily_estimates filter (:292-300).

    Returns (imb_idx, spread_state 0/1, slot, size_mes, dt_ns) for the kept events."""
    if ex is None or len(ex["t"]) < 2:
        return None
    keep = np.abs(ex["ev_q"]) <= 2                           # :202
    t = ex["t"][keep]
    act, side, price, size = ex["act"][keep], ex["side"][keep], ex["price"][keep], ex["size"][keep]
    q, s, bp, ap = ex["ev_q"][keep], ex["s"][keep], ex["bp"][keep], ex["ap"][keep]
    qb, qa = ex["qb"][keep], ex["qa"][keep]
    if len(t) < 2:
        return None
    # queue levels in MES units, imbalance from q_-1 / q_1 (:209-210, :138-156)
    qm1 = np.ceil(qb[:, 0] / mes[0])
    qp1 = np.ceil(qa[:, 0] / mes[0])
    den = qm1 + qp1
    imb = np.where(den > 0, (qm1 - qp1) / np.maximum(den, 1), 0.0)
    imb_i = _imb_index(imb)
    dt = np.empty(len(t), dtype=np.float64)                # :212
    dt[0] = np.nan
    dt[1:] = np.diff(t).astype(np.float64)
    # event names (preprocessing.py:439-456)
    create = (act == 0) & (price > bp) & (price < ap)
    ev = np.where(create, np.where(side == 1, CA, CB), np.where(act == 0, ADD, np.where(act == 1, CAN, TRD)))
    # aggregate split trades: same ts and side tacked onto the first Trade (:214-230)
    is_tr = ev == TRD
    dupt = np.zeros(len(t), dtype=bool)
    dupt[1:] = is_tr[1:] & (t[1:] == t[:-1]) & (side[1:] == side[:-1]) & is_tr[:-1]
    gid = np.cumsum((is_tr & ~dupt) | ~is_tr)
    size = size.astype(np.float64)
    if dupt.any():
        gsum = np.bincount(gid, weights=size)
        size = np.where(is_tr, gsum[gid], size)
    k1 = ~dupt
    # "true add in spread sizes" (:232-250): adds at the same price following a create merge into it
    t, ev, side, price, size, q, s, imb_i, dt = (x[k1] for x in (t, ev, side, price, size, q, s, imb_i, dt))
    is_create = (ev == CB) | (ev == CA)
    not_add = ~((ev == ADD) | is_create)
    pchg = np.ones(len(t), dtype=bool)
    pchg[1:] = price[1:] != price[:-1]
    g2 = np.cumsum(is_create | pchg | not_add)
    has_c = np.bincount(g2, weights=is_create.astype(np.float64)) > 0
    gs = np.bincount(g2, weights=size)
    size = np.where(is_create, gs[g2], size)
    follow = (ev == ADD) & has_c[g2]
    k2 = ~follow
    t, ev, side, price, size, q, s, imb_i, dt = (x[k2] for x in (t, ev, side, price, size, q, s, imb_i, dt))
    # size in MES units (:252-256): |q|==1 -> MES_1, otherwise MES_2
    size_m = np.where(np.abs(q) == 1, np.ceil(size / mes[0]), np.ceil(size / mes[1]))
    # delta_t == 0 -> forward fill (:258-263)
    dt = np.where(dt == 0, np.nan, dt)
    good = ~np.isnan(dt)
    if not good.any():
        return None
    idxs = np.where(good, np.arange(len(dt)), 0)
    np.maximum.accumulate(idxs, out=idxs)
    dt = dt[idxs]
    # daily_estimates filter (:292-300): spread capped at 2; spread>=2 keeps creates with queue 0
    sp = np.minimum(s, 2)
    keep = ((sp == 1) | (((ev == CB) | (ev == CA)) & (q == 0))) & ~np.isnan(dt)
    # slots
    slot = np.full(len(t), -1, dtype=np.int64)
    q4 = np.select([q == -2, q == -1, q == 1, q == 2], [0, 1, 2, 3], default=-1)
    slot = np.where((ev == ADD) & (q4 >= 0), q4, slot)
    slot = np.where((ev == CAN) & (q4 >= 0), 4 + q4, slot)
    slot = np.where((ev == TRD) & (q == -1), 8, slot)
    slot = np.where((ev == TRD) & (q == 1), 9, slot)
    slot = np.where((ev == CB) & (q == 0), 10, slot)
    slot = np.where((ev == CA) & (q == 0), 11, slot)
    keep &= slot >= 0
    keep &= ((sp == 1) & (slot < 10)) | ((sp == 2) & (slot >= 10))
    return (imb_i[keep], (sp[keep] - 1).astype(np.int64), slot[keep],
            np.clip(size_m[keep], 1, MAX_SIZE).astype(np.int64), dt[keep])


def _empty_stats():
    return dict(counts=np.zeros((NUM_IMB, 2, N_SLOT)), dt_sum=np.zeros((NUM_IMB, 2)),
                dt_n=np.zeros((NUM_IMB, 2)), size_hist=np.zeros((NUM_IMB, 2, N_SLOT, MAX_SIZE)),
                ldt_hist=np.zeros((NUM_IMB, 2, N_SLOT, N_LDT)))


def _accumulate(stats, evs):
    if evs is None:
        return stats
    imb, sp, slot, sz, dt = evs
    if not len(imb):
        return stats
    cell = (imb * 2 + sp) * N_SLOT + slot
    stats["counts"] += np.bincount(cell, minlength=NUM_IMB * 2 * N_SLOT).reshape(NUM_IMB, 2, N_SLOT)
    st = imb * 2 + sp
    stats["dt_sum"] += np.bincount(st, weights=dt, minlength=NUM_IMB * 2).reshape(NUM_IMB, 2)
    stats["dt_n"] += np.bincount(st, minlength=NUM_IMB * 2).reshape(NUM_IMB, 2)
    stats["size_hist"] += np.bincount(cell * MAX_SIZE + (sz - 1),
                                      minlength=NUM_IMB * 2 * N_SLOT * MAX_SIZE).reshape(NUM_IMB, 2, N_SLOT, MAX_SIZE)
    x = np.log10(np.maximum(dt, 1.0))                      # fit_gmm floor=0: log10(dt) >= 0
    b = np.clip(((x - LDT_LO) / LDT_STEP).astype(np.int64), 0, N_LDT - 1)
    stats["ldt_hist"] += np.bincount(cell * N_LDT + b,
                                     minlength=NUM_IMB * 2 * N_SLOT * N_LDT).reshape(NUM_IMB, 2, N_SLOT, N_LDT)
    return stats


# ============================================================================ parameters
def _symmetrise_counts(c):
    """event_probabilities (estimations.py:383-409): pool the positive half with the mirrored
    negative half; denominators add the state totals of the sources where the event occurs."""
    tot = c.sum(-1)                                        # total_len_cat per (imb, spread)
    probs = np.zeros_like(c)
    for i in range(10, NUM_IMB):
        j = IMB_MIRROR[i]
        for sp in range(2):
            for sl in range(N_SLOT):
                a = c[i, sp, sl]
                b = c[j, sp, MIRROR[sl]]
                den = (tot[i, sp] if a > 0 else 0.0) + (tot[j, sp] if b > 0 else 0.0)
                if den > 0:
                    probs[i, sp, sl] = (a + b) / den
    # mirror to the negative half at load time (qr_model.cpp:93-99)
    for i in range(0, 10):
        probs[i] = probs[IMB_MIRROR[i]][:, MIRROR]
    return probs


def _symmetrise_pooled(h):
    """volumes_dist / group_delta_t (estimations.py:337-357, :418-463): samples of the mirrored
    negative half are pooled into the positive half; then mirrored back (qr_model.cpp:324-350)."""
    out = np.zeros_like(h)
    for i in range(10, NUM_IMB):
        j = IMB_MIRROR[i]
        out[i] = h[i] + h[j][:, MIRROR]
    for i in range(0, 10):
        out[i] = out[IMB_MIRROR[i]][:, MIRROR]
    return out


def _exp_lambda(dt_sum, dt_n):
    """exp_delta_t (estimations.py:327-335): mean dt per (|imbalance|, spread)."""
    lam = np.zeros((NUM_IMB, 2))
    for i in range(10, NUM_IMB):
        j = IMB_MIRROR[i]
        s_ = dt_sum[i] + (dt_sum[j] if j != i else 0)
        n_ = dt_n[i] + (dt_n[j] if j != i else 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam[i] = np.where(s_ > 0, n_ / np.maximum(s_, 1e-9), 0.0)
        lam[j] = lam[i]
    return lam


def _gmm_init(hist):
    """Deterministic start: component means at the 10/30/50/70/90% quantiles of the cell."""
    C = hist.shape[0]
    wts = hist / np.maximum(hist.sum(1, keepdims=True), 1e-12)
    cdf = np.cumsum(wts, 1)
    mu = _row_quantiles(cdf, (np.arange(K_GMM) + 0.5) / K_GMM)
    m1 = (wts * LDT_MID[None, :]).sum(1, keepdims=True)
    var = (wts * (LDT_MID[None, :] - m1) ** 2).sum(1, keepdims=True)
    sig = np.repeat(np.sqrt(np.maximum(var, 1e-4)) / 2.0, K_GMM, 1)
    return np.full((C, K_GMM), 1.0 / K_GMM), mu, sig


def _gmm_binned(hist, init=None, iters=60):
    """GaussianMixture(n_components=5) on log10(dt) (estimations.py:359-377), fitted by EM on the
    0.02-decade histogram of the cell. hist: [C, N_LDT] -> (w, mu, sig) each [C, K]."""
    x = LDT_MID[None, :]
    wts = hist / np.maximum(hist.sum(1, keepdims=True), 1e-12)
    if init is None:
        init = _gmm_init(hist)
    w, mu, sig = (np.array(a, dtype=np.float64, copy=True) for a in init)
    reg = 1e-6                                             # sklearn reg_covar default
    for _ in range(iters):
        z = (x[:, :, None] - mu[:, None, :]) / sig[:, None, :]
        logp = -0.5 * z * z - np.log(sig[:, None, :]) + np.log(np.maximum(w[:, None, :], 1e-300))
        mx = logp.max(2, keepdims=True)
        r = np.exp(logp - mx)
        r /= r.sum(2, keepdims=True)
        rw = r * wts[:, :, None]
        nk = rw.sum(1) + 1e-12
        w = nk / nk.sum(1, keepdims=True)
        mu = (rw * x[:, :, None]).sum(1) / nk
        var = (rw * (x[:, :, None] - mu[:, None, :]) ** 2).sum(1) / nk + reg
        # bin-width (Sheppard) floor keeps components from collapsing onto one bin
        sig = np.sqrt(np.maximum(var, LDT_STEP ** 2 / 12.0))
    return w, mu, sig


def _row_quantiles(cdf, qs):
    out = np.zeros((cdf.shape[0], len(qs)))
    for k, q in enumerate(qs):
        idx = (cdf < q).sum(1)
        out[:, k] = LDT_MID[np.clip(idx, 0, N_LDT - 1)]
    return out


def build_tables(stats, mes, prior_gmm=None, min_gmm=25):
    """Sampling tables from sufficient statistics (the files estimate_qr_params.py writes)."""
    probs = _symmetrise_counts(stats["counts"])
    lam = _exp_lambda(stats["dt_sum"], stats["dt_n"])
    sh = _symmetrise_pooled(stats["size_hist"])
    with np.errstate(divide="ignore", invalid="ignore"):
        pmf = sh / sh.sum(-1, keepdims=True)
    pmf = np.nan_to_num(pmf)
    size_cdf = np.cumsum(pmf, -1)
    lh = _symmetrise_pooled(stats["ldt_hist"])
    n_cell = lh.sum(-1)
    # fit the positive half only (the negative half is its mirror, qr_model.h:432-437)
    pos = np.zeros((NUM_IMB, 2, N_SLOT), dtype=bool)
    pos[10:] = n_cell[10:] >= min_gmm
    w = np.zeros((NUM_IMB, 2, N_SLOT, K_GMM))
    mu = np.zeros_like(w)
    sig = np.ones_like(w)
    if pos.any():
        init = _gmm_init(lh[pos])
        if prior_gmm is not None:
            pw, pmu, psig = (np.asarray(a)[pos] for a in prior_gmm)
            good = np.isfinite(pmu).all(1) & (pw.sum(1) > 0.5) & (psig > 0).all(1)
            init = tuple(np.where(good[:, None], pa, ia) for pa, ia in zip((pw, pmu, psig), init))
        fw, fmu, fsig = _gmm_binned(lh[pos], init=init, iters=40 if prior_gmm is not None else 80)
        w[pos], mu[pos], sig[pos] = fw, fmu, fsig
    for i in range(0, 10):
        j = IMB_MIRROR[i]
        w[i], mu[i], sig[i] = w[j][:, MIRROR], mu[j][:, MIRROR], sig[j][:, MIRROR]
    loaded = n_cell >= min_gmm
    for i in range(0, 10):
        loaded[i] = loaded[IMB_MIRROR[i]][:, MIRROR]
    return dict(probs=probs, lam=lam, size_cdf=size_cdf, size_ok=sh.sum(-1) > 0, gmm_w=w,
                gmm_mu=mu, gmm_sig=sig, gmm_loaded=loaded, mes=np.asarray(mes, dtype=np.int64))


# ============================================================================ shadow book
class Shadow:
    """Price-time L3 mirror of the stream's engine, used to plan a block of actions. Prices are in
    the context frame; orders created inside the block carry id 0 (unknown to us until resync)."""

    __slots__ = ("bp", "ap", "bq", "aq", "bvol", "avol", "next_id")

    def __init__(self, l3, next_id=None):
        self.next_id = next_id             # engine id of the next resting order, when known
        self.bp, self.ap = [], []          # ascending price lists
        self.bq, self.aq = {}, {}          # price -> list of [oid, size] in time priority
        self.bvol, self.avol = 0, 0
        if l3 is None or len(l3) == 0:
            return
        for oid, side, price, size in np.asarray(l3).tolist():
            if size <= 0:
                continue
            if side > 0:
                q = self.bq.get(price)
                if q is None:
                    q = self.bq[price] = []
                    bisect.insort(self.bp, price)
                q.append([oid, size])
                self.bvol += size
            else:
                q = self.aq.get(price)
                if q is None:
                    q = self.aq[price] = []
                    bisect.insort(self.ap, price)
                q.append([oid, size])
                self.avol += size

    def best_bid(self):
        return self.bp[-1] if self.bp else None

    def best_ask(self):
        return self.ap[0] if self.ap else None

    def level_vol(self, side, price):
        q = (self.bq if side > 0 else self.aq).get(price)
        return sum(o[1] for o in q) if q else 0

    def level_max(self, side, price):
        q = (self.bq if side > 0 else self.aq).get(price)
        return max(o[1] for o in q) if q else 0

    def _drop_level(self, side, price):
        if side > 0:
            del self.bq[price]
            self.bp.pop(bisect.bisect_left(self.bp, price))
        else:
            del self.aq[price]
            self.ap.pop(bisect.bisect_left(self.ap, price))

    def limit(self, side, price, size):
        """Engine LIMIT semantics. Returns rows emitted, or -1 if the engine would reject."""
        if side > 0:
            opp_prices, opp_q, opp_vol = self.ap, self.aq, self.avol
            crosses = lambda p: p <= price
            order = lambda: self.ap[0] if self.ap else None
        else:
            opp_prices, opp_q, opp_vol = self.bp, self.bq, self.bvol
            crosses = lambda p: p >= price
            order = lambda: self.bp[-1] if self.bp else None
        # plan fills (engine _plan_fills)
        left = size
        fills = 0
        filled = 0
        it = iter(opp_prices) if side > 0 else reversed(opp_prices)
        for p in it:
            if not crosses(p):
                break
            for o in opp_q[p]:
                take = min(left, o[1])
                fills += 1
                left -= take
                filled += take
                if left == 0:
                    break
            if left == 0:
                break
        if filled > 0 and filled == opp_vol:
            return -1                                      # empty_side
        # apply
        left = size
        while left > 0 and filled > 0:
            p = order()
            if p is None or not crosses(p):
                break
            q = opp_q[p]
            o = q[0]
            take = min(left, o[1])
            o[1] -= take
            left -= take
            if side > 0:
                self.avol -= take
            else:
                self.bvol -= take
            if o[1] == 0:
                q.pop(0)
                if not q:
                    self._drop_level(-side, p)
        rows = fills
        if left > 0:
            own_q, own_p = (self.bq, self.bp) if side > 0 else (self.aq, self.ap)
            q = own_q.get(price)
            if q is None:
                q = own_q[price] = []
                bisect.insort(own_p, price)
            if self.next_id is not None:
                q.append([self.next_id, left])
                self.next_id += 1
            else:
                q.append([0, left])
            if side > 0:
                self.bvol += left
            else:
                self.avol += left
            rows += 1
        return rows

    def cancel_pick(self, side, price, size, rng):
        """Draw an order at (side, price) uniformly among those with remaining >= size (engine
        CANCEL_LEVEL rule), apply the cancel. Returns (oid, remaining_before) or None."""
        qd = self.bq if side > 0 else self.aq
        q = qd.get(price)
        if not q:
            return None
        cands = [i for i, o in enumerate(q) if o[1] >= size]
        if not cands:
            return None
        i = cands[int(rng.random() * len(cands))]
        o = q[i]
        rem = o[1]
        if rem == size:
            tot_orders = sum(len(v) for v in qd.values())
            if tot_orders == 1:
                return None                                # empty_side
            q.pop(i)
            if not q:
                self._drop_level(side, price)
        else:
            o[1] -= size
        if side > 0:
            self.bvol -= size
        else:
            self.avol -= size
        return o[0], rem


def _cancel_action(t, side, price, size, pick):
    oid, rem = pick
    if oid:
        return Action.delete(t, oid) if size == rem else Action.cancel(t, oid, size)
    return Action.cancel_level(t, side, price, size)


# ============================================================================ sampler
def _qr_step(self, sh: Shadow):
    """One QR event on the shadow. Returns (action or None, rows) - None when the event is a
    no-op in QR's own book (cancel on an empty queue) or would be rejected by the engine."""
    tab, rng, tick = self.tab, self.rng, self.tick
    bb, ba = sh.best_bid(), sh.best_ask()
    if bb is None or ba is None:
        return None, 0, False
    vb = sh.level_vol(1, bb)
    va = sh.level_vol(-1, ba)
    imb = (vb - va) / (vb + va)                            # OrderBook::imbalance (orderbook.h:82-86)
    ii = _imb_index_scalar(imb)
    spread_t = (ba - bb) // tick
    sp = 0 if spread_t <= 1 else 1                         # min(spread-1, 1) (qr_model.h:603)
    tot = self.tot[ii, sp]
    if tot <= 0:
        return None, 0, False
    u = rng.random() * tot                                 # StateParams::sample_event (:102-106)
    slot = min(int(np.searchsorted(self.cum[ii, sp], u, side="left")), N_SLOT - 1)
    et, q = int(SLOT_TYPE[slot]), int(SLOT_Q[slot])
    mes = self.mes
    size = 1                                               # sample_order (:617-627)
    if spread_t == 1 and et in (ADD, CAN, TRD):
        if self.size_ok[ii, sp, slot]:
            size = int(np.searchsorted(self.size_cdf[ii, sp, slot], rng.random(), side="left")) + 1
        size *= mes[min(abs(q) - 1, 3)]
    elif et in (CB, CA):
        if self.size_ok[ii, sp, slot]:
            size = int(np.searchsorted(self.size_cdf[ii, sp, slot], rng.random(), side="left")) + 1
        size *= mes[0]
    size = max(1, int(size))
    if self.gmm_loaded[ii, sp, slot]:                      # MixtureDeltaT::sample (:441-465)
        cw = self.gmm_cw[ii, sp, slot]
        k = min(int(np.searchsorted(cw, rng.random(), side="right")), K_GMM - 1)
        ldt = max(1.0, self.gmm_mu[ii, sp, slot, k] + self.gmm_sig[ii, sp, slot, k] * rng.standard_normal())
        dt = int(10.0 ** ldt)
    else:
        dt = int(rng.exponential(1e8))                     # unloaded cell: Exp(1e-8 /ns) (:446-449)
    self.t += dt
    t = self.t
    # get_price (:709-717); QR Side::Bid = engine buy (+1), Side::Ask = engine sell (-1)
    if et == CB:
        px = bb + tick
        n = sh.limit(1, px, size)
        return (Action.limit(t, 1, px, size), n, True) if n >= 0 else (None, 0, True)
    if et == CA:
        px = ba - tick
        n = sh.limit(-1, px, size)
        return (Action.limit(t, -1, px, size), n, True) if n >= 0 else (None, 0, True)
    if q < 0:
        side, px = 1, bb + (1 + q) * tick
    else:
        side, px = -1, ba + (q - 1) * tick
    if et == ADD:                                          # OrderBook::apply_add (orderbook.cpp:117-129)
        n = sh.limit(side, px, size)
        return (Action.limit(t, side, px, size), n, True) if n >= 0 else (None, 0, True)
    if et == CAN:                                          # apply_cancel (:131-155), one L3 order
        mx = sh.level_max(side, px)
        if mx <= 0:
            return None, 0, True                           # empty queue: no-op in QR's book
        sz = min(size, mx)
        pick = sh.cancel_pick(side, px, sz, rng)
        if pick is None:
            return None, 0, True
        return _cancel_action(t, side, px, sz, pick), 1, True
    # Trade (apply_trade -> sweep_bid/sweep_ask, :157-269): marketable limit at the touch; the
    # unfilled remainder rests on the other side at that price, as QR's sweep does.
    n = sh.limit(-side, px, size)
    return (Action.limit(t, -side, px, size), n, True) if n >= 0 else (None, 0, True)


def _imb_index_scalar(imb):
    if imb == 0.0:
        return 10
    if imb < 0.0:
        return min(max(int(math.floor(max(imb, -1.0) * 10.0)) + 10, 0), 9)
    return min(max(int(math.ceil(min(imb, 1.0) * 10.0)) + 10, 11), 20)


def _fill_empty_states(p):
    """A state with no estimated events (never visited in the data) takes the event law of the
    nearest visited imbalance bin of the same spread state (the C++ sampler is undefined there:
    lower_bound on an empty table)."""
    p = p.copy()
    tot = p.sum(-1)
    for sp in range(2):
        have = np.nonzero(tot[:, sp] > 0)[0]
        src_sp = sp
        if not len(have):
            src_sp = 1 - sp
            have = np.nonzero(tot[:, src_sp] > 0)[0]
            if not len(have):
                continue
        for i in range(NUM_IMB):
            if tot[i, sp] <= 0:
                j = have[np.argmin(np.abs(have - i))]
                p[i, sp] = p[j, src_sp]
    return p


class _Stream:
    def __init__(self, tab, tick, rng):
        self.tick = int(tick)
        self.rng = rng
        self.t = 0
        p = _fill_empty_states(tab["probs"])
        self.cum = np.cumsum(p, -1)
        self.tot = p.sum(-1)
        self.next_id = None
        self.size_cdf = tab["size_cdf"]
        self.size_ok = tab["size_ok"]
        self.mes = [int(x) for x in tab["mes"]]
        self.gmm_loaded = tab["gmm_loaded"]
        self.gmm_cw = np.cumsum(tab["gmm_w"], -1)
        self.gmm_mu = tab["gmm_mu"]
        self.gmm_sig = tab["gmm_sig"]
        self.tab = tab

    step = _qr_step


# ============================================================================ fit helpers
def _token_features(rows, books, tick, t_lo, t_hi):
    """Activity / spread / price features used to pick the nearest trained ticker for an
    unseen token (not part of QR; see PROVENANCE)."""
    t = np.asarray(rows[:, 0])
    lo = int(np.searchsorted(t, t_lo, side="left"))
    hi = int(np.searchsorted(t, t_hi, side="right"))
    if hi - lo < 100:
        return None
    typ = np.asarray(rows[lo:hi, 1])
    n14 = int(((typ >= 1) & (typ <= 4)).sum())
    dur = max((t[hi - 1] - t[lo]) / NS, 1.0)
    step = max(1, (hi - lo) // 20000)
    b = np.asarray(books[lo:hi:step])
    ok = (b[:, 0] != ASK_DUMMY) & (b[:, 2] != BID_DUMMY)
    if not ok.any():
        return None
    spr = (b[ok, 0] - b[ok, 2]) / tick
    mid = (b[ok, 0] + b[ok, 2]) / 2.0
    return np.array([math.log(max(n14 / dur, 1e-3)), math.log(max(float(np.median(spr)), 1.0)),
                     math.log(max(float(np.median(mid)) / tick, 1.0))])



def _day_data(train, d, token, tries=6):
    """train.rows/books with retries: the shared size-capped book cache can evict a file between
    its build and its load (FileNotFoundError); a fresh call rebuilds it. None if it keeps failing."""
    for k in range(tries):
        try:
            rows = train.rows(d, token)
            books = train.books(d, token)
            return rows, books
        except (FileNotFoundError, OSError, ValueError):
            time.sleep(1.0 + 2 * k)
    return None, None

def _fit_token(args):
    """Worker: QR sufficient statistics for one ticker over all its training days (two passes,
    as daily_estimates.py computes MES over all files before the per-day statistics)."""
    train, token, days, ckpt_dir = args
    t0 = time.time()
    acc = {}
    feats = []
    data = []
    for d in days:
        rows, books = _day_data(train, d, token)
        if rows is None or len(rows) < 1000:
            continue
        tick = 100
        ex = _extract(rows, books, tick, TRAIN_WIN[0] * NS, TRAIN_WIN[1] * NS)
        _merge_counts(acc, _mes_counts(ex))
        f = _token_features(rows, books, tick, TRAIN_WIN[0] * NS, TRAIN_WIN[1] * NS)
        if f is not None:
            feats.append(f)
        data.append(d)
        del ex
    mes, nmes = _median_from_counts(acc)
    stats = _empty_stats()
    for d in data:
        rows, books = _day_data(train, d, token)
        if rows is None:
            continue
        ex = _extract(rows, books, 100, TRAIN_WIN[0] * NS, TRAIN_WIN[1] * NS)
        _accumulate(stats, _events(ex, mes))
        del ex
    tab = build_tables(stats, mes)
    out = dict(mes=mes, feat=(np.mean(feats, 0) if feats else np.zeros(3)), gmm_w=tab["gmm_w"],
               gmm_mu=tab["gmm_mu"], gmm_sig=tab["gmm_sig"], **stats)
    path = os.path.join(ckpt_dir, f"qr_{token}.npz")
    tmp = path + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return token, len(data), time.time() - t0


def _fork_map(fn, items, n_workers, deadline=None):
    """Run fn(item) in forked worker processes (the function and items are inherited through
    fork, so nothing but integers and small result tuples is pickled - the generator module may be
    loaded from a path and not be importable by name). Yields (index, result or Exception)."""
    import multiprocessing as mp
    import queue as _q
    ctx = mp.get_context("fork")
    tasks, results = ctx.Queue(), ctx.Queue()
    for i in range(len(items)):
        tasks.put(i)
    for _ in range(n_workers):
        tasks.put(None)

    def work():
        while True:
            i = tasks.get()
            if i is None:
                return
            try:
                results.put((i, fn(items[i])))
            except Exception as e:  # report and continue
                results.put((i, RuntimeError(repr(e))))

    procs = [ctx.Process(target=work, daemon=True) for _ in range(min(n_workers, len(items)))]
    for p in procs:
        p.start()
    got = 0
    try:
        while got < len(items):
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                break
            try:
                i, r = results.get(timeout=5.0 if left is None else max(0.1, min(5.0, left)))
            except _q.Empty:
                if not any(p.is_alive() for p in procs):
                    break
                continue
            got += 1
            yield i, r
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5)


def _n_workers():
    env = os.environ.get("LOB_FIT_WORKERS")
    if env:
        return max(1, int(env))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


FIRST_BLOCK = 24


def _next_id(st, prev):
    """Engine ids of new resting orders are sequential: the next one is the largest id of a
    type-1 row this stream's engine emitted, plus one (unknown before the first such row)."""
    if any(r == "unknown_id" for _, r in (st.rejects or [])):
        return None
    r = st.rows
    if r is None or len(r) == 0:
        return prev
    ids = r[r[:, 1] == 1, 2]
    if not len(ids):
        return prev
    return int(ids.max()) + 1


# ============================================================================ generator
class Generator:
    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir
        self._priors = None
        self._tables = {}
        self._streams = {}

    # ------------------------------------------------------------------ fit
    def fit(self, train, meter, seed):
        os.makedirs(self.ckpt_dir, exist_ok=True)
        np.random.seed(seed)
        by_tok = {}
        for d, _era in train.days():
            for tok in train.tickers(d):
                by_tok.setdefault(tok, []).append(d)
        todo = [tok for tok in sorted(by_tok)
                if not os.path.exists(os.path.join(self.ckpt_dir, f"qr_{tok}.npz"))]
        items = [(train, tok, by_tok[tok], self.ckpt_dir) for tok in todo]
        deadline = None if meter is None else time.monotonic() + meter.remaining() - 30
        log = []
        for i, r in _fork_map(_fit_token, items, min(_n_workers(), max(1, len(items))), deadline):
            if isinstance(r, Exception):
                log.append(dict(token=todo[i], error=str(r)))
            else:
                tok, nd, dt = r
                log.append(dict(token=tok, days=nd, seconds=round(dt, 1)))
        with open(os.path.join(self.ckpt_dir, "qr_fit_log.json"), "w") as f:
            json.dump(log, f, indent=1)

    # ------------------------------------------------------------------ sampling
    def _load(self):
        if self._priors is not None:
            return
        pri = {}
        for fn in sorted(os.listdir(self.ckpt_dir)):
            if fn.startswith("qr_") and fn.endswith(".npz"):
                z = np.load(os.path.join(self.ckpt_dir, fn))
                pri[fn[3:-4]] = {k: z[k] for k in z.files}
        if not pri:
            raise RuntimeError("QR: no fitted tickers in ckpt_dir")
        self._priors = pri
        for tok, p in pri.items():
            p["gmm"] = (p["gmm_w"], p["gmm_mu"], p["gmm_sig"])
        self._feat_tok = list(pri)
        F = np.stack([pri[t]["feat"] for t in self._feat_tok])
        self._feat_mu = F.mean(0)
        self._feat_sd = F.std(0) + 1e-6
        self._feat = (F - self._feat_mu) / self._feat_sd

    def _prior_for(self, ctx, feat):
        if ctx.token in self._priors:
            return self._priors[ctx.token]
        if feat is None:
            return self._priors[self._feat_tok[0]]
        z = (feat - self._feat_mu) / self._feat_sd
        j = int(np.argmin(((self._feat - z) ** 2).sum(1)))
        return self._priors[self._feat_tok[j]]

    def _calibrate(self, ctx):
        """Same estimator on the same-day history (09:35 -> cut), combined with the ticker's
        training statistics as PRIOR_PSEUDO pseudo-events."""
        since = max(600.0, ctx.tod_s - HIST_START_S)   # 09:35 -> cut, at least 10 minutes
        hr, hb = ctx.history(since)
        tick = int(ctx.tick)
        t_lo = -int(since * NS)
        feat = _token_features(hr, hb, tick, t_lo, 0)
        prior = self._prior_for(ctx, feat)
        ex = _extract(hr, hb, tick, t_lo, 0, max_rows=HIST_MAX_ROWS)
        acc = _mes_counts(ex)
        mes_h, n_h = _median_from_counts(acc)
        mes = np.where(n_h >= 100, mes_h, prior["mes"]).astype(np.int64)
        stats = _accumulate(_empty_stats(), _events(ex, mes))
        n_prior = float(prior["counts"].sum())
        lam = PRIOR_PSEUDO / max(n_prior, 1.0)
        post = {k: stats[k] + lam * prior[k] for k in ("counts", "dt_sum", "dt_n", "size_hist", "ldt_hist")}
        tab = build_tables(post, mes, prior_gmm=prior["gmm"])
        return tab

    def begin_cut(self, contexts):
        self._load()
        for c in contexts:
            if c.key not in self._tables:
                self._tables[c.key] = self._calibrate(c)

    def propose(self, states, max_rows, rng):
        self._load()
        out = []
        for st in states:
            ctx = st.context
            key = ctx.key
            s = self._streams.get(key)
            if s is None:
                tab = self._tables.get(key)
                if tab is None:
                    tab = self._tables[key] = self._calibrate(ctx)
                s = self._streams[key] = _Stream(tab, ctx.tick, np.random.default_rng(int(rng.integers(1 << 62))))
            s.t = max(s.t, int(st.book.t))
            s.next_id = _next_id(st, s.next_id)
            sh = Shadow(st.book.l3(), s.next_id)
            need = max(1, min(max_rows, st.target - st.n_new))
            acts = []
            rows = 0
            it = 0
            # until the engine has shown us one of its new ids, keep the block short: orders
            # created inside it can only be cancelled through CANCEL_LEVEL
            cap = 4 * max_rows if s.next_id is not None else min(4 * max_rows, FIRST_BLOCK)
            while rows < need and len(acts) < cap and it < 8 * max_rows + 64:
                it += 1
                a, n, ok = s.step(sh)
                if not ok:
                    break
                if a is not None:
                    acts.append(a)
                    rows += n
            out.append(acts)
        return out
