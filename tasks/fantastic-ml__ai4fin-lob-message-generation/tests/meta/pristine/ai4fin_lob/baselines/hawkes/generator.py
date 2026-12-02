"""Compound Hawkes process LOB model (Jain, Firoozye, Kochems & Treleaven 2023, arXiv 2312.08927)
as a generator arm.

Port of konqr/lobSimulations @ f0d5b22 (MIT), src/backup/hawkes/ (and the estimators it consumes
from src/fit/ConditionalLeastSquaresLogLin.py at the same commit), on X-DataInitiative/tick
@ a40d19f8 (cumulants for the NPHC sign graph). File:line references are to those commits;
PROVENANCE.md lists every ported piece and every deviation.

Model:
  12-dimensional Hawkes process over {lo_deep, co_deep, lo_top, co_top, mo, lo_inspread} x {Ask,
  Bid} (dataLoader.load12DTimestamps), power-law kernels with cutoff
      phi_ij(t) = sign_ij * alpha_ij / (1 + gamma_ij t)^beta_ij
  (simulate_optimized.powerLawCutoff), time-of-day multipliers per half hour, in-spread intensity
  scaled by (spread / avgSpread)^spreadBeta and switched off below two ticks, exogenous baselines
  mu = (I - ||phi||^T) lambda_bar; order sizes "geometric + dirac deltas at round sizes" (the
  compound part); cancels remove a uniformly drawn resting order of the level.
Estimation: conditional least squares on a log-linear lag grid with OSQP (sign bounds from NPHC,
  stationarity bounds), then a norm-constrained power-law-with-cutoff fit per kernel
  (inference.ParametricFit.run), TOD multipliers, order-size fits (fitOrderSizeDistris).
Sampling: Ogata thinning (simulate_optimized.thinningOgataIS2, one jump per call as simulate_optimized
  does) driven by the live (shadow) book's spread; events become engine Actions as createLOB applies
  them to the touch / deep levels.
"""
from __future__ import annotations

import bisect
import json
import math
import os
import time
from collections import deque

import numpy as np

try:
    from lobkit.api import Action, ASK_DUMMY, BID_DUMMY
except ImportError:  # pragma: no cover
    from ..lobkit.api import Action, ASK_DUMMY, BID_DUMMY  # type: ignore

NS = 1_000_000_000
OPEN_S = 9.5 * 3600                     # dataLoader.py:177 offset (times are seconds after 09:30)
DAY_S = 23400.0                         # inference.py:149-150
COLS = ["lo_deep_Ask", "co_deep_Ask", "lo_top_Ask", "co_top_Ask", "mo_Ask", "lo_inspread_Ask",
        "lo_inspread_Bid", "mo_Bid", "co_top_Bid", "lo_top_Bid", "co_deep_Bid", "lo_deep_Bid"]
NC = 12
SIDE_ASK = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
KIND = ["lo_deep", "co_deep", "lo_top", "co_top", "mo", "lo_inspread",
        "lo_inspread", "mo", "co_top", "lo_top", "co_deep", "lo_deep"]
MIRROR = np.arange(NC)[::-1].copy()     # Ask <-> Bid of the same kind
OTH = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]  # ConditionalLeastSquaresLogLin.py:579 (cols[:5] + cols[7:])
# log-linear lag grid (ConditionalLeastSquaresLogLin.py:103-111, inference.py:168-173)
_NUM_DP, _MIN_LAG, _MAX_LAG = 10, 1e-3, 500.0
_TG_LIN = np.linspace(0, _MIN_LAG, _NUM_DP)
_TG_LOG = np.exp(np.linspace(np.log(_MIN_LAG), np.log(_MAX_LAG), _NUM_DP))
TIMEGRID = np.append(_TG_LIN[:-1], _TG_LOG)                      # 19 points
DELTA = TIMEGRID[1] - TIMEGRID[0]                                # bin width (~111 us)
TG_NEW = np.floor(TIMEGRID / DELTA).astype(np.longlong)          # :35
N_LAG = len(TG_NEW) - 1                                          # 18 lag bins
N_FEAT = 1 + N_LAG * NC                                          # constant + 18 x 12
TG_LEN = np.diff(TIMEGRID)
TG_MID = TIMEGRID[:-1] + TG_LEN / 2
KERNEL_WINDOW_S = 10.0                                           # simulate_optimized.py:131-136
ROUND_LO = [1, 10, 50, 100]                                      # ConditionalLeastSquaresLogLin.py:806
ROUND_MO = [1, 10, 50, 100, 200]                                 # :807
MAX_ORDER = 10000                                                # simulate.py:397 range(1, 10000)
HIST_START_S = 9 * 3600 + 35 * 60
HIST_MAX_ROWS = 1_000_000
PRIOR_TAU_S = 600.0                                              # pseudo-duration of the prior rate


# ============================================================================ 12-D events
def classify(rows, books, t_lo_ns, t_hi_ns, max_rows=None, auction=True):
    """dataLoader.Loader.load + load12DTimestamps (dataLoader.py:63-113, :171-215) on LOBSTER rows
    and post-row books. Returns dict(time [s after 09:30], cls, size, spread_pre [$]) sorted by time
    (an event can belong to more than one class, as the concatenation upstream allows) and the
    per-row arrays the spread-beta EDA needs."""
    t_all = np.asarray(rows[:, 0])
    lo = int(np.searchsorted(t_all, t_lo_ns, side="left"))
    hi = int(np.searchsorted(t_all, t_hi_ns, side="right"))
    if max_rows is not None and hi - lo > max_rows:
        lo = hi - max_rows
    lo = max(lo, 1)
    if hi - lo < 10:
        return None
    r = np.asarray(rows[lo:hi, :6], dtype=np.int64)
    typ = r[:, 1]
    if auction:
        # trading window: from the opening cross (first type 6) to the closing one (:80-88)
        six = np.nonzero(typ == 6)[0]
        if len(six):
            a1 = six[0]
            a2 = six[1] if len(six) > 1 else len(r) - 1
            if a2 > a1:
                lo += a1
                r = r[a1:a2 + 1]
                typ = r[:, 1]
    b = np.asarray(books[lo - 1:lo + len(r)], dtype=np.int64)   # b[0] = book before the first row
    post = b[1:]
    prev = b[:-1]
    t = r[:, 0] / NS - OPEN_S
    price, d, size = r[:, 4], r[:, 5], r[:, 3]
    a1p, b1p = post[:, 0], post[:, 2]
    a2p, b2p = post[:, 4], post[:, 6]
    bid_diff = post[:, 2] - prev[:, 2]
    ask_diff = post[:, 0] - prev[:, 0]
    bid_diff2 = post[:, 6] - prev[:, 6]
    ask_diff2 = post[:, 4] - prev[:, 4]
    real = (a1p != ASK_DUMMY) & (b1p != BID_DUMMY) & (prev[:, 0] != ASK_DUMMY) & (prev[:, 2] != BID_DUMMY)
    spread_pre = (prev[:, 0] - prev[:, 2]) / 10000.0              # Ask1 - Bid1 + BidDiff - AskDiff ($)
    is_lo = typ == 1
    is_co = (typ == 2) | (typ == 3)
    is_mo = typ == 4
    # "Price/10000 <= Ask Price 1 + 1e-3 and >= Bid Price 1 - 1e-3" (dollars)
    at_top = (price <= a1p + 10) & (price >= b1p - 10)
    out_t, out_c, out_s, out_sp = [], [], [], []
    for s_ in (1, -1):
        side = "Bid" if s_ == 1 else "Ask"
        on = d == s_
        p2 = b2p if s_ == 1 else a2p
        diff = bid_diff if s_ == 1 else ask_diff
        close2 = np.isclose(price / 10000.0, p2 / 10000.0)        # np.isclose(x.Price/10000, Price 2)
        lo_deep = is_lo & on & close2
        co_deep = is_co & on & (close2 | ((bid_diff2 < 0) & (bid_diff == 0)) | ((ask_diff2 > 0) & (ask_diff == 0)))
        lo_ins = is_lo & on & ((bid_diff > 0) | (ask_diff < 0))
        lo_top = is_lo & on & at_top & (diff == 0)
        co_top = is_co & on & at_top
        mo = is_mo & on
        for name, m in (("lo_deep", lo_deep), ("co_deep", co_deep), ("lo_top", lo_top),
                        ("co_top", co_top), ("mo", mo), ("lo_inspread", lo_ins)):
            m = m & real
            idx = np.nonzero(m)[0]
            if len(idx):
                out_t.append(t[idx])
                out_c.append(np.full(len(idx), COLS.index(f"{name}_{side}"), dtype=np.int64))
                out_s.append(size[idx])
                out_sp.append(spread_pre[idx])
    if not out_t:
        return None
    tt = np.concatenate(out_t)
    o = np.argsort(tt, kind="stable")
    ev = dict(time=tt[o], cls=np.concatenate(out_c)[o], size=np.concatenate(out_s)[o],
              spread=np.concatenate(out_sp)[o])
    # EDA.ipynb cell 20: in-spread indicator and previous spread for bid-direction rows
    bidrows = (d == 1) & real
    ins = (typ == 1) & ((bid_diff > 0) | (ask_diff < 0))
    ev["eda_spread_ticks"] = np.round(spread_pre[bidrows] * 100).astype(np.int64)
    ev["eda_inspread"] = ins[bidrows].astype(np.float64)
    ev["t0"], ev["t1"] = float(t[0]), float(t[-1])
    return ev


def _jitter(arr):
    """runTransformDate zero_runs trick (ConditionalLeastSquaresLogLin.py:113-127): equal
    timestamps are spread by < 1 ns so that point-process code sees distinct times."""
    arr = np.asarray(arr, dtype=np.float64).copy()
    if len(arr) < 2:
        return arr
    same = np.concatenate(([False], np.diff(arr) == 0))
    if same.any():
        run = np.cumsum(~same) - 1
        first = np.nonzero(~same)[0]
        k = np.arange(len(arr)) - first[run]
        arr = arr + k * 1e-10
    return arr


# ============================================================================ fit pieces
def tod_counts(ev, n_hh=13):
    """Per-class counts per half hour of one day (fitTODParams, :709-756)."""
    hh = np.clip(np.floor(ev["time"] / 1800).astype(np.int64), 0, n_hh - 1)
    return np.bincount(ev["cls"] * n_hh + hh, minlength=NC * n_hh).reshape(NC, n_hh)


def tod_from_days(day_counts):
    """dictTOD: mean over days of the (day, half-hour) counts, divided by its mean, Ask/Bid averaged
    and renormalised (fitTODParams, :738-756)."""
    C = np.stack(day_counts).astype(np.float64)              # [days, 12, 13]
    pres = C > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(pres.sum(0) > 0, C.sum(0) / np.maximum(pres.sum(0), 1), np.nan)
        tod = m / np.nanmean(m, axis=1, keepdims=True)
    tod = np.where(np.isfinite(tod), tod, np.nan)
    sym = 0.5 * (tod + tod[MIRROR])
    sym = sym / np.nanmean(sym, axis=1, keepdims=True)
    return np.where(np.isfinite(sym), sym, 1.0)


def fit_spread_beta(days_ev):
    """EDA.ipynb cells 20 + 27: OLS of log mean in-spread indicator of bid-direction rows on log
    spread (ticks 2..9), pooled over days; y = log(x) or -4 when the mean is 0."""
    xs, ys = [], []
    for ev in days_ev:
        sp, ins = ev["eda_spread_ticks"], ev["eda_inspread"]
        for k in range(2, 10):
            m = sp == k
            if m.sum() >= 1:
                v = ins[m].mean()
                xs.append(math.log(k))
                ys.append(math.log(v) if v > 0 else -4.0)
    if len(xs) < 3 or np.ptp(xs) == 0:
        return 0.7479                                         # simulate.py:211 default (AAPL)
    X = np.vstack([np.ones(len(xs)), xs]).T
    coef = np.linalg.lstsq(X, np.array(ys), rcond=None)[0]
    return float(coef[1])


def fit_sizes(sizes, round_nums):
    """fitOrderSizeDistris geometric + dirac deltas (:786-827)."""
    v = np.asarray(sizes, dtype=np.int64)
    v = v[v > 0]
    if len(v) == 0:
        return [0.01, [(1, 0.0)]]
    size, freq = np.unique(v, return_counts=True)
    sf = np.vstack([size, freq]).astype(np.float64)
    sfc = sf.copy()
    diracs = {}
    for num in round_nums:
        w = np.nonzero(sf[0] == num)[0]
        if not len(w):
            diracs[num] = 0.0
            continue
        idx = w[0]
        diracs[num] = sfc[1, idx] / freq.sum()
        if idx + 1 < sf.shape[1]:
            sfc[1, idx] = sfc[1, idx + 1]
    p = sfc[1].sum() / np.sum(sfc[0] * sfc[1])
    tot_p = sum(p * (1 - p) ** (n - 1) for n in round_nums)
    tot_o = sum(diracs.values())
    out = []
    for n in round_nums:
        prob = p * (1 - p) ** (n - 1)
        val = diracs[n] * (tot_p - 1) / (tot_o - 1) - prob if tot_o != 1 else diracs[n]
        out.append((n, max(0.0, float(val))))
    return [float(p), out]


def size_cdf(pi):
    """simulate.py:394-404: pi_k = p(1-p)^k for k = 1..9999, plus the dirac masses, normalised."""
    p, dd = pi
    k = np.arange(1, MAX_ORDER)
    w = p * (1 - p) ** k
    for i, pi_i in dd:
        if 1 <= i <= len(w):
            w[i - 1] += pi_i
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        w = np.zeros(len(k))
        w[99] = 1.0
        s = 1.0
    return np.cumsum(w / s)


def nphc_signs(days_ev, seed=0, epochs=50000, lr=1e-2):
    """fitHawkesGraph (ConditionalLeastSquaresLogLin.py:757-784): NPHC (integration half-width 1 s,
    random orthogonal start, Adam lr 1e-2, 50000 epochs) on all days; returns sign(G) where
    G = I - R^-1 in tick's convention G[i, j] = ||phi_{j -> i}||. Cumulants by tick @ a40d19f8
    (_HawkesCumulantComputer); the objective is tick's _tf_objective_graph in numpy."""
    from tick.hawkes.inference.hawkes_cumulant_matching import _HawkesCumulantComputer
    from scipy.linalg import qr, sqrtm
    real = []
    ends = []
    for ev in days_ev:
        tt = _jitter(ev["time"] - ev["t0"])
        per = [np.ascontiguousarray(tt[ev["cls"] == j]) for j in range(NC)]
        if min(len(x) for x in per) < 2:
            continue
        real.append(per)
        ends.append(float(tt[-1]) + 1e-6)
    if not real:
        return None
    # HawkesCumulantMatching(integration_support=1.0).fit() sets the data on this computer's C++
    # learner and calls compute_cumulants(); the Solver base of the matching class does not
    # construct under Python 3.13 (tick History attribute guard), so the computer is used directly.
    cc = _HawkesCumulantComputer(integration_support=1.0)
    cc._learner.set_data(real, np.array(ends, dtype=np.float64))
    cc.compute_cumulants()
    L, C, K = np.asarray(cc.L), np.asarray(cc.C), np.asarray(cc.K_c)
    nC, nK = np.linalg.norm(C) ** 2, np.linalg.norm(K) ** 2
    cs = nK / (nK + nC)                                       # approximate_optimal_cs_ratio
    rng = np.random.default_rng(seed)
    M, _ = qr(rng.random((NC, NC)))
    R = np.real(sqrtm(C)) @ M @ np.diag(1.0 / np.sqrt(np.maximum(L, 1e-12)))
    D = np.diag(L)
    n = R.size
    m1 = np.zeros_like(R)
    m2 = np.zeros_like(R)
    b1, b2, eps = 0.9, 0.999, 1e-8                            # tf.train.AdamOptimizer defaults
    for it in range(1, epochs + 1):
        Q, P = R * R, R * C
        E = R @ D @ R.T - C
        F = C @ Q.T + 2 * R @ P.T - 2 * R @ D @ Q.T - K
        g = cs * (4.0 / n) * (E @ R @ D) + (1 - cs) * (2.0 / n) * (
            2 * R * (F.T @ C) + 2 * F @ P + 2 * (F.T @ R) * C - 2 * F @ Q @ D - 4 * R * (F.T @ R @ D))
        m1 = b1 * m1 + (1 - b1) * g
        m2 = b2 * m2 + (1 - b2) * g * g
        lr_t = lr * math.sqrt(1 - b2 ** it) / (1 - b1 ** it)
        R = R - lr_t * m1 / (np.sqrt(m2) + eps)
    G = np.eye(NC) - np.linalg.inv(R)
    return np.sign(G)


class _CLSAcc:
    """Sufficient statistics of the conditional-least-squares design of one day
    (transformData :33-100 + fitConditionalInSpread :556-596)."""

    def __init__(self):
        self.XtX = np.zeros((N_FEAT, N_FEAT))
        self.XItXI = np.zeros((N_FEAT, N_FEAT))
        self.XtY = np.zeros((N_FEAT, len(OTH)))
        self.XItYI = np.zeros((N_FEAT, 2))                    # [lo_inspread_Bid, lo_inspread_Ask]
        self.n = 0


def cls_day(ev, tod, spread_beta, chunk=50000):
    """One day's CLS normal equations. Rows are the non-empty bins of width DELTA (all but the
    first and the last, as transformData's loop); Y = counts per class in the bin, X = counts per
    class in the 18 lag bins [TG_NEW[m], TG_NEW[m+1]) (lag 0 excluded), plus a constant."""
    acc = _CLSAcc()
    t = ev["time"]
    if len(t) < 100:
        return acc
    bins = np.ceil(t / DELTA).astype(np.int64)
    cls = ev["cls"]
    ub, inv = np.unique(bins, return_inverse=True)
    if len(ub) < 3:
        return acc
    Y = np.zeros((len(ub), NC))
    np.add.at(Y, (inv, cls), 1.0)
    sp_sum = np.zeros((len(ub), NC))
    sp = np.where(ev["spread"] == 0, 1e-6, ev["spread"])     # sp[sp == 0] = 1e-6 (:552)
    np.add.at(sp_sum, (inv, cls), sp)
    with np.errstate(invalid="ignore", divide="ignore"):
        sp_cls = np.where(Y > 0, sp_sum / np.maximum(Y, 1), 0.0)
        pos = sp_cls > 0
        spr = np.where(pos.any(1), (sp_cls * pos).sum(1) / np.maximum(pos.sum(1), 1), 1e-6)
    sprb = np.maximum(spr, 1e-12) ** spread_beta              # :568
    hh = np.clip(np.floor(ub * DELTA / 1800).astype(np.int64), 0, tod.shape[1] - 1)
    ev_bins = [np.sort(bins[cls == j]) for j in range(NC)]
    rows = np.arange(1, len(ub) - 1)
    for c0 in range(0, len(rows), chunk):
        rr = rows[c0:c0 + chunk]
        u = ub[rr]
        X = np.zeros((len(rr), N_LAG, NC))
        q = u[:, None] - TG_NEW[None, :]                      # [rows, 19]
        for j in range(NC):
            if not len(ev_bins[j]):
                continue
            Cj = np.searchsorted(ev_bins[j], q.ravel(), side="right").reshape(q.shape)
            X[:, :, j] = Cj[:, :-1] - Cj[:, 1:]
        X[:, 0, :] = 0.0                                      # same bin is not "past" (:76)
        Xs = np.concatenate([np.ones((len(rr), 1)), X.reshape(len(rr), -1)], 1)
        XI = Xs * sprb[rr, None]
        y = Y[rr]
        todm = tod[:, hh[rr]].T                               # [rows, 12]
        y_oth = y[:, OTH] / todm[:, OTH]
        y_is = np.stack([y[:, 6] / todm[:, 6], y[:, 5] / todm[:, 5]], 1)
        acc.XtX += Xs.T @ Xs
        acc.XItXI += XI.T @ XI
        acc.XtY += Xs.T @ y_oth
        acc.XItYI += XI.T @ y_is
        acc.n += len(rr)
    return acc


def cls_solve(acc, signs, tod, avg_spread, spread_beta, time_limit=20.0):
    """OSQP constrained least squares of fitConditionalInSpread (:598-707). Returns theta [217, 12]
    in COLS order (in-spread columns multiplied by avgSpread^spreadBeta, inference.py:117)."""
    import osqp
    from scipy import sparse
    n_t = N_LAG
    I = np.eye(NC)
    constrsX = np.array([np.concatenate([[0.0], np.zeros(NC), np.tile(I[:, i], n_t - 1)]) for i in range(NC)])
    theta = np.zeros((N_FEAT, NC))

    def bounds_for(target):
        ub = np.zeros(N_FEAT)
        lb = np.zeros(N_FEAT)
        for i in range(NC):                                   # source i
            # upstream: boundsDict[cols[i] + "->" + cols[j]] = sign(G[i][j]) (:780-782), read for
            # source i -> target as boundsDict[cols[i] + "->" + target] (:617-650): G[source, target]
            sg = signs[i, target] if signs is not None else 1.0
            u_i, l_i = max(0.0, sg), min(0.0, sg)
            r = I[:, i]
            ub += np.concatenate([[1.0], u_i * np.ones(NC), u_i * np.tile(r, n_t - 1)])
            lb += np.concatenate([[0.0], np.zeros(NC), l_i * np.tile(r, n_t - 1)])
        return lb, ub

    def solve(R, qv, lb, ub, mult):
        P = sparse.triu(sparse.csc_matrix(R), format="csc")
        A = sparse.csc_matrix(np.vstack([constrsX, np.eye(N_FEAT)]))
        l = np.concatenate([-0.999 * np.ones(NC), lb]) * mult
        u = np.concatenate([0.999 * np.ones(NC), ub]) * mult
        k = 0
        while True:
            m = 10.0 ** k
            prob = osqp.OSQP()
            prob.setup(P, qv, A, l, u, eps_abs=1e-6, eps_rel=1e-6, eps_prim_inf=m * 1e-7,
                       eps_dual_inf=m * 1e-7, polish=True, polish_refine_iter=100, max_iter=1000000,
                       time_limit=time_limit, verbose=False)
            res = prob.solve()
            st = str(res.info.status).lower()
            if "infeasible" in st and k < 4:
                k += 1
                continue
            x = res.x
            if x is None or not np.all(np.isfinite(x)):
                x = np.zeros(N_FEAT)
            return x

    for jt, target in enumerate(OTH):
        lb, ub = bounds_for(target)
        mult = 1.0 / max(np.max(tod[target]), 1e-12)
        theta[:, target] = solve(acc.XtX, -acc.XtY[:, jt], lb, ub, mult)
    for jj, target in enumerate((6, 5)):
        lb, ub = bounds_for(target)
        mult = 1.0 / max(avg_spread, 1e-12) ** spread_beta / max(np.max(tod[target]), 1e-12)
        theta[:, target] = solve(acc.XItXI, -acc.XItYI[:, jj], lb, ub, mult) * avg_spread ** spread_beta
    return theta


def _pl_cutoff(t, alpha, beta, gamma):
    return alpha / ((1 + gamma * t) ** beta)                  # simulate_optimized.py:14-16


def parametric_fit(thetas, avg_lambda):
    """inference.ParametricFit.run (inference.py:107-301) without plotting / special dates.
    thetas: list of [217, 12] per day. Returns kernel params (mask, alpha, beta, gamma [12, 12],
    source -> target) and symmetrised baselines."""
    from scipy.optimize import curve_fit
    nd = len(thetas)
    pts = {}
    norms = {}
    for theta in thetas:
        for i in range(NC):                                    # target
            phi = theta[1:, i].reshape(N_LAG, NC)
            for j in range(NC):                                # source
                points = phi[:, j].copy()
                norms.setdefault((j, i), []).append(points.sum())
                points = points / TG_LEN
                pts.setdefault((j, i), []).append(points[1:])
    mask = np.zeros((NC, NC))
    alpha = np.zeros((NC, NC))
    beta = np.zeros((NC, NC))
    gamma = np.zeros((NC, NC))
    x = TG_MID[1:]
    for (j, i), plist in pts.items():
        P = np.array(plist)                                    # [days, 17]
        with np.errstate(divide="ignore", invalid="ignore"):
            for dd in range(P.shape[0]):                       # denoising tricks (:204-226)
                arr = P[dd]
                a = np.abs(arr).copy()
                nan_idx = []
                for _ in range(200):
                    changed = False
                    for k in range(1, len(a) - 1):
                        if (a[k - 1] / a[k]) / (a[k] / a[k + 1]) > 1e4:
                            nan_idx.append(k)
                            a[k] = (a[k - 1] + a[k + 1]) / 2
                            changed = True
                    if not changed:
                        break
                if a[0] / a[1] < 1e-3:
                    nan_idx.append(0)
                if a[-1] / a[-2] < 1e-3:
                    nan_idx.append(len(a) - 1)
                arr[np.where(a < 1e-10)] = np.nan
                arr[nan_idx] = np.nan
                P[dd] = arr
        alpha_init = np.nan
        for k in range(P.shape[1]):                            # :227-237
            with np.errstate(all="ignore"):
                col = P[:, k]
                alpha_init = abs(np.nanmedian(col)) if np.isfinite(col).any() else np.nan
            if np.isfinite(alpha_init):
                break
        norm = float(np.mean(norms[(j, i)]))
        if not np.isfinite(alpha_init) or abs(norm) < 5e-2:   # :242-243
            continue
        sgn = float(np.sign(norm))
        xs = np.tile(x, nd)
        ys = np.abs(P.ravel())
        ok = np.isfinite(ys)
        if ok.sum() < 3:
            continue
        an = abs(norm)

        def f(tt, b_, g_):
            return an * (g_ * (b_ - 1)) / (1 + g_ * tt) ** b_

        def jac(tt, b_, g_):
            v = f(tt, b_, g_)
            return np.array([v * (-np.log(1 + g_ * tt)), v * (-b_) * g_ / (1 + g_ * tt)]).T

        try:
            with np.errstate(all="ignore"):
                pr, _ = curve_fit(f, xs[ok], ys[ok], maxfev=int(1e6), jac=jac,
                                  p0=[1.7, alpha_init / (an * 0.7)], bounds=([0, 0], [3, np.inf]),
                                  method="dogbox")
        except Exception:
            continue
        b_, g_ = pr
        mask[j, i] = sgn
        alpha[j, i] = an * (g_ * (b_ - 1))
        beta[j, i] = b_
        gamma[j, i] = g_
    with np.errstate(divide="ignore", invalid="ignore"):
        mat = np.where(mask != 0, mask * alpha / ((beta - 1) * gamma), 0.0)   # :276-281
    mat = np.nan_to_num(mat)
    exos = (np.eye(NC) - mat.T) @ np.asarray(avg_lambda)                     # :292
    exos = 0.5 * (exos + exos[MIRROR])                                        # :296-298
    return mask, alpha, beta, gamma, exos, mat


# ============================================================================ shadow book
class Shadow:
    """Price-time L3 mirror of the stream's engine (same as the QR arm's)."""

    __slots__ = ("bp", "ap", "bq", "aq", "bvol", "avol", "next_id")

    def __init__(self, l3, next_id=None):
        self.next_id = next_id
        self.bp, self.ap = [], []
        self.bq, self.aq = {}, {}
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

    def best(self, side):
        if side > 0:
            return self.bp[-1] if self.bp else None
        return self.ap[0] if self.ap else None

    def second(self, side):
        if side > 0:
            return self.bp[-2] if len(self.bp) >= 2 else None
        return self.ap[1] if len(self.ap) >= 2 else None

    def _drop_level(self, side, price):
        if side > 0:
            del self.bq[price]
            self.bp.pop(bisect.bisect_left(self.bp, price))
        else:
            del self.aq[price]
            self.ap.pop(bisect.bisect_left(self.ap, price))

    def _fill(self, side, size, limit):
        """Aggressive order of `side`: returns (rows, filled) or None when the engine would reject
        (empty_side); limit None = market (rejects when it cannot fill completely)."""
        opp_p, opp_q, opp_vol = (self.ap, self.aq, self.avol) if side > 0 else (self.bp, self.bq, self.bvol)
        crosses = (lambda p: limit is None or p <= limit) if side > 0 else (lambda p: limit is None or p >= limit)
        left, fills, filled = size, 0, 0
        for p in (iter(opp_p) if side > 0 else reversed(opp_p)):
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
        if limit is None and filled < size:
            return None                                       # insufficient_liquidity
        if filled > 0 and filled == opp_vol:
            return None                                       # empty_side
        left = size
        while left > 0 and filled > 0:
            p = (self.ap[0] if self.ap else None) if side > 0 else (self.bp[-1] if self.bp else None)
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
        return fills, filled

    def limit(self, side, price, size):
        r = self._fill(side, size, price)
        if r is None:
            return -1
        rows, filled = r
        left = size - filled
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

    def market(self, side, size):
        r = self._fill(side, size, None)
        return -1 if r is None else r[0]

    def delete_random(self, side, price, rng):
        """createLOB 'co': a uniformly drawn order of the level is removed (simulate.py:551-559)."""
        qd = self.bq if side > 0 else self.aq
        q = qd.get(price)
        if not q:
            return None
        if sum(len(v) for v in qd.values()) == 1:
            return None                                       # empty_side
        i = int(rng.random() * len(q))
        oid, rem = q.pop(i)
        if not q:
            self._drop_level(side, price)
        if side > 0:
            self.bvol -= rem
        else:
            self.avol -= rem
        return oid, rem


# ============================================================================ sampler
class _Stream:
    """Ogata thinning of thinningOgataIS2 (simulate_optimized.py:68-198), one jump at a time, and
    createLOB's application of the jump (simulate.py:428-600) mapped to engine Actions."""

    def __init__(self, P, ctx, seed_points, rng, pis_cdf):
        self.rng = rng
        self.tick = int(ctx.tick)
        self.alpha_eff = P["mask"] * P["alpha"]                  # alpha = mask * alpha0 (:139)
        self.beta = P["beta"]
        self.gamma = P["gamma"]
        self.base = P["baselines"].astype(np.float64)
        self.tod = P["tod"]
        self.sb = float(P["spread_beta"])
        self.avg_spread = float(P["avg_spread"])
        self.pis_cdf = pis_cdf
        self.s0 = ctx.tod_s - OPEN_S
        self.s = self.s0
        self.next_id = None
        with np.errstate(divide="ignore", invalid="ignore"):
            self.M = P["mask"] * P["alpha"] / ((P["beta"] - 1) * P["gamma"])  # (:92)
        self.scale = np.zeros(self.tod.shape[1])
        for h in range(self.tod.shape[1]):
            mat = self.tod[:, h][:, None] * self.M
            sm = np.sum(mat)
            if sm != 0 and not np.isnan(sm):
                sr = float(np.max(np.linalg.eig(mat)[0]).real)
            else:
                sr = 1.0
            if sr < 1:
                sr = 0.99
            self.scale[h] = 0.99 / sr
        self.pt_t = deque()
        self.pt_k = deque()
        for t_, k_ in seed_points:
            self.pt_t.append(float(t_))
            self.pt_k.append(int(k_))
        self.lamb = None

    def _todm(self, s):
        h = min(self.tod.shape[1] - 1, max(0, int(s // 1800)))
        return self.tod[:, h] * self.scale[h]

    def _excite(self, s):
        while self.pt_t and s - self.pt_t[0] >= KERNEL_WINDOW_S:
            self.pt_t.popleft()
            self.pt_k.popleft()
        if not self.pt_t:
            return np.zeros(NC)
        T = np.fromiter(self.pt_t, dtype=np.float64, count=len(self.pt_t))
        K = np.fromiter(self.pt_k, dtype=np.int64, count=len(self.pt_k))
        dt = (s - T)[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            v = self.alpha_eff[K] / np.power(1.0 + self.gamma[K] * dt, self.beta[K])
        return np.nan_to_num(v).sum(0)

    def _intensity(self, s, spread):
        f = (spread / self.avg_spread) ** self.sb if spread > 0 else 0.0
        base = self.base.copy()
        base[5] *= f                                           # baselines[5,6] scaled at call start (:92-93)
        base[6] *= f
        todm = self._todm(s)
        dec = todm * base + todm * self._excite(s)             # (:125-141)
        dec = np.maximum(dec, 0)
        dec[5] *= f                                            # (:143-146)
        dec[6] *= f
        if spread < 2 * self.tick:
            dec[5] = dec[6] = 0.0
        return dec

    def next_event(self, spread):
        """One accepted jump: returns (s, k)."""
        rng = self.rng
        if self.lamb is None:
            self.lamb = float(self._intensity(self.s, spread).sum())
        for _ in range(100000):
            lamb_bar = self.lamb
            if lamb_bar <= 0:
                self.s += 0.1                                  # "wait for some time" (:118-119)
            else:
                self.s += max(1e-7, -math.log(max(rng.random(), 1e-300)) / lamb_bar)
            dec = self._intensity(self.s, spread)
            self.lamb = float(dec.sum())
            D = rng.random()
            if D * lamb_bar <= self.lamb and self.lamb > 0:
                cum = np.cumsum(dec)
                k = int(np.searchsorted(cum, D * lamb_bar, side="right"))
                k = min(k, NC - 1)
                return self.s, k
        return self.s, None

    def after_jump(self, s, k, spread):
        """lamb += kernel at 0 of the new point (:169-176); the point enters the history."""
        todm = self._todm(s)
        nd = np.maximum(todm * self.alpha_eff[k], 0)
        f = (spread / self.avg_spread) ** self.sb if spread > 0 else 0.0
        nd[5] *= f
        nd[6] *= f
        if spread < 2 * self.tick:
            nd[5] = nd[6] = 0.0
        self.lamb += float(nd.sum())
        self.pt_t.append(s)
        self.pt_k.append(k)

    def sample_size(self, k):
        cdf = self.pis_cdf[k]
        return int(np.searchsorted(cdf, self.rng.random(), side="left")) + 1

    def step(self, sh: Shadow):
        """One jump -> (Action or None, rows, ok)."""
        bb, ba = sh.best(1), sh.best(-1)
        if bb is None or ba is None:
            return None, 0, False
        spread = ba - bb
        s, k = self.next_event(spread)
        if k is None:
            return None, 0, False
        t = int(round((s - self.s0) * NS))
        kind = KIND[k]
        side = -1 if SIDE_ASK[k] else 1                        # engine: +1 bid / -1 ask
        tick = self.tick
        act, n = None, 0
        if kind in ("lo_top", "lo_deep", "lo_inspread", "mo"):
            size = self.sample_size(k)
        if kind == "lo_top":
            px = sh.best(side)
            n = sh.limit(side, px, size)
            act = Action.limit(t, side, px, size) if n >= 0 else None
        elif kind == "lo_deep":
            touch, deep = sh.best(side), sh.second(side)
            if deep is None or abs(touch - deep) > 2.5 * tick:  # simulate.py:490-497
                px = touch - side * tick
            else:
                px = deep
            n = sh.limit(side, px, size)
            act = Action.limit(t, side, px, size) if n >= 0 else None
        elif kind == "lo_inspread":
            if spread >= 2 * tick:
                px = sh.best(side) + side * tick                   # one tick inside (:503-508)
                n = sh.limit(side, px, size)
                act = Action.limit(t, side, px, size) if n >= 0 else None
        elif kind == "mo":
            n = sh.market(-side, size)                         # mo_Ask consumes asks: a buy
            act = Action.market(t, -side, size) if n >= 0 else None
        else:                                                  # co_top / co_deep (:549-559)
            px = sh.best(side) if kind == "co_top" else sh.second(side)
            if px is not None:
                pick = sh.delete_random(side, px, self.rng)
                if pick is not None:
                    oid, rem = pick
                    act = Action.delete(t, oid) if oid else Action.cancel_level(t, side, px, rem)
                    n = 1
        bb2, ba2 = sh.best(1), sh.best(-1)
        sp2 = (ba2 - bb2) if (bb2 is not None and ba2 is not None) else spread
        self.after_jump(s, k, sp2)
        return act, (n if act is not None else 0), True


# ============================================================================ fit worker
def _token_features(ev_days):
    rates, spr = [], []
    for ev in ev_days:
        dur = max(ev["t1"] - ev["t0"], 1.0)
        rates.append(len(ev["time"]) / dur)
        spr.append(np.median(ev["spread"]) * 100 if len(ev["spread"]) else 1.0)
    return np.array([math.log(max(np.mean(rates), 1e-3)), math.log(max(np.median(spr), 1.0))])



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
    train, token, days, ckpt_dir, seed = args
    t0 = time.time()
    evs = []
    for d in days:
        rows, books = _day_data(train, d, token)
        if rows is None or len(rows) < 1000:
            continue
        ev = classify(rows, books, int(OPEN_S * NS), int(16 * 3600 * NS))
        if ev is None or len(ev["time"]) < 1000:
            continue
        evs.append(ev)
    if not evs:
        return token, 0, time.time() - t0
    tod = tod_from_days([tod_counts(ev) for ev in evs])
    sb = fit_spread_beta(evs)
    avg_spread = float(np.mean(np.concatenate([ev["spread"] for ev in evs])))
    # order sizes, Ask merged into Bid (:793-796)
    pis = {}
    for k in range(NC):
        if KIND[k] in ("lo_top", "lo_deep", "lo_inspread", "mo"):
            kb = k if not SIDE_ASK[k] else MIRROR[k]
            if kb not in pis:
                sz = np.concatenate([ev["size"][(ev["cls"] == kb) | (ev["cls"] == MIRROR[kb])] for ev in evs])
                pis[kb] = fit_sizes(sz, ROUND_MO if KIND[k] == "mo" else ROUND_LO)
    t_sig = time.time()
    signs = nphc_signs(evs, seed=seed)
    t_sig = time.time() - t_sig
    thetas = []
    t_cls = time.time()
    for ev in evs:
        acc = cls_day(ev, tod, sb)
        if acc.n < 100:
            continue
        thetas.append(cls_solve(acc, signs, tod, avg_spread, sb))
    t_cls = time.time() - t_cls
    avg_lambda = np.mean([np.bincount(ev["cls"][ev["time"] < DAY_S], minlength=NC) / DAY_S for ev in evs], 0)
    mask, alpha, beta, gamma, exos, mat = parametric_fit(thetas, avg_lambda)
    pis_p = np.zeros(NC)
    pis_dd = np.zeros((NC, len(ROUND_MO), 2))
    for k in range(NC):
        kb = k if not SIDE_ASK[k] else MIRROR[k]
        if kb in pis:
            pis_p[k] = pis[kb][0]
            for m, (n_, pv) in enumerate(pis[kb][1]):
                pis_dd[k, m] = (n_, pv)
    out = dict(mask=mask, alpha=alpha, beta=beta, gamma=gamma, baselines=exos, mat=mat,
               avg_lambda=avg_lambda, tod=tod, spread_beta=np.array(sb), avg_spread=np.array(avg_spread),
               pis_p=pis_p, pis_dd=pis_dd, signs=(signs if signs is not None else np.zeros((NC, NC))),
               feat=_token_features(evs), n_days=np.array(len(evs)), thetas=np.array(thetas))
    path = os.path.join(ckpt_dir, f"hawkes_{token}.npz")
    tmp = path + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return token, len(evs), dict(total=round(time.time() - t0, 1), nphc=round(t_sig, 1), cls=round(t_cls, 1))


def _fork_map(fn, items, n_workers, deadline=None):
    """fn(item) in forked workers (nothing but indices and small results is pickled)."""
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
            except Exception as e:
                import traceback
                results.put((i, RuntimeError(repr(e) + "\n" + traceback.format_exc()[-2000:])))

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
        self._P = None
        self._cut = {}
        self._streams = {}

    def fit(self, train, meter, seed):
        os.makedirs(self.ckpt_dir, exist_ok=True)
        by_tok = {}
        for d, _era in train.days():
            for tok in train.tickers(d):
                by_tok.setdefault(tok, []).append(d)
        todo = [tok for tok in sorted(by_tok)
                if not os.path.exists(os.path.join(self.ckpt_dir, f"hawkes_{tok}.npz"))]
        items = [(train, tok, by_tok[tok], self.ckpt_dir, seed) for tok in todo]
        deadline = None if meter is None else time.monotonic() + meter.remaining() - 30
        log = []
        for i, r in _fork_map(_fit_token, items, min(_n_workers(), max(1, len(items))), deadline):
            if isinstance(r, Exception):
                log.append(dict(token=todo[i], error=str(r)))
            else:
                log.append(dict(token=r[0], days=r[1], seconds=r[2]))
            with open(os.path.join(self.ckpt_dir, "hawkes_fit_log.json"), "w") as f:
                json.dump(log, f, indent=1)

    # ------------------------------------------------------------------ sampling
    def _load(self):
        if self._P is not None:
            return
        P = {}
        for fn in sorted(os.listdir(self.ckpt_dir)):
            if fn.startswith("hawkes_") and fn.endswith(".npz"):
                z = np.load(os.path.join(self.ckpt_dir, fn))
                P[fn[7:-4]] = {k: z[k] for k in z.files}
        if not P:
            raise RuntimeError("Hawkes: no fitted tickers in ckpt_dir")
        self._P = P
        self._tok = list(P)
        F = np.stack([P[t]["feat"] for t in self._tok])
        self._fmu, self._fsd = F.mean(0), F.std(0) + 1e-6
        self._F = (F - self._fmu) / self._fsd

    def _calibrate(self, ctx):
        since = max(600.0, ctx.tod_s - HIST_START_S)
        hr, hb = ctx.history(since)
        t_lo = -int(since * NS)
        ev = classify(hr, hb, t_lo, 0, max_rows=HIST_MAX_ROWS, auction=False)
        if ev is not None:
            # classify() returns t_rel[s] - OPEN_S; rebase to seconds after 09:30
            ev["time"] = ev["time"] + ctx.tod_s
            ev["t0"] += ctx.tod_s
            ev["t1"] += ctx.tod_s
        if ctx.token in self._P:
            base = self._P[ctx.token]
        else:
            if ev is not None and len(ev["time"]) > 10:
                f = _token_features([ev])
                z = (f - self._fmu) / self._fsd
                j = int(np.argmin(((self._F - z) ** 2).sum(1)))
            else:
                j = 0
            base = self._P[self._tok[j]]
        P = dict(base)
        s_cut = ctx.tod_s - OPEN_S
        tod = P["tod"]
        lam_train = P["avg_lambda"]
        if ev is not None and len(ev["time"]) > 0:
            # TOD-deseasonalised history rate per class, shrunk to the training rate
            t_start = max(ev["t0"], s_cut + t_lo / NS)
            edges = np.arange(0, 13 * 1800 + 1, 1800.0)
            dur = np.clip(np.minimum(edges[1:], s_cut) - np.maximum(edges[:-1], t_start), 0, None)
            expo = (tod[:, :len(dur)] * dur[None, :]).sum(1)
            cnt = np.bincount(ev["cls"], minlength=NC).astype(np.float64)
            lam = (cnt + lam_train * PRIOR_TAU_S) / (expo + PRIOR_TAU_S)
            P["baselines"] = (np.eye(NC) - P["mat"].T) @ lam
            P["baselines"] = 0.5 * (P["baselines"] + P["baselines"][MIRROR])
            if len(ev["spread"]) > 50:
                P["avg_spread"] = np.array(float(np.mean(ev["spread"])))
            seeds = [(t_, k_) for t_, k_ in zip(ev["time"], ev["cls"]) if t_ > s_cut - KERNEL_WINDOW_S]
        else:
            seeds = []
        # order sizes: same-day fit when there are enough samples, else the training fit
        pis_cdf = {}
        for k in range(NC):
            if KIND[k] not in ("lo_top", "lo_deep", "lo_inspread", "mo"):
                continue
            pi = None
            if ev is not None:
                sz = ev["size"][(ev["cls"] == k) | (ev["cls"] == MIRROR[k])]
                if len(sz) >= 300:
                    pi = fit_sizes(sz, ROUND_MO if KIND[k] == "mo" else ROUND_LO)
            if pi is None:
                dd = [(int(n_), float(v)) for n_, v in P["pis_dd"][k] if n_ > 0]
                pi = [float(P["pis_p"][k]), dd]
            pis_cdf[k] = size_cdf(pi)
        P["tick"] = ctx.tick
        return P, seeds, pis_cdf

    def begin_cut(self, contexts):
        self._load()
        for c in contexts:
            if c.key not in self._cut:
                self._cut[c.key] = self._calibrate(c)

    def propose(self, states, max_rows, rng):
        self._load()
        out = []
        for st in states:
            ctx = st.context
            s = self._streams.get(ctx.key)
            if s is None:
                cal = self._cut.get(ctx.key)
                if cal is None:
                    cal = self._cut[ctx.key] = self._calibrate(ctx)
                P, seeds, pis_cdf = cal
                s = self._streams[ctx.key] = _Stream(P, ctx, seeds, np.random.default_rng(int(rng.integers(1 << 62))), pis_cdf)
            s.next_id = _next_id(st, s.next_id)
            sh = Shadow(st.book.l3(), s.next_id)
            need = max(1, min(max_rows, st.target - st.n_new))
            cap = 4 * max_rows if s.next_id is not None else min(4 * max_rows, FIRST_BLOCK)
            acts, rows, it = [], 0, 0
            t_floor = int(st.book.t)
            while rows < need and len(acts) < cap and it < 8 * max_rows + 64:
                it += 1
                a, n, ok = s.step(sh)
                if not ok:
                    break
                if a is not None:
                    if a.t < t_floor:
                        a = Action(a.kind, t_floor, a.side, a.price, a.size, a.order_id)
                    t_floor = a.t
                    acts.append(a)
                    rows += n
            out.append(acts)
        return out
