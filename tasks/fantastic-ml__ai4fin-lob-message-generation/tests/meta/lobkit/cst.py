"""Cont-Stoikov-Talreja (2010) zero-intelligence model: a numpy port of LOB-Bench's CST baseline
(peernagy/lob_bench @ 276baf3, cst_model/{cst.py,param_estimation.py,lobster_conversion.py}),
used as the task's STARTER generator and as the trusted FALLBACK.

Port notes (file:line refer to lob_bench @ 276baf3):
* Parameters (`estimate_params`, param_estimation.py:33-93): lo_size/mo_size/co_size means,
  mo_mu = MO count / time * mo_size / lo_size, LO and cancel counts by depth from the opposite best
  (`_get_counts_by_side`, :255-304, book taken at the same row as the message as upstream),
  lo_lambda = LO counts / time (upstream feeds the empirical lo_lambda, not the power-law fit, into
  the rates: cst.py:67-84 with run_model.py:47-58), co_theta = cancel counts / (mean queue size at
  depth * time) * co_size / lo_size, mean queue sizes from the init_book view of every book row.
  DEVIATION: calibrated per cut on the context's same-day history (09:30 to the cut) instead of
  LOB-Bench's pre-aggregated per-stock parameter file. Depth indices outside 1..500 are dropped
  (upstream's jax `.at[idx-1]` would wrap index 0 to the last bucket).
* Dynamics (`step_book`, cst.py:182-196; `_apply_event` :213-252; `_change_vol` :291-329): CST
  keeps its OWN level-volume book (num_ticks per side, indexed from the opposite best), started
  from the cut's top-10 L2 (`init_book`, :105-126). Event rates: lo_lambda per depth per side,
  mo_mu per side, co_theta * queue per depth per side; tau ~ Exp(sum of rates).
* Messages to the engine (lobster_conversion.py:44-103): LO -> new limit order; cancel -> an
  order drawn at that price level (JAX-LOB's random id match -> Action.cancel_level); MO -> the
  top order of that side (Action.execute on the front order, size capped at its remaining size).
  As upstream, the CST book is not corrected by the exchange's response.
"""
from __future__ import annotations

import math

import numpy as np

from .api import ASK_DUMMY, BID_DUMMY, Action

NUM_TICKS = 500


def _side_counts(rows, books, tick, is_bid):
    d = 1 if is_bid else -1
    sel = rows[:, 5] == d
    ref = books[sel][:, 0] if is_bid else books[sel][:, 2]  # bid msgs: best ask; ask msgs: best bid
    m = rows[sel]
    ok = (ref != ASK_DUMMY) & (ref != BID_DUMMY)
    depth = ((-d) * (m[:, 4] - ref)) // tick
    lo = np.zeros(NUM_TICKS)
    co = np.zeros(NUM_TICKS)
    for typ_mask, arr in (((m[:, 1] == 1), lo), (((m[:, 1] == 2) | (m[:, 1] == 3)), co)):
        dd = depth[typ_mask & ok]
        dd = dd[(dd >= 1) & (dd <= NUM_TICKS)].astype(np.int64)
        np.add.at(arr, dd - 1, 1)
    return lo, co


def _init_vols(book_row, tick):
    """cst.init_book: volumes indexed from the opposite best (index 0 = one tick away)."""
    b = np.asarray(book_row).reshape(-1, 4)
    best_ask, best_bid = b[0, 0], b[0, 2]
    asks = np.zeros(NUM_TICKS)
    bids = np.zeros(NUM_TICKS)
    for p, q in zip(b[:, 0], b[:, 1]):
        if p != ASK_DUMMY and q > 0 and best_bid != BID_DUMMY:
            i = int((p - best_bid) // tick) - 1
            if 0 <= i < NUM_TICKS:
                asks[i] = q
    for p, q in zip(b[:, 2], b[:, 3]):
        if p != BID_DUMMY and q > 0 and best_ask != ASK_DUMMY:
            i = int((p - best_ask) // (-tick)) - 1
            if 0 <= i < NUM_TICKS:
                bids[i] = q
    return int(best_ask), int(best_bid), asks, bids


def estimate_params(rows, books, tick):
    """param_estimation.estimate_params on (rows, books) arrays (types 1-4 used)."""
    m = rows[(rows[:, 1] >= 1) & (rows[:, 1] <= 4)]
    b = books[(rows[:, 1] >= 1) & (rows[:, 1] <= 4)]
    if len(m) < 50:
        return None
    total_time = max(float(m[-1, 0] - m[0, 0]) / 1e9, 1e-3)
    mo = m[:, 1] == 4
    lo = m[:, 1] == 1
    co = (m[:, 1] == 2) | (m[:, 1] == 3)
    lo_size = float(m[lo, 3].mean()) if lo.any() else 1.0
    mo_size = float(m[mo, 3].mean()) if mo.any() else 1.0
    co_size = float(m[co, 3].mean()) if co.any() else 1.0
    mo_mu = mo.sum() / total_time * mo_size / lo_size
    lo_a, co_a = _side_counts(m, b, tick, False)
    lo_b, co_b = _side_counts(m, b, tick, True)
    lo_count, co_count = lo_a + lo_b, co_a + co_b
    # mean queue size at depth (upstream vmaps init_book over every book row)
    step = max(1, len(b) // 4000)
    q = np.zeros(NUM_TICKS)
    n = 0
    for row in b[::step]:
        if row[0] == ASK_DUMMY or row[2] == BID_DUMMY:
            continue
        _, _, a, bb = _init_vols(row, tick)
        q += (a + bb) / 2.0
        n += 1
    q = q / max(n, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        co_theta = co_count / (q * total_time) * (co_size / lo_size)
    co_theta = np.nan_to_num(co_theta, nan=0.0, posinf=0.0)
    return dict(qty=max(1, int(round(lo_size))), tick=int(tick), lo_lambda=lo_count / total_time,
                mo_mu=float(mo_mu), co_theta=co_theta)


class CSTStream:
    """One CST rollout: its own level book, emitting engine Actions."""

    def __init__(self, params, book_row, rng: np.random.Generator, t0_ns: int = 0):
        self.p = params
        self.tick = params["tick"]
        self.best_ask, self.best_bid, self.asks, self.bids = _init_vols(book_row, self.tick)
        self.base_lo = np.asarray(params["lo_lambda"], dtype=float)
        self.theta = np.asarray(params["co_theta"], dtype=float)
        self.rng = rng
        self.t = float(t0_ns) / 1e9

    def _change_vol(self, depth, qty, bid_side):
        vols, opp = (self.bids, self.asks) if bid_side else (self.asks, self.bids)
        p_ref = self.best_bid if bid_side else self.best_ask
        p_ref_idx = (self.best_ask - self.best_bid) // self.tick - 1
        vols[depth] = max(0.0, vols[depth] + qty)
        nz = np.nonzero(vols > 0)[0]
        new_idx = int(nz[0]) if len(nz) else 0
        delta = int(new_idx - p_ref_idx)
        p_ref = p_ref + delta * (-2 * bid_side + 1) * self.tick
        opp = np.roll(opp, delta)
        if delta >= 0:
            opp[:delta] = 0
        else:
            opp[opp.shape[0] + delta:] = 0
        if bid_side:
            self.bids, self.asks, self.best_bid = vols, opp, p_ref
        else:
            self.asks, self.bids, self.best_ask = vols, opp, p_ref

    def step(self, book_view=None):
        """Draw one CST event; return (Action or None, lobster_type, price, side)."""
        qty = self.p["qty"]
        rates = np.concatenate([self.base_lo, self.base_lo, [self.p["mo_mu"], self.p["mo_mu"]],
                                self.theta * self.asks, self.theta * self.bids])
        r0 = rates.sum()
        if not np.isfinite(r0) or r0 <= 0:
            return None
        tau = math.log(1.0 / max(self.rng.random(), 1e-300)) / r0
        cum = np.cumsum(rates)
        ev = int(np.searchsorted(cum, self.rng.random() * cum[-1], side="right"))
        thresh = np.cumsum([0, NUM_TICKS, NUM_TICKS, 1, 1, NUM_TICKS, NUM_TICKS])
        etype = int(np.searchsorted(thresh, ev, side="right") - 1)
        if etype // 2 == 1:
            depth = int((self.best_ask - self.best_bid) // self.tick - 1)
        else:
            depth = ev - int(thresh[etype])
        q = qty * (1 if etype < 2 else -1)
        bid_side = etype % 2
        depth = max(0, min(NUM_TICKS - 1, depth))
        self._change_vol(depth, q, bid_side)
        self.t += tau
        price = (self.best_ask - (depth + 1) * self.tick) if bid_side else (self.best_bid + (depth + 1) * self.tick)
        direction = 1 if bid_side else -1
        t_ns = int(self.t * 1e9)
        if etype < 2:
            return Action.limit(t_ns, direction, price, qty)
        if etype < 4:
            # MO: the top order of that side (lobster_conversion._get_oid_from_active)
            if book_view is not None:
                l3 = book_view.l3()
                best = book_view.best_bid() if direction > 0 else book_view.best_ask()
                if best is not None and len(l3):
                    front = l3[(l3[:, 1] == direction) & (l3[:, 2] == best)]
                    if len(front):
                        return Action.execute(t_ns, int(front[0, 0]), int(min(qty, front[0, 3])))
            return Action.market(t_ns, -direction, qty)
        return Action.cancel_level(t_ns, direction, price, qty)


CALIB_WINDOW_S = 1800


def calibrate(context, history_rows=None, history_books=None):
    """Per-cut parameters from the same-day history: the last 30 minutes before the cut
    (LOB-Bench calibrates on conditioning data; a recent window keeps the per-cut cost bounded)."""
    if history_rows is None:
        history_rows, history_books = context.history(since_s=CALIB_WINDOW_S)
    sel = np.ones(len(history_rows), dtype=bool)
    p = estimate_params(history_rows[sel], np.asarray(history_books)[sel], context.tick) if sel.any() else None
    if p is None:
        p = estimate_params(context.rows, context.books, context.tick)
    return p


class CSTGenerator:
    """Generator-contract wrapper (starter / fallback)."""

    def __init__(self, ckpt_dir=None):
        self.streams = {}

    def fit(self, train, meter, seed):
        return None

    def begin_cut(self, contexts):
        self._params = {c.key: calibrate(c) for c in contexts}

    def propose(self, states, max_rows, rng):
        out = []
        for st in states:
            key = st.context.key
            s = self.streams.get(key)
            if s is None:
                p = self._params.get(st.context.key) if hasattr(self, "_params") else None
                p = p or calibrate(st.context)
                s = self.streams[key] = CSTStream(p, st.context.books[-1], np.random.default_rng(rng.integers(1 << 62)))
            acts = []
            need = st.target - st.n_new
            for _ in range(min(4 * max_rows, max(1, 2 * need))):
                a = s.step(st.book)
                if a is None:
                    break
                acts.append(a)
            out.append(acts)
        return out
