"""Data views and context construction (fixed).

Layout of a data root (built at setup from the converted ITCH days):
    <root>/days.json                 [{"day": "D07", "era": "A", "close_s": 57600,
                                       "tickers": {"T03": {"tick": 100, "lot": 100, ...}}}, ...]
    <root>/<day>/<token>.msg.npy      itch2lobster rows (int64 [n, 8])
    <root>/<day>/<token>.book10.npy   top-10 books (built by rows2books at setup)
Day and ticker names in the root are already opaque (no dates, no symbols).

The same `build_context` is used for training contexts (TrainView.sample_contexts) and for the
frozen evaluation cuts, so a generator trained on training contexts sees exactly the evaluation
representation. Only the cut times differ: sample_contexts draws them uniformly in time, an
evaluation cut is the end of the nanosecond of a market event (its rows end the context).
"""
from __future__ import annotations

import json
import os
import subprocess

import numpy as np

from .api import ASK_DUMMY, BID_DUMMY, Context, TrainView as _TrainViewDoc
from .lobengine import Engine

NS = 1_000_000_000
NS_H = 3600 * NS
N_CTX = 500
CUT_START_S = 10 * 3600


def tick_at(price: int) -> int:
    """Rule 612 grid in ITCH units: one cent at or above $1, $0.0001 below."""
    return 100 if price >= 10000 else 1


# ---------------------------------------------------------------------- L3 replay
def l3_snapshots(msg: np.ndarray, cut_rows) -> dict:
    """One pass over the rows; L3 (time priority) just before each requested row."""
    want = sorted(set(int(c) for c in cut_rows))
    out = {}
    orders = {}
    typ, ids, sz, px, dr = msg[:, 1], msg[:, 2], msg[:, 3], msg[:, 4], msg[:, 5]
    j = 0
    i = 0
    n = len(msg)
    while j < len(want):
        stop = min(want[j], n)
        while i < stop:
            t = typ[i]
            if t == 1:
                orders[int(ids[i])] = [int(dr[i]), int(px[i]), int(sz[i])]
            elif 2 <= t <= 4:
                oid = int(ids[i])
                o = orders.get(oid)
                if o is not None:
                    o[2] -= int(sz[i])
                    if o[2] <= 0:
                        del orders[oid]
            i += 1
        out[want[j]] = [(oid, o[0], o[1], o[2]) for oid, o in orders.items()]
        j += 1
    return out


def last_trade_state(msg: np.ndarray, row: int):
    """(last_trade_px, last_p_sign) as itch2lobster's P-signing state just before `row`."""
    sub = msg[:row]
    tr = np.nonzero((sub[:, 1] == 4) | (sub[:, 1] == 5))[0]
    ltp = int(sub[tr[-1], 4]) if len(tr) else 0
    ps = np.nonzero(sub[:, 1] == 5)[0]
    lps = int(sub[ps[-1], 5]) if len(ps) else 1
    return ltp, lps


# ---------------------------------------------------------------------- contexts
class IdMap:
    """Dense per-context remapping of order ids (first appearance order)."""

    def __init__(self):
        self.m = {}

    def __call__(self, oid: int) -> int:
        oid = int(oid)
        if oid == 0:
            return 0
        v = self.m.get(oid)
        if v is None:
            v = self.m[oid] = len(self.m) + 1
        return v

    def remap_rows(self, rows: np.ndarray) -> np.ndarray:
        out = rows.copy()
        out[:, 2] = [self(x) for x in rows[:, 2]]
        return out


class VecIdMap:
    """Vectorised dense id remapping: codes 1.. in order of first appearance; 0 stays 0;
    ids never seen before get new codes (in first-appearance order) when first mapped."""

    def __init__(self, ids):
        import pandas as pd
        ids = np.asarray(ids, dtype=np.int64)
        ids = ids[ids != 0]
        codes, uniq = pd.factorize(ids, sort=False)
        self._pd = pd
        self.index = pd.Index(uniq)

    def size(self):
        return len(self.index)

    def map(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        out = self.index.get_indexer(ids).astype(np.int64)
        new = (out < 0) & (ids != 0)
        if new.any():
            _, extra = self._pd.factorize(ids[new], sort=False)
            self.index = self.index.append(self._pd.Index(extra))
            out = self.index.get_indexer(ids).astype(np.int64)
        out = out + 1
        out[ids == 0] = 0
        return out


def l3_at_row(path_msg: str, row: int, rows2l3: str, tmp_dir: str):
    """L3 just before `row` via the C++ helper (same rule as l3_snapshots)."""
    import threading
    out = os.path.join(tmp_dir, f"l3_{os.getpid()}_{threading.get_ident()}_{row}.npy")
    subprocess.run([rows2l3, path_msg, str(row), out], check=True)
    a = np.load(out)
    os.remove(out)
    return a


def _rel_books(books: np.ndarray, p0: int) -> np.ndarray:
    b = np.array(books, dtype=np.int64, copy=True)
    pc = b[:, 0::2]
    real = (pc != ASK_DUMMY) & (pc != BID_DUMMY)
    pc[real] -= p0
    b[:, 0::2] = pc
    return b


def _rel_rows(rows: np.ndarray, p0: int, t0: int) -> np.ndarray:
    r = np.array(rows[:, :6], dtype=np.int64, copy=True)
    r[:, 0] -= t0
    r[:, 4] = np.where(r[:, 1] <= 5, r[:, 4] - p0, r[:, 4])
    return r


def cut_row(msg: np.ndarray, t_cut_ns: int) -> int:
    """First row strictly after the cut time: rows [0, c) are history."""
    return int(np.searchsorted(msg[:, 0], t_cut_ns, side="right"))


def build_context(msg, books, tmeta, close_s, t_cut_ns, key, token, horizon=N_CTX,
                  with_history=True, l3=None, return_hist=False):
    """Context + realised continuation + engine seed for a cut at time t_cut_ns.

    Returns dict(context, real_rows, real_books, l3_abs (remapped ids, absolute prices),
    p0, t0, idmap, first_id, last_trade_px, last_p_sign) or None if the cut is unusable
    (fewer than N_CTX rows before it, no two-sided book, or a continuation shorter than horizon).
    """
    c = cut_row(msg, t_cut_ns)
    keep = np.nonzero(msg[:c, 1] <= 5)[0]
    if len(keep) < N_CTX:
        return None
    b_cut = books[c - 1]
    if b_cut[0] == ASK_DUMMY or b_cut[2] == BID_DUMMY:
        return None
    mid = (int(b_cut[0]) + int(b_cut[2])) / 2.0
    tick = tick_at(int(b_cut[2]))
    p0 = int(mid // tick) * tick
    t0 = int(t_cut_ns)
    if l3 is None:
        l3 = l3_snapshots(msg, [c])[c]
    l3 = np.asarray(l3, dtype=np.int64).reshape(-1, 4)
    ctx_idx = keep[-N_CTX:]
    # ids: dense codes in order of first appearance (history first, then the continuation)
    idm = VecIdMap(msg[keep, 2])
    l3_ids = idm.map(l3[:, 0])
    l3_rm = np.column_stack([l3_ids, l3[:, 1], l3[:, 2] - p0, l3[:, 3]]).astype(np.int64)
    l3_abs = [tuple(int(v) for v in row) for row in np.column_stack([l3_ids, l3[:, 1:]])]
    rows_ctx = _rel_rows(msg[ctx_idx], p0, t0)
    rows_ctx[:, 2] = idm.map(msg[ctx_idx, 2])
    books_ctx = _rel_books(books[ctx_idx], p0)
    # realised continuation: types 1-5 until `horizon` type 1-4 rows
    seg = msg[c:c + 50 * horizon + 1000]
    ok = (seg[:, 1] >= 1) & (seg[:, 1] <= 5)
    cnt = np.cumsum(ok & (seg[:, 1] <= 4))
    if len(cnt) == 0 or cnt[-1] < horizon:
        seg = msg[c:]
        ok = (seg[:, 1] >= 1) & (seg[:, 1] <= 5)
        cnt = np.cumsum(ok & (seg[:, 1] <= 4))
        if len(cnt) == 0 or cnt[-1] < horizon:
            return None
    last = int(np.searchsorted(cnt, horizon))  # first index where count reaches horizon
    out = c + np.nonzero(ok[:last + 1])[0]
    real_rows = _rel_rows(msg[out], p0, t0)
    real_rows[:, 2] = idm.map(msg[out, 2])
    real_books = _rel_books(books[out], p0)
    first_id = idm.size() + 1
    ltp, lps = last_trade_state(msg, c)

    hist = None
    if with_history:
        def hist(since_s=None, rows_only=False, _m=msg, _b=books, _k=keep, _p0=p0, _t0=t0, _idm=idm):
            k = _k if since_s is None else _k[_m[_k, 0] >= _t0 - int(since_s * NS)]
            r = _rel_rows(_m[k], _p0, _t0)
            r[:, 2] = _idm.map(_m[k, 2])
            if rows_only:
                return r
            return r, _rel_books(_b[k], _p0)

    ctx = Context(
        key=key, token=token, tick=tick, lot=int(tmeta.get("lot", 100)),
        log2_mid_ticks=int(round(np.log2(max(mid, 1.0) / tick))),
        mid_mod_100=int(round(mid / tick)) % 100, p0_mod_100=int(p0 // tick) % 100,
        tod_s=t_cut_ns / NS, to_close_s=close_s - t_cut_ns / NS,
        rows=rows_ctx, books=books_ctx, l3=l3_rm, _history=hist)
    extra = {}
    if return_hist:
        hr = _rel_rows(msg[keep], p0, t0)
        hr[:, 2] = idm.map(msg[keep, 2])
        extra["hist_rows"] = hr
    return dict(context=ctx, real_rows=real_rows, real_books=real_books, l3_abs=l3_abs, **extra,
                p0=p0, t0=t0, first_id=first_id, last_trade_px=(ltp - p0) if ltp else None,
                last_p_sign=lps, cut_row=c, idmap=idm)


def engine_for(seed_info, seed=0) -> Engine:
    """Engine in the context's relative frames (prices - p0, times - t0, remapped ids)."""
    p0 = seed_info["p0"]
    l3 = [(o, s, p - p0, z) for o, s, p, z in seed_info["l3_abs"]]
    e = Engine.from_l3(l3, t=0, tick=100, seed=seed, first_id=seed_info["first_id"],
                       last_trade_px=seed_info["last_trade_px"], last_p_sign=seed_info["last_p_sign"])
    e.p0 = p0  # grid checks must use absolute prices
    return e


# ---------------------------------------------------------------------- pre-cut rules
def precut_ok(msg, books, t_cut_ns, close_s, horizon, min_margin_s=300.0):
    """Exclusion rules that use only information before the cut.

    * no trading action (type 7 row) in the 10 minutes before the cut;
    * a two-sided book at the cut;
    * late-cut rule: at the pre-cut 30-minute type 1-4 rate, 2x the expected time to emit
      `horizon` rows (plus a 5-minute margin) must end before the close.
    """
    c = cut_row(msg, t_cut_ns)
    if c < N_CTX:
        return False
    lo = int(np.searchsorted(msg[:, 0], t_cut_ns - 600 * NS, side="left"))
    if np.any(msg[lo:c, 1] == 7):
        return False
    b = books[c - 1]
    if b[0] == ASK_DUMMY or b[2] == BID_DUMMY:
        return False
    lo30 = int(np.searchsorted(msg[:, 0], t_cut_ns - 1800 * NS, side="left"))
    n30 = int(np.sum(msg[lo30:c, 1] <= 4))
    if n30 == 0:
        return False
    rate = n30 / 1800.0
    need = 2.0 * horizon / rate + min_margin_s
    return t_cut_ns / NS + need <= close_s


# ---------------------------------------------------------------------- TrainView
def ensure_books(path_msg: str, rows2books: str, cache_dir: str, key: str,
                 cap_bytes: int = 40 << 30) -> str:
    """Top-10 books for one ticker-day, built on demand by rows2books into a size-capped cache
    (all training books together are ~90 GB at int64, so they are not materialised up front)."""
    os.makedirs(cache_dir, exist_ok=True)
    out = os.path.join(cache_dir, key + ".book10.npy")
    if os.path.exists(out):
        os.utime(out)
        return out
    cap_bytes = int(os.environ.get("LOB_BOOK_CACHE_CAP", cap_bytes))
    files = []
    for x in os.listdir(cache_dir):
        f = os.path.join(cache_dir, x)
        if not f.endswith(".npy"):
            continue
        try:
            files.append((os.path.getmtime(f), os.path.getsize(f), f))
        except OSError:  # evicted or renamed concurrently
            pass
    files.sort()
    total = sum(sz for _, sz, _ in files)
    for _, sz, f in files:
        if total < cap_bytes:
            break
        try:
            os.remove(f)
            total -= sz
        except OSError:
            pass
    import threading
    import uuid
    tmp = f"{out}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    subprocess.run([rows2books, path_msg, tmp, "10"], check=True)
    os.replace(tmp, out)  # concurrent builders write identical bytes; last rename wins
    return out


class TrainView(_TrainViewDoc):
    """Read-only training data over a data root (see module docstring)."""

    def __init__(self, root: str, include_days=None, cache_dir=None, rows2books=None):
        self.root = root
        self.cache_dir = cache_dir or os.environ.get("LOB_BOOK_CACHE", os.path.join(root, ".books"))
        self.rows2books = rows2books or os.environ.get("LOB_ROWS2BOOKS", "rows2books")
        with open(os.path.join(root, "days.json")) as f:
            days = json.load(f)
        self._days = [d for d in days if include_days is None or d["day"] in include_days]
        self._by = {d["day"]: d for d in self._days}

    def days(self):
        return [(d["day"], d["era"]) for d in self._days]

    def tickers(self, day):
        return sorted(self._by[day]["tickers"])

    def meta(self, day, token):
        return dict(self._by[day]["tickers"][token], close_s=self._by[day]["close_s"])

    def rows(self, day, token):
        return np.load(os.path.join(self.root, day, f"{token}.msg.npy"), mmap_mode="r")[:, :6]

    def books(self, day, token):
        p = ensure_books(os.path.join(self.root, day, f"{token}.msg.npy"), self.rows2books,
                         self.cache_dir, f"{day}_{token}")
        return np.load(p, mmap_mode="r")

    def l3_at(self, day, token, row):
        m = np.load(os.path.join(self.root, day, f"{token}.msg.npy"), mmap_mode="r")
        return l3_snapshots(m, [row])[row]

    def engine(self, **kw):
        return Engine(**kw)

    def sample_contexts(self, n, rng, horizon=N_CTX, days=None, with_history=False):
        """n training contexts at uniform continuous cut times in [10:00, close) (pre-cut rules
        applied; evaluation cuts are event-locked instead), each with its realised continuation."""
        rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
        pool = [(d, t) for d in (days or [x for x, _ in self.days()]) for t in self.tickers(d)]
        out = []
        tries = 0
        while len(out) < n and tries < 50 * n:
            tries += 1
            d, tok = pool[rng.integers(len(pool))]
            close_s = self._by[d]["close_s"]
            t_cut = int(rng.uniform(CUT_START_S, close_s) * NS)
            m = np.load(os.path.join(self.root, d, f"{tok}.msg.npy"), mmap_mode="r")
            b = self.books(d, tok)
            if not precut_ok(m, b, t_cut, close_s, horizon):
                continue
            ci = build_context(np.asarray(m), b, self._by[d]["tickers"][tok], close_s, t_cut,
                               key=f"train-{d}-{tok}-{t_cut}", token=tok, horizon=horizon,
                               with_history=with_history)
            if ci is not None:
                out.append((ci["context"], ci["real_rows"], ci["real_books"]))
        return out
