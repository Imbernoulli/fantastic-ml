"""Event-locked evaluation: touch events, their classes,
the low-analogue test, and per-class response features. Trusted; host-side.

Event unit: one NANOSECOND whose net top-of-book change (best prices or sizes) is non-zero. A
replace (delete + add in one nanosecond) therefore counts only through the touch change it makes.

Classes (codes):
  0 MO0  trade that leaves the resting touch price in place     (Eisler MO_0)
  1 MO1  trade that removes the resting touch price            (Eisler MO_1, "MO'")
  2 LO0  touch queue grows, no price change                    (Eisler LO_0)
  3 LO1  a touch price improves (order inside the spread)      (Eisler LO_1, "LO'")
  4 CA0  touch queue shrinks without a trade, no price change  (Eisler CA_0)
  5 CA1  a touch price worsens without a trade                 (Eisler CA_1, "CA'")
  6 SW   trade with fills at >= 2 prices (sweep)
  7 BIG  trade whose footprint is >= p99 of the earlier same-day footprints (needs >= 200)
A trade takes the first class it fits in the order BIG, SW, MO1, MO0. A footprint is one resting
side's type-4 size in the nanosecond; hidden prints of that side in the same nanosecond add size but
a hidden-only nanosecond never qualifies.
Eisler sign eps: trades = aggressor side; LO = side of the improved/grown quote (+1 bid);
CA = minus the side of the worsened/shrunk quote.
"""
from __future__ import annotations

import math

import numpy as np

ASK_DUMMY = 9999999999
BID_DUMMY = -9999999999
CLASSES = ("MO0", "MO1", "LO0", "LO1", "CA0", "CA1", "SW", "BIG")
DEPLETING = {"MO1", "SW", "CA1"}          # plus BIG when it removes the touch price
NS = 1_000_000_000
BIG_MIN_HISTORY = 200


# ------------------------------------------------------------------ classification
def classify(msg, books, open_ns=34200 * NS):
    """All touch events of one ticker-day. msg [n,>=6] (t, type, id, size, price, dir), books [n,40]
    after each row, absolute frames. Returns a dict of arrays, one entry per event, in time order:
      end (index of the event nanosecond's last row), t, cls, eps, side (resting/quote side +1 bid),
      price (touch price the event acted on; the new price for LO1), oid (the event's limit order
      for LO0/LO1, else -1), foot (trade footprint), depl (touch price removed), key (post-event
      book key: spread ticks, round log2 bid/ask L1 size), tick."""
    msg = np.asarray(msg)
    books = np.asarray(books)
    t = msg[:, 0]
    typ = msg[:, 1]
    n = len(msg)
    # nanosecond groups over rows of types 1-5
    starts = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
    ends = np.r_[starts[1:] - 1, n - 1]
    keep = t[starts] >= open_ns
    starts, ends = starts[keep], ends[keep]
    out = {k: [] for k in ("end", "t", "cls", "eps", "side", "price", "oid", "foot", "depl", "key", "tick")}
    feet = []  # earlier footprints (same day, from the open)
    for s, e in zip(starts, ends):
        if s == 0:
            continue
        b0, b1 = books[s - 1], books[e]
        if b0[0] == ASK_DUMMY or b0[2] == BID_DUMMY or b1[0] == ASK_DUMMY or b1[2] == BID_DUMMY:
            continue
        ty = typ[s:e + 1]
        if not np.any((ty >= 1) & (ty <= 5)):
            continue
        tick = 100 if b0[2] >= 10000 else 1
        cls = None
        rows = msg[s:e + 1]
        ex = rows[rows[:, 1] == 4]
        if len(ex):
            # the resting side with the larger visible footprint is the event
            fb = ex[ex[:, 5] > 0, 3].sum()
            fa = ex[ex[:, 5] < 0, 3].sum()
            side = 1 if fb >= fa else -1
            exs = ex[ex[:, 5] == side]
            hid = rows[(rows[:, 1] == 5) & (rows[:, 5] == side), 3].sum()
            foot = int(exs[:, 3].sum() + hid)
            touch0 = b0[2] if side > 0 else b0[0]
            touch1 = b1[2] if side > 0 else b1[0]
            depl = bool(touch1 != touch0)
            big = len(feet) >= BIG_MIN_HISTORY and foot >= np.percentile(feet, 99)
            if big:
                cls = "BIG"
            elif len(np.unique(exs[:, 4])) >= 2:
                cls = "SW"
            elif depl:
                cls = "MO1"
            else:
                cls = "MO0"
            feet.append(foot)
            eps, price, oid = -side, int(touch0), -1
        else:
            if (b0[0], b0[1], b0[2], b0[3]) == (b1[0], b1[1], b1[2], b1[3]):
                continue
            foot, depl = 0, False
            bid_imp, ask_imp = b1[2] > b0[2], b1[0] < b0[0]
            bid_wor, ask_wor = b1[2] < b0[2], b1[0] > b0[0]
            if bid_imp or ask_imp:
                cls, side = "LO1", (1 if bid_imp else -1)
                price = int(b1[2] if side > 0 else b1[0])
                eps = side
            elif bid_wor or ask_wor:
                cls, side = "CA1", (1 if bid_wor else -1)
                price = int(b0[2] if side > 0 else b0[0])
                eps, depl = -side, True
            else:
                db, da = int(b1[3]) - int(b0[3]), int(b1[1]) - int(b0[1])
                side = 1 if abs(db) >= abs(da) else -1
                d = db if side > 0 else da
                if d == 0:
                    continue
                cls = "LO0" if d > 0 else "CA0"
                price = int(b0[2] if side > 0 else b0[0])
                eps = side if d > 0 else -side
            oid = -1
            if cls in ("LO0", "LO1"):
                adds = rows[(rows[:, 1] == 1) & (rows[:, 5] == side) & (rows[:, 4] == price)]
                if len(adds):
                    oid = int(adds[-1, 2])
        if cls == "BIG" and not depl:
            pass
        out["end"].append(int(e))
        out["t"].append(int(t[e]))
        out["cls"].append(CLASSES.index(cls))
        out["eps"].append(int(eps))
        out["side"].append(int(side))
        out["price"].append(int(price))
        out["oid"].append(int(oid))
        out["foot"].append(int(foot))
        out["depl"].append(bool(depl))
        sp = int(round((b1[0] - b1[2]) / tick))
        out["key"].append((sp, int(round(math.log2(max(1, b1[3])))), int(round(math.log2(max(1, b1[1]))))))
        out["tick"].append(tick)
    return {k: (np.array(v) if k != "key" else v) for k, v in out.items()}


def analogue_counts(ev):
    """For each event: the number of EARLIER same-session events of the same class whose post-event
    book key (spread in ticks, round log2 L1 sizes) matches."""
    seen = {}
    out = np.zeros(len(ev["cls"]), dtype=np.int64)
    for i, (c, k) in enumerate(zip(ev["cls"], ev["key"])):
        kk = (int(c), k)
        out[i] = seen.get(kk, 0)
        seen[kk] = out[i] + 1
    return out


# ------------------------------------------------------------------ response features
COMMON = ("dmid20", "dmid100", "first_sign", "first_delay", "imb_agree", "dmid5", "dmid1s",
          "strades20", "svol100")
SPECIFIC = {
    "depleting": ("refill", "dspread20", "depq20"),
    "MO0": ("qev20",), "CA0": ("qev20",),
    "LO0": ("ttfc",), "LO1": ("ttfc",),
}
# priority order when more than 8 survive pruning (class-specific first: they are the point)
# order flow ranked above dmid5/dmid1s (dmid5 is nested in dmid20, dmid1s mixes
# response with event rate)
PRIORITY = ("dmid20", "refill", "qev20", "ttfc", "dmid100", "dspread20", "depq20", "first_sign",
            "first_delay", "imb_agree", "strades20", "svol100", "dmid5", "dmid1s")
LOG_FLOOR = 1e-3


def candidates(cls_name, depleting):
    spec = SPECIFIC["depleting"] if (cls_name in DEPLETING or (cls_name == "BIG" and depleting)) else \
        SPECIFIC.get(cls_name, ())
    return tuple(f for f in PRIORITY if f in COMMON or f in spec)


def _mid(b):
    if b[0] == ASK_DUMMY or b[2] == BID_DUMMY:
        return np.nan
    return (float(b[0]) + float(b[2])) / 2.0


def features(rows, books, ev, horizon=100):
    """Response of one continuation (rows/books after the cut, cut-relative times, same price frame
    as ev) to the event ev = dict(cls, eps, side, price, oid, depl, b_tau (book after the event),
    spread_med (pre-cut median spread, price units), depth_med (pre-cut median L1 size), tick).
    Returns {feature: value}, NaN where undefined (the scorer's worst case applies)."""
    rows = np.asarray(rows)
    books = np.asarray(books)
    cnt = np.cumsum((rows[:, 1] >= 1) & (rows[:, 1] <= 4)) if len(rows) else np.zeros(0)
    keep = cnt <= horizon
    rows, books, cnt = rows[keep], books[keep], cnt[keep]
    eps, sm = ev["eps"], max(float(ev["spread_med"]), float(ev["tick"]))
    m0 = _mid(ev["b_tau"])
    mids = np.array([_mid(b) for b in books]) if len(books) else np.zeros(0)
    f = {}

    def mid_at_row(k):
        j = np.searchsorted(cnt, k)  # first row whose count reaches k
        if j >= len(cnt):
            return mids[-1] if len(mids) else m0
        return mids[j]

    for k, name in ((5, "dmid5"), (20, "dmid20"), (100, "dmid100")):
        f[name] = (mid_at_row(k) - m0) * eps / sm
    tt = rows[:, 0] if len(rows) else np.zeros(0)
    j1 = np.searchsorted(tt, NS, side="right") - 1
    f["dmid1s"] = ((mids[j1] if j1 >= 0 else m0) - m0) * eps / sm
    mv = np.flatnonzero(np.isfinite(mids) & (mids != m0))
    t_end = float(tt[-1]) / NS if len(tt) else 0.0
    if len(mv):
        d = np.sign(mids[mv[0]] - m0)
        f["first_sign"] = float(d * eps)
        f["first_delay"] = math.log(max(float(tt[mv[0]]) / NS, 0.0) + LOG_FLOOR)
        b = ev["b_tau"]
        imb = np.sign(float(b[3]) - float(b[1]))
        f["imb_agree"] = float(d * imb)  # +1 agrees, -1 disagrees, 0 zero imbalance
    else:  # censored at the horizon: no move = sign 0, delay = horizon time
        f["first_sign"] = 0.0
        f["first_delay"] = math.log(t_end + LOG_FLOOR)
        f["imb_agree"] = 0.0
    ex = rows[rows[:, 1] == 4] if len(rows) else rows
    ex20 = ex[cnt[rows[:, 1] == 4] <= 20] if len(ex) else ex
    f["strades20"] = float(np.sum(-ex20[:, 5]) * eps) / 20.0 if len(ex20) else 0.0
    # heavy-tailed: asinh before scaling
    f["svol100"] = math.asinh(float(np.sum(-ex[:, 5] * ex[:, 3]) * eps) / max(1.0, float(ev["depth_med"]))) \
        if len(ex) else 0.0
    side, price = ev["side"], ev["price"]
    cn = CLASSES[ev["cls"]] if isinstance(ev["cls"], (int, np.integer)) else ev["cls"]
    if cn in DEPLETING or (cn == "BIG" and ev["depl"]):
        col = 2 if side > 0 else 0
        back = np.flatnonzero((books[:, col] >= price) if side > 0 else (books[:, col] <= price)) if len(books) else []
        f["refill"] = math.log((float(tt[back[0]]) / NS if len(back) else t_end) + LOG_FLOOR)
        b20 = books[min(np.searchsorted(cnt, 20), len(books) - 1)] if len(books) else ev["b_tau"]
        bt = ev["b_tau"]
        f["dspread20"] = ((float(b20[0]) - float(b20[2])) - (float(bt[0]) - float(bt[2]))) / sm
        q0 = float(bt[3] if side > 0 else bt[1])
        f["depq20"] = float(b20[3] if side > 0 else b20[1]) / max(1.0, q0)
    if cn in ("MO0", "CA0"):
        b20 = books[min(np.searchsorted(cnt, 20), len(books) - 1)] if len(books) else ev["b_tau"]
        f["qev20"] = _size_at(b20, side, price) / max(1.0, _size_at(ev["b_tau"], side, price))
    if cn in ("LO0", "LO1"):
        oid = ev["oid"]
        if oid < 0:  # the event's own order is not identifiable: censored like no fill/cancel
            f["ttfc"] = math.log(t_end + LOG_FLOOR)
        else:
            hit = np.flatnonzero((rows[:, 2] == oid) & ((rows[:, 1] == 3) | (rows[:, 1] == 4))) if len(rows) else []
            f["ttfc"] = math.log((float(tt[hit[0]]) / NS if len(hit) else t_end) + LOG_FLOOR)
    return f


def _size_at(b, side, price):
    cols = range(2, 40, 4) if side > 0 else range(0, 40, 4)
    for c in cols:
        if b[c] == price:
            return float(b[c + 1])
    return 0.0


# ------------------------------------------------------------------ scoring
def floors(name, tick, spread_med):
    if name.startswith("dmid") or name == "dspread20":
        return tick / max(spread_med, tick)  # one tick in pre-cut median spreads
    if name in ("first_delay", "refill", "ttfc"):
        return LOG_FLOOR
    if name == "strades20":
        return 1.0 / 20
    if name == "svol100":
        return 0.1  # asinh units
    if name in ("first_sign", "imb_agree"):
        return 1.0 / 100
    return 1e-3


# ------------------------------------------------------------------ the stimulus of a context
def footprints(msg):
    """Visible type-4 footprint per (nanosecond, resting side), in time order (hidden prints of the
    same side and nanosecond add size). Vectorised."""
    msg = np.asarray(msg)
    ex = msg[(msg[:, 1] == 4) | (msg[:, 1] == 5)]
    if not len(ex):
        return np.zeros(0)
    key = np.stack([ex[:, 0], ex[:, 5]], 1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    vis = np.zeros(len(u), bool)
    np.logical_or.at(vis, inv.ravel(), ex[:, 1] == 4)
    size = np.zeros(len(u))
    np.add.at(size, inv.ravel(), ex[:, 3])
    order = np.argsort(u[:, 0], kind="stable")
    return size[order][vis[order]]


def classify_last(msg, books):
    """Class of the LAST nanosecond of a context (the stimulus of an event-locked cut) with the
    same rules as classify(); BIG uses the earlier footprints of the same rows. Works in any frame
    (relative prices/times). Returns the event dict of classify() for that nanosecond, or None."""
    msg = np.asarray(msg)
    books = np.asarray(books)
    t = msg[:, 0]
    s = int(np.searchsorted(t, t[-1], side="left"))
    if s == 0:
        return None
    sub_m = msg[s - 1:]
    sub_b = books[s - 1:]
    feet = footprints(msg[:s])
    ev = classify(sub_m, sub_b, open_ns=int(t[-1]))
    if not len(ev["cls"]):
        return None
    out = {k: (v[-1] if k != "key" else v[-1]) for k, v in ev.items()}
    if CLASSES[out["cls"]] in ("SW", "MO1", "MO0") and len(feet) >= BIG_MIN_HISTORY \
            and out["foot"] >= np.percentile(feet, 99):
        out["cls"] = CLASSES.index("BIG")
    return out
