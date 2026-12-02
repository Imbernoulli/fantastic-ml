"""lobengine: strict L3 limit-order-book engine (fixed, task-owned).

Every generated message goes through this engine; real continuations replay through the same
path. The engine emits LOBSTER rows exactly as itch2lobster writes them and counts rejects by
reason. A rejected action changes nothing.

Rows are tuples (time_ns, type, order_id, size, price, direction):
  1 new limit order (resting)           2 partial cancel        3 delete (size = remaining)
  4 execution of a visible order (the resting order's id/price/side)
  5 hidden execution (direction = side of the hidden resting order, signed by price vs mid)

Actions (all carry a timestamp t in ns after midnight; timestamps never decrease):
  ("LIMIT", t, side, price, size)          side +1 buy / -1 sell. Marketable part fills against
                                           the opposite side in price-time priority (one type-4
                                           row per fill); the remainder rests as a type-1 row
                                           with a fresh engine id.
  ("MARKET", t, side, size)                fills only (no remainder).
  ("EXECUTE", t, order_id, size)           a visible order at its side's best price (any queue
                                           position: ~4% of real executions hit a non-front order).
  ("CANCEL", t, order_id, size)            partial cancel; size == remaining -> delete (type 3).
  ("DELETE", t, order_id)                  type 3.
  ("CANCEL_LEVEL", t, side, price, size)   cancel `size` from an order drawn uniformly among the
                                           orders at that level whose remaining size >= size.
  ("HIDDEN_EXEC", t, price, size)          price in [best bid, best ask]; type 5.
Any action that would empty a book side is rejected.
"""
from __future__ import annotations

import bisect
import random

import numpy as np

ASK_DUMMY = 9999999999
BID_DUMMY = -9999999999
MAX_SIZE = 10_000_000
MAX_PRICE = 2**31 - 1

REJECT_REASONS = (
    "bad_action", "time_decrease", "bad_side", "bad_size", "bad_price", "off_tick",
    "unknown_id", "size_exceeds_remaining", "execute_not_at_best", "empty_side",
    "level_empty", "no_order_at_level", "hidden_outside_spread", "no_two_sided_book",
    "insufficient_liquidity",
)


class Reject(Exception):
    pass


class _Side:
    """One side of the book: sorted prices, FIFO queue per level, aggregate size per level."""

    __slots__ = ("sign", "prices", "queues", "agg")

    def __init__(self, sign):
        self.sign = sign  # +1 bids (best = max), -1 asks (best = min)
        self.prices = []  # ascending
        self.queues = {}  # price -> dict(order_id -> None), insertion ordered = time priority
        self.agg = {}

    def best(self):
        if not self.prices:
            return None
        return self.prices[-1] if self.sign > 0 else self.prices[0]

    def add(self, price, oid, size):
        q = self.queues.get(price)
        if q is None:
            q = self.queues[price] = {}
            self.agg[price] = 0
            bisect.insort(self.prices, price)
        q[oid] = None
        self.agg[price] += size

    def remove_size(self, price, oid, size, drop):
        self.agg[price] -= size
        if drop:
            q = self.queues[price]
            del q[oid]
            if not q:
                del self.queues[price]
                del self.agg[price]
                i = bisect.bisect_left(self.prices, price)
                del self.prices[i]

    def n_orders(self):
        return sum(len(q) for q in self.queues.values())

    def levels_from_best(self):
        return reversed(self.prices) if self.sign > 0 else iter(self.prices)


class Engine:
    def __init__(self, tick=100, seed=0, first_id=1, allow_empty_side=False):
        self.tick = int(tick)  # grid at/above $1 (x10000 units); below $1 the grid is 1
        self.bids = _Side(+1)
        self.asks = _Side(-1)
        self.orders = {}  # id -> [side, price, size]
        self.t = 0
        self.next_id = int(first_id)
        self.rng = random.Random(seed)
        self.last_trade_px = None  # None = no trade yet (prices may be relative, so 0 is valid)
        self.last_p_sign = 1
        self.rejects = {r: 0 for r in REJECT_REASONS}
        self.n_accepted = 0
        # diagnostic only (full-day replays from an empty 04:00 book); generation never sets it
        self.allow_empty_side = bool(allow_empty_side)
        # price anchor: when the engine runs in a context's relative frame (prices - P0), grid
        # and positivity checks apply to the absolute price p + p0
        self.p0 = 0

    # ---------------------------------------------------------------- state import / export
    @classmethod
    def from_l3(cls, l3, t, tick=100, seed=0, first_id=None, last_trade_px=None, last_p_sign=1):
        """l3: iterable of (order_id, side, price, size) in time priority (earliest first)."""
        e = cls(tick=tick, seed=seed)
        mx = 0
        for oid, side, price, size in l3:
            oid, side, price, size = int(oid), int(side), int(price), int(size)
            e.orders[oid] = [side, price, size]
            (e.bids if side > 0 else e.asks).add(price, oid, size)
            mx = max(mx, oid)
        e.t = int(t)
        e.next_id = int(first_id) if first_id is not None else mx + 1
        e.last_trade_px = None if last_trade_px is None else int(last_trade_px)
        e.last_p_sign = int(last_p_sign)
        e.p0 = 0
        return e

    def l3(self):
        """Orders in time priority per level: list of (id, side, price, size)."""
        out = []
        for sd in (self.asks, self.bids):
            for p in sd.levels_from_best():
                for oid in sd.queues[p]:
                    o = self.orders[oid]
                    out.append((oid, o[0], o[1], o[2]))
        return out

    def top(self, n=10):
        """LOBSTER layout: ask_p1, ask_s1, bid_p1, bid_s1, ... (length 4n, int64)."""
        out = np.empty(4 * n, dtype=np.int64)
        out[0::4] = ASK_DUMMY
        out[1::4] = 0
        out[2::4] = BID_DUMMY
        out[3::4] = 0
        ap = self.asks.prices
        for i in range(min(n, len(ap))):
            p = ap[i]
            out[4 * i] = p
            out[4 * i + 1] = self.asks.agg[p]
        bp = self.bids.prices
        for i in range(min(n, len(bp))):
            p = bp[-1 - i]
            out[4 * i + 2] = p
            out[4 * i + 3] = self.bids.agg[p]
        return out

    def best_bid(self):
        return self.bids.best()

    def best_ask(self):
        return self.asks.best()

    # ---------------------------------------------------------------- helpers
    def _side(self, s):
        return self.bids if s > 0 else self.asks

    def _check_time(self, t):
        t = int(t)
        if t < self.t:
            raise Reject("time_decrease")
        return t

    def _check_size(self, size):
        if not isinstance(size, (int, np.integer)) or size <= 0 or size > MAX_SIZE:
            raise Reject("bad_size")
        return int(size)

    def _check_price(self, price):
        if not isinstance(price, (int, np.integer)):
            raise Reject("bad_price")
        price = int(price)
        a = price + self.p0
        if a <= 0 or a > MAX_PRICE:
            raise Reject("bad_price")
        # Reg NMS Rule 612: one-cent grid at or above $1.00, $0.0001 below (prices x10000).
        if a >= 10000 and a % self.tick:
            raise Reject("off_tick")
        return price

    def _new_id(self):
        i = self.next_id
        self.next_id += 1
        return i

    def _plan_fills(self, side, size, limit_price):
        """Fills of an aggressive order of `side` against the opposite side, front of queue
        first. Returns (fills [(oid, px, qty)], filled_qty, consumed_whole_side)."""
        opp = self._side(-side)
        fills = []
        left = size
        for p in opp.levels_from_best():
            if limit_price is not None and (p > limit_price if side > 0 else p < limit_price):
                break
            for oid in opp.queues[p]:
                q = min(left, self.orders[oid][2])
                fills.append((oid, p, q))
                left -= q
                if left == 0:
                    break
            if left == 0:
                break
        filled = size - left
        if filled == 0:
            return fills, 0, False
        return fills, filled, filled == sum(opp.agg.values())

    def _apply_fills(self, t, fills):
        rows = []
        for oid, p, q in fills:
            o = self.orders[oid]
            o[2] -= q
            gone = o[2] == 0
            self._side(o[0]).remove_size(p, oid, q, gone)
            if gone:
                del self.orders[oid]
            rows.append((t, 4, oid, q, p, o[0]))
            self.last_trade_px = p
        return rows

    # ---------------------------------------------------------------- the one entry point
    def apply(self, action):
        """Apply one action. Returns (rows, None) or ([], reject_reason)."""
        try:
            rows = self._apply(action)
        except Reject as r:
            reason = str(r)
            self.rejects[reason] = self.rejects.get(reason, 0) + 1
            return [], reason
        except (TypeError, ValueError, IndexError):
            self.rejects["bad_action"] += 1
            return [], "bad_action"
        self.n_accepted += 1
        return rows, None

    def _apply(self, a):
        kind = a[0]
        if kind == "LIMIT":
            _, t, side, price, size = a
            t = self._check_time(t)
            if side not in (1, -1):
                raise Reject("bad_side")
            price = self._check_price(price)
            size = self._check_size(size)
            fills, filled, wipes = self._plan_fills(side, size, price)
            if wipes and filled > 0 and not self.allow_empty_side:
                raise Reject("empty_side")
            self.t = t
            rows = self._apply_fills(t, fills)
            rem = size - filled
            if rem > 0:
                oid = self._new_id()
                self.orders[oid] = [side, price, rem]
                self._side(side).add(price, oid, rem)
                rows.append((t, 1, oid, rem, price, side))
            return rows
        if kind == "MARKET":
            _, t, side, size = a
            t = self._check_time(t)
            if side not in (1, -1):
                raise Reject("bad_side")
            size = self._check_size(size)
            fills, filled, wipes = self._plan_fills(side, size, None)
            if filled < size:
                raise Reject("insufficient_liquidity")
            if wipes and not self.allow_empty_side:
                raise Reject("empty_side")
            self.t = t
            return self._apply_fills(t, fills)
        if kind == "EXECUTE":
            _, t, oid, size = a
            t = self._check_time(t)
            o = self.orders.get(oid)
            if o is None:
                raise Reject("unknown_id")
            size = self._check_size(size)
            if size > o[2]:
                raise Reject("size_exceeds_remaining")
            sd = self._side(o[0])
            if o[1] != sd.best():
                raise Reject("execute_not_at_best")
            if (size == o[2] and len(sd.prices) == 1 and len(sd.queues[o[1]]) == 1
                    and not self.allow_empty_side):
                raise Reject("empty_side")
            self.t = t
            return self._apply_fills(t, [(oid, o[1], size)])
        if kind in ("CANCEL", "DELETE"):
            if kind == "CANCEL":
                _, t, oid, size = a
            else:
                _, t, oid = a
                size = None
            t = self._check_time(t)
            o = self.orders.get(oid)
            if o is None:
                raise Reject("unknown_id")
            size = o[2] if size is None else self._check_size(size)
            if size > o[2]:
                raise Reject("size_exceeds_remaining")
            return self._cancel(t, oid, o, size)
        if kind == "CANCEL_LEVEL":
            _, t, side, price, size = a
            t = self._check_time(t)
            if side not in (1, -1):
                raise Reject("bad_side")
            price = self._check_price(price)
            size = self._check_size(size)
            q = self._side(side).queues.get(price)
            if not q:
                raise Reject("level_empty")
            cands = [oid for oid in q if self.orders[oid][2] >= size]
            if not cands:
                raise Reject("no_order_at_level")
            oid = cands[self.rng.randrange(len(cands))]
            return self._cancel(t, oid, self.orders[oid], size)
        if kind == "HIDDEN_EXEC":
            _, t, price, size = a
            t = self._check_time(t)
            price = self._check_hidden_px(price)
            size = self._check_size(size)
            bb, ba = self.bids.best(), self.asks.best()
            if bb is None or ba is None:
                raise Reject("no_two_sided_book")
            if price < bb or price > ba:
                raise Reject("hidden_outside_spread")
            cmp = 2 * price - (bb + ba)
            if cmp > 0:
                sign = -1
            elif cmp < 0:
                sign = 1
            elif self.last_trade_px is not None and price > self.last_trade_px:
                sign = -1
            elif self.last_trade_px is not None and price < self.last_trade_px:
                sign = 1
            else:
                sign = self.last_p_sign
            self.last_p_sign = sign
            self.last_trade_px = price
            self.t = t
            return [(t, 5, 0, size, price, sign)]
        raise Reject("bad_action")

    def _check_hidden_px(self, price):
        # Hidden (midpoint) executions may print at half-ticks; only positivity is required.
        if not isinstance(price, (int, np.integer)):
            raise Reject("bad_price")
        a = int(price) + self.p0
        if a <= 0 or a > MAX_PRICE:
            raise Reject("bad_price")
        return int(price)

    def _cancel(self, t, oid, o, size):
        gone = size == o[2]
        sd = self._side(o[0])
        if gone and len(sd.prices) == 1 and len(sd.queues[o[1]]) == 1 and not self.allow_empty_side:
            raise Reject("empty_side")
        self.t = t
        o[2] -= size
        sd.remove_size(o[1], oid, size, gone)
        if gone:
            del self.orders[oid]
        return [(t, 3 if gone else 2, oid, size, o[1], o[0])]
