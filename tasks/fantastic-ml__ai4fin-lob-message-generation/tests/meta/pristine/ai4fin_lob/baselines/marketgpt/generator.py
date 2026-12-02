"""MarketGPT (Wheeler & Varner, arXiv 2411.16585) as a generator arm.

Port of aaron-wheeler/MarketGPT @ 070c3ad (MIT). The upstream checkout is imported read-only from
$LOB_UPSTREAM/marketgpt:
  * model      equities/fast_model.py   Transformer / ModelArgs / relevant_mask (imported; training
               runs the upstream module unchanged)
  * tokens     equities/data_processing/itch_encoding.py  Vocab / encode / decode (imported; the
               per-message encode_msg/decode_msg are vectorised here and checked bit-exact)
  * data       equities/data_processing/itch_encoding.py:379-618 Message_Tokenizer.preproc (ported to
               numpy over LOBSTER rows, checked bit-exact against the upstream pandas code)
  * objective  equities/fast_train.py   get_batch / get_lr / training loop (ported; the file is a
               script with module-level side effects and cannot be imported)
  * sampler    notebooks/simulate.ipynb cells 2, 16, 17, 19, 20 + fast_model.Transformer.generate
               (same math; decode re-implemented as an optimised KV-cache loop, see PROVENANCE.md)
Every deviation is listed in PROVENANCE.md next to this file.

One MarketGPT message = 24 tokens (ticker, type, side, price vs mid, sizes, delta-t, time of day,
and the referenced order's price/size/time). LOBSTER rows <-> MarketGPT messages:
  * type 1                          -> A (1)  add
  * type 3 immediately followed by a type 1 at the same t on the same side (ITCH U) -> R (5)
  * type 4                          -> E (2)  execution of the named order
  * type 2 / type 3                 -> D (4)  partial / full cancel
  * type 5/6/7                      -> dropped (upstream keeps A, E, C, D, R only)
Generation maps back as notebooks/simulate.ipynb process_message does: A -> Action.limit,
E -> Action.market (opposite side), D -> find_matching_order then Action.delete / Action.cancel,
R -> find_matching_order then Action.delete + Action.limit, C -> find_matching_order then
Action.market.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time

import numpy as np

PROCESSES_PER_GPU = 2           # sampling processes the harness runs per GPU (lobkit.api)
_DEBUG = os.environ.get("MGPT_DEBUG") == "1"
# D14: training clips relative prices to +-999 cents (itch_encoding.py:436, 489-493), so a decoded
# -999 on the bid side / +999 on the ask side means "at least 999 cents away". Matching a cancel /
# replace / C reference there searches the levels at least that far out (upstream's sampler reads
# the clipped value as an exact price and can never match a deep order).
CENSORED_MATCH = os.environ.get("MGPT_CENSORED_MATCH", "1") == "1"
# D15 (option, off by default): when the referenced level is empty, match at the nearest occupied
# level on that side instead of re-running the timestep (upstream re-runs; see PROVENANCE).
NEAREST_MATCH = os.environ.get("MGPT_NEAREST_MATCH", "1") == "1"
# D16: the stream's ticker is conditioned on even when top-p would exclude it at token 0
# (upstream re-runs until the ticker is right and stops after 100 consecutive errors).
TICKER_CONDITION = os.environ.get("MGPT_TICKER_CONDITION", "1") == "1"
# sampler v4 (event-locked cuts: few streams, many processes per GPU): history from rows only
FAST_HISTORY = os.environ.get("MGPT_FAST_HISTORY", "1") == "1"
ATTN_SKIP_IDLE = os.environ.get("MGPT_ATTN_SKIP_IDLE", "1") == "1"   # idle slots skip the KV read
KEEP_KV = os.environ.get("MGPT_KEEP_KV", "1") == "1"   # a stream keeps its KV slot across calls
ROWS_PER_CALL = os.environ.get("MGPT_ROWS_PER_CALL", "1") == "1"   # blocks end at max_rows rows
GRAPH_SAMPLER = os.environ.get("MGPT_GRAPH_SAMPLER", "1") == "1"   # sampler / state machine as CUDA graphs
FUSED_STEP = os.environ.get("MGPT_FUSED_STEP", "1") == "1"   # fused Triton decode-step kernels
NS = 1_000_000_000
ASK_DUMMY = 9999999999
BID_DUMMY = -9999999999
NA = -9999                      # itch_encoding.NA_VAL
SPECIAL = (-10000, -20000, -9999)  # MASK_VAL, SINK_VAL, NA_VAL (itch_encoding.py:14-16)

# ---- constants diffed against upstream (PROVENANCE.md) ----------------------------------------
# model_args stored in the released checkpoint ckpt_finetune_AAPL_v3.pt (HF aaronwheeler/MarketGPT-100m)
MODEL_ARGS = dict(dim=768, n_layers=12, n_heads=12, n_kv_heads=12, vocab_size=12160, multiple_of=32,
                  max_seq_len=10368, dropout=0.1)
# the 'config' dict stored in the same checkpoint (= equities/fast_train.py:48-100 as released)
TRAIN_CFG = dict(msg_seq_len=432, batch_size=1, gradient_accumulation_steps=40, learning_rate=1e-3,
                 weight_decay=1e-5, beta1=0.9, beta2=0.98, grad_clip=1.0, decay_lr=True,
                 warmup_iters=50, min_lr=6e-5, dtype="bfloat16", use_sink=True, compile=False)
# notebooks/simulate.ipynb cell 2 (temperature, top_k, top_p, use_sink) and cell 19 (new_block_size)
TEMPERATURE = 1.02
TOP_P = 0.98
NEW_BLOCK_SIZE = 10344          # 431 messages incl. the one being generated (cell 19)
TOK = 24                        # tokens per message (encoded_tok_len, cell 14)
WINDOW_MSGS = (NEW_BLOCK_SIZE - TOK) // TOK   # 430 complete messages before the one generated
MAX_ROLLING_ERRORS = 100        # cell 20: "Too many errors in a row"
MAX_DELTA_T_S = 10              # cell 20: abs(msg[8]) > 10 -> time error
SESSION = (34200 * NS, 57600 * NS)   # itch_multi_preproc --remove_premarket --remove_aftermarket
SIZE_CLIP = 9999                # itch_encoding.py:405-408
PRICE_CLIP = 999                # itch_encoding.py:436
# deviations (PROVENANCE.md D-list)
UNK_TICKER = 99                 # D4: last ticker id of the 1..99 vocabulary, for unseen tokens
P_UNK = 0.05                    # D4: per-window probability of training with the UNK ticker
MAX_CUT_TRIES = 50              # D8: first message after the cut must not predate the cut
CALL_SECONDS = float(os.environ.get("MGPT_CALL_SECONDS", "60"))  # D10: wall budget per propose
RING = 10383                    # KV ring slots (>= 431*24 + 23); +1 sink slot = 10384 = 16*649
POS_TABLE = 1 << 17             # RoPE table length (positions restart at every prefill)
OCC_OFF = 1999                  # D13: occupancy table spans +-1999 cents around the mid
OCC_W = 2 * OCC_OFF + 1
ROW_CAP_OVERSUB = 256           # D10: rows per block per call when streams outnumber KV slots


# ================================================================ upstream
def _upstream():
    root = os.environ.get("LOB_UPSTREAM")
    if not root:
        raise RuntimeError("LOB_UPSTREAM is not set (read-only checkout root containing marketgpt/)")
    p = os.path.join(root, "marketgpt")
    if p not in sys.path:
        sys.path.insert(0, p)
    from equities import fast_model  # noqa
    from equities.data_processing import itch_encoding  # noqa
    return fast_model, itch_encoding


_VOCAB = None


def _enc():
    global _VOCAB
    if _VOCAB is None:
        _, ie = _upstream()
        _VOCAB = ie.Vocab()
    return _VOCAB.ENCODING


# ================================================================ tokens (vectorised itch_encoding)
_LUT = {}


def _lut(field, kind):
    """itch_encoding.encode/decode evaluated once on a field's whole domain, then used as a table
    (identical results; numpy 1.26's searchsorted is pathologically slow on long inputs with many
    repeated values, which made preprocessing take minutes per ticker-day)."""
    key = (field, kind)
    if key not in _LUT:
        _, ie = _upstream()
        ks, vs = _enc()[field]
        if kind == "enc":
            lo, hi = int(min(ks.min(), -20000)), int(ks.max())
            dom = np.arange(lo, hi + 1, dtype=np.int64)
            _LUT[key] = (lo, hi, np.asarray(ie.encode(dom, ks, vs), dtype=np.int64))
        else:
            dom = np.arange(int(vs.max()) + 1, dtype=np.int64)   # tokens above vs.max() raise upstream
            _LUT[key] = (0, len(dom) - 1, np.asarray(ie.decode(dom, ks, vs), dtype=np.int64))
    return _LUT[key]


def _encode(x, field):
    lo, hi, t = _lut(field, "enc")
    x = np.asarray(x, dtype=np.int64)
    if x.size and (x.min() < lo or x.max() > hi):
        raise ValueError(f"value outside the {field} vocabulary")
    return t[x - lo]


def _decode(x, field):
    lo, hi, t = _lut(field, "dec")
    x = np.asarray(x, dtype=np.int64)
    if x.size and (x.min() < lo or x.max() > hi):
        raise IndexError(f"token outside the {field} vocabulary")
    return t[x]


def _is_special(x):
    return np.isin(x, SPECIAL)


def encode_msgs(m: np.ndarray) -> np.ndarray:
    """Vectorised itch_encoding.encode_msgs (18-field proc messages -> [n, 24] tokens)."""
    m = np.asarray(m, dtype=np.int64)
    n = len(m)
    out = np.empty((n, TOK), dtype=np.int64)

    def signed3(x):  # split_field(x, 1, 3, True)
        sp = _is_special(x)
        sg = np.sign(x)
        sg = np.where(sg == 0, -1, sg)
        dg = np.abs(x) % 1000
        return _encode(np.where(sp, x, sg), "sign"), _encode(np.where(sp, x, dg), "price")

    def split(x, k):  # split_field(x, k, 3, False)
        sp = _is_special(x)
        cols = [np.where(sp, x, (np.abs(x) // (1000 ** e)) % 1000) for e in range(k - 1, -1, -1)]
        return np.stack(cols, 1)

    out[:, 0] = _encode(m[:, 0], "ticker")
    out[:, 1] = _encode(m[:, 2], "type")
    out[:, 2] = _encode(m[:, 3], "side")
    out[:, 3], out[:, 4] = signed3(m[:, 5])
    out[:, 5] = _encode(m[:, 6], "size")
    out[:, 6] = _encode(m[:, 7], "size")
    tc = np.concatenate([m[:, 8:9], split(m[:, 9], 3), split(m[:, 10], 2), split(m[:, 11], 3)], 1)
    out[:, 7:16] = _encode(tc, "time")
    out[:, 16], out[:, 17] = signed3(m[:, 13])
    out[:, 18] = _encode(m[:, 14], "size")
    out[:, 19:24] = _encode(np.concatenate([split(m[:, 15], 2), split(m[:, 16], 3)], 1), "time")
    return out


def decode_msgs(t: np.ndarray) -> np.ndarray:
    """Vectorised itch_encoding.decode_msg over rows of [n, 24] tokens -> [n, 18]."""
    t = np.asarray(t, dtype=np.int64)
    n = len(t)
    dec = lambda f, x: _decode(x, f)  # noqa: E731

    def comb(x, sign=None):  # combine_field(x, 3, sign)
        sp = _is_special(x).any(1)
        if sign is None:
            sign = np.ones(len(x), dtype=np.int64)
        else:
            sp |= _is_special(sign)
        k = x.shape[1]
        v = sign * np.sum(x * (1000 ** np.arange(k - 1, -1, -1)), axis=1)
        return np.where(sp, NA, v)

    out = np.full((n, 18), NA, dtype=np.int64)
    out[:, 0] = dec("ticker", t[:, 0])
    out[:, 2] = dec("type", t[:, 1])
    out[:, 3] = dec("side", t[:, 2])
    out[:, 5] = comb(dec("price", t[:, 4])[:, None], dec("sign", t[:, 3]))
    out[:, 6] = dec("size", t[:, 5])
    out[:, 7] = dec("size", t[:, 6])
    tm = dec("time", t[:, 7:16])
    out[:, 8] = tm[:, 0]
    out[:, 9] = comb(tm[:, 1:4])
    out[:, 10] = comb(tm[:, 4:6])
    out[:, 11] = comb(tm[:, 6:9])
    out[:, 13] = comb(dec("price", t[:, 17])[:, None], dec("sign", t[:, 16]))
    out[:, 14] = dec("size", t[:, 18])
    tr = dec("time", t[:, 19:24])
    out[:, 15] = comb(tr[:, 0:2])
    out[:, 16] = comb(tr[:, 2:5])
    return out


# ================================================================ rows -> MarketGPT messages
def convert_rows(rows, ask_after, bid_after, t_off, ticker_id):
    """LOBSTER rows of one ticker-day (from 04:00) -> upstream 'proc' messages [m, 18].

    Port of Message_Tokenizer.preproc + _add_orig_msg_features (itch_encoding.py:379-558) applied
    to a martinobdl message file (itch_multi_preproc.py --remove_premarket --remove_aftermarket).
    ask_after/bid_after: best ask/bid after every row (LOBSTER books). Times are rows[:,0] + t_off
    (ns after midnight). Returns (msgs, last_time_abs).
    """
    rows = np.asarray(rows, dtype=np.int64)
    n = len(rows)
    empty = np.zeros((0, 18), dtype=np.int64)
    if n == 0:
        return empty, None
    t = rows[:, 0] + int(t_off)
    typ, oid, sz, px, dr = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
    # book before each row (p_ref uses the book of the previous message, itch_encoding.py:434)
    ask_b = np.empty(n, np.int64)
    bid_b = np.empty(n, np.int64)
    ask_b[0], bid_b[0] = ASK_DUMMY, BID_DUMMY
    ask_b[1:] = np.asarray(ask_after[:-1], dtype=np.int64)
    bid_b[1:] = np.asarray(bid_after[:-1], dtype=np.int64)
    two = (ask_b != ASK_DUMMY) & (bid_b != BID_DUMMY)
    mid_c = (ask_b + bid_b) // 200   # floor(mid in cents), tick_size = 1 cent
    # remaining size after every type 1-4 row (martinobdl 'size' column of E/D messages)
    sel = (typ >= 1) & (typ <= 4)
    idx = np.nonzero(sel)[0]
    rem = np.zeros(n, np.int64)
    if len(idx):
        d = np.where(typ[idx] == 1, sz[idx], -sz[idx])
        o = np.argsort(oid[idx], kind="stable")
        ids_s = oid[idx][o]
        c = np.cumsum(d[o])
        st = np.r_[True, ids_s[1:] != ids_s[:-1]]
        base = (c - d[o])[st]
        g = np.cumsum(st) - 1
        rem[idx[o]] = c - base[g]
    rem[typ == 3] = 0
    rem = np.maximum(rem, 0)
    kept = sel & (t >= SESSION[0]) & (t <= SESSION[1])
    K = np.nonzero(kept)[0]
    if len(K) < 2:
        return empty, None
    tk = typ[K]
    pair = np.zeros(len(K), bool)
    pair[:-1] = (tk[:-1] == 3) & (tk[1:] == 1) & (t[K[:-1]] == t[K[1:]]) & (dr[K[:-1]] == dr[K[1:]])
    second = np.zeros(len(K), bool)
    second[1:] = pair[:-1]
    prim = K[~second]                       # row carrying p_ref and time
    isR = pair[~second]
    frow = prim.copy()                      # row carrying the message fields
    frow[isR] = K[np.nonzero(pair)[0] + 1]
    m = len(prim)
    out = np.full((m, 18), NA, dtype=np.int64)
    ft = typ[frow]
    code = np.select([ft == 1, ft == 4, (ft == 2) | (ft == 3)], [1, 2, 4], 0)
    code[isR] = 5
    out[:, 0] = ticker_id
    out[:, 1] = oid[frow]
    out[:, 2] = code
    out[:, 3] = np.where(dr[frow] == 1, 0, 1)            # martinobdl side: 0 buy, 1 sell
    pc = px[frow] // 100                                 # cents
    out[:, 4] = pc                                       # price_abs (anchor-relative cents)
    prel = np.clip(pc - mid_c[prim], -PRICE_CLIP, PRICE_CLIP)
    out[:, 5] = np.where(two[prim], prel, PRICE_CLIP)    # NaN p_ref -> fillna(999)
    out[:, 6] = np.minimum(sz[frow], SIZE_CLIP)
    ed = (code == 2) | (code == 4)
    out[:, 7] = np.where(ed, np.minimum(rem[prim], SIZE_CLIP), NA)
    tt = t[prim]
    dt = np.diff(tt, prepend=tt[0])
    out[:, 8] = np.minimum(dt // NS, 999)                # D2: a gap > 999 s cannot be tokenised
    out[:, 9] = dt % NS
    out[:, 10] = tt // NS
    out[:, 11] = tt % NS
    out[isR, 12] = oid[prim[isR]]                        # old_id
    last_t = int(tt[-1])
    out = out[1:]                                        # m = m.iloc[1:] (itch_encoding.py:437)
    # reference fields from the A (and R-as-A) messages of the same file
    a = (out[:, 2] == 1) | (out[:, 2] == 5)
    keys = out[a, 1]
    if len(keys):
        uk, first = np.unique(keys, return_index=True)
        av = out[a][first]
        import pandas as pd
        ix = pd.Index(uk)

        def look(q):   # exact-match lookup (hash index; see _lut on numpy's searchsorted)
            j = ix.get_indexer(q)
            hit = j >= 0
            return hit, av[np.maximum(j, 0)]
        ed = (out[:, 2] == 2) | (out[:, 2] == 4)
        hit, v = look(out[:, 1])
        h = ed & hit
        out[h, 13] = v[h, 5]
        out[h, 14] = v[h, 6]
        out[h, 15] = v[h, 10]
        out[h, 16] = v[h, 11]
        r = out[:, 2] == 5
        hit, v = look(out[:, 12])
        h = r & hit
        out[h, 13] = v[h, 4] - out[h, 4]
        out[h, 14] = v[h, 6]
        out[h, 15] = v[h, 10]
        out[h, 16] = v[h, 11]
    return out, last_t


def bbo_after(rows, q):
    """Best ask / bid after rows[q] (q sorted ascending; q < 0 -> before any row: empty book).

    The book rows2books (lobkit) rebuilds from the session's first row: type 1 adds at the order's
    price and side, types 2-4 reduce the named order's level (at the price and side it was added
    with), types 5+ leave the book unchanged. Level depths are cumulative sums, so the book after
    any row is a prefix sum per level; it is swept once over the query rows. A reduction of an
    order that was never added changes nothing (rows2books counts it as inconsistent)."""
    rows = np.asarray(rows, dtype=np.int64)
    q = np.asarray(q, dtype=np.int64)
    ask = np.full(len(q), ASK_DUMMY, dtype=np.int64)
    bid = np.full(len(q), BID_DUMMY, dtype=np.int64)
    if not len(rows) or not len(q):
        return ask, bid
    typ, oid = rows[:, 1], rows[:, 2]
    add = typ == 1
    red = (typ >= 2) & (typ <= 4)
    nid = int(max(oid[add].max() if add.any() else 0, oid[red].max() if red.any() else 0)) + 1
    lv_key = np.where(rows[add, 5] > 0, 1, 0) * (1 << 50) + (rows[add, 4] + (1 << 48))
    import pandas as pd
    inv, uk = pd.factorize(lv_key, sort=True)              # hash codes (np.unique sorts all rows)
    inv = np.asarray(inv, dtype=np.int64)
    uk = np.asarray(uk, dtype=np.int64)
    ord_lv = np.full(nid, -1, dtype=np.int64)
    ord_lv[oid[add]] = inv                                 # ids are unique per add (remapped)
    lv = np.full(len(rows), -1, dtype=np.int64)
    lv[add] = inv
    lv[red] = ord_lv[oid[red]]
    dl = np.where(add, rows[:, 3], -rows[:, 3]).astype(np.float64)
    use = lv >= 0
    is_bid = (uk >> 50) == 1
    px = (uk & ((1 << 50) - 1)) - (1 << 48)
    a_ix = np.flatnonzero(~is_bid)                         # ascending price
    b_ix = np.flatnonzero(is_bid)[::-1]                    # descending price
    a_px, b_px = px[a_ix], px[b_ix]
    depth = np.zeros(len(uk), dtype=np.float64)
    done = 0
    for k, r in enumerate(q):
        if r < 0:
            continue
        r = int(r) + 1
        if r > done:
            sl = slice(done, r)
            u = use[sl]
            depth += np.bincount(lv[sl][u], weights=dl[sl][u], minlength=len(uk))
            done = r
        pa = np.flatnonzero(depth[a_ix] > 0.5)
        pb = np.flatnonzero(depth[b_ix] > 0.5)
        if len(pa):
            ask[k] = a_px[pa[0]]
        if len(pb):
            bid[k] = b_px[pb[0]]
    return ask, bid


def convert_window(rows, t_off, ticker_id, n_last):
    """convert_rows(rows, books...)[0][-n_last:] and the last message time, with the books read
    only where they are used (rows from the session's first row; see bbo_after). Also returns the
    best (ask, bid) after the last row, which the caller checks against the context's book.

    The fields of a message need the book only for price_ref (field 5, the book before the
    message's first row), and an E/D's reference fields copy the price_ref of the order's first
    A (or R) message; every other field is a function of the rows alone."""
    rows = np.asarray(rows, dtype=np.int64)
    n = len(rows)
    empty = np.zeros((0, 18), dtype=np.int64)
    if n == 0:
        return empty, None, (ASK_DUMMY, BID_DUMMY)
    t = rows[:, 0] + int(t_off)
    typ, oid, sz, px, dr = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
    sel = (typ >= 1) & (typ <= 4)
    kept = sel & (t >= SESSION[0]) & (t <= SESSION[1])
    K = np.nonzero(kept)[0]
    if len(K) < 2:
        a, b = bbo_after(rows, [n - 1])
        return empty, None, (int(a[0]), int(b[0]))
    tk = typ[K]
    pair = np.zeros(len(K), bool)
    pair[:-1] = (tk[:-1] == 3) & (tk[1:] == 1) & (t[K[:-1]] == t[K[1:]]) & (dr[K[:-1]] == dr[K[1:]])
    second = np.zeros(len(K), bool)
    second[1:] = pair[:-1]
    prim = K[~second]
    isR = pair[~second]
    frow = prim.copy()
    frow[isR] = K[np.nonzero(pair)[0] + 1]
    m = len(prim)
    ft = typ[frow]
    code = np.select([ft == 1, ft == 4, (ft == 2) | (ft == 3)], [1, 2, 4], 0)
    code[isR] = 5
    tt = t[prim]
    dt = np.diff(tt, prepend=tt[0])
    last_t = int(tt[-1])
    # messages 1..m-1 survive (m.iloc[1:]); the window is the last n_last of them
    w0 = max(1, m - int(n_last))
    W = np.arange(w0, m)
    out = np.full((len(W), 18), NA, dtype=np.int64)
    pw, fw = prim[W], frow[W]
    out[:, 0] = ticker_id
    out[:, 1] = oid[fw]
    out[:, 2] = code[W]
    out[:, 3] = np.where(dr[fw] == 1, 0, 1)
    out[:, 4] = px[fw] // 100
    out[:, 6] = np.minimum(sz[fw], SIZE_CLIP)
    ed = (code[W] == 2) | (code[W] == 4)
    out[:, 8] = np.minimum(dt[W] // NS, 999)
    out[:, 9] = dt[W] % NS
    out[:, 10] = tt[W] // NS
    out[:, 11] = tt[W] % NS
    rW = isR[W]
    out[rW, 12] = oid[pw[rW]]
    # remaining size after the message's first row, for the orders of the window's E/D messages
    if ed.any():
        ids = np.unique(oid[pw[ed]])
        mine = sel & np.isin(oid, ids)
        idx = np.nonzero(mine)[0]
        d = np.where(typ[idx] == 1, sz[idx], -sz[idx])
        o = np.argsort(oid[idx], kind="stable")
        ids_s = oid[idx][o]
        c = np.cumsum(d[o])
        st = np.r_[True, ids_s[1:] != ids_s[:-1]]
        base = (c - d[o])[st]
        g = np.cumsum(st) - 1
        rem = np.zeros(n, np.int64)
        rem[idx[o]] = c - base[g]
        rem[typ == 3] = 0
        rem = np.maximum(rem, 0)
        out[ed, 7] = np.minimum(rem[pw[ed]], SIZE_CLIP)
    # reference fields: the first A / R(-as-A) message (over all messages 1..m-1) of the id
    allm = np.arange(1, m)
    a_all = allm[(code[1:] == 1) | (code[1:] == 5)]
    keys_all = oid[frow[a_all]]
    rr = out[:, 2] == 5
    need = np.unique(np.concatenate([out[ed, 1], out[rr, 12]]))
    first_msg = np.zeros(0, dtype=np.int64)
    look_k = np.zeros(0, dtype=np.int64)
    if len(need) and len(a_all):
        hitm = np.isin(keys_all, need)
        ka, ma = keys_all[hitm], a_all[hitm]
        look_k, fi = np.unique(ka, return_index=True)
        first_msg = ma[fi]
    # books: before the first row of every window message and of every referenced first A/R
    qmsg = np.unique(np.concatenate([W, first_msg]))
    qrow = prim[qmsg] - 1
    ask_b, bid_b = bbo_after(rows, np.r_[qrow, n - 1])
    end = (int(ask_b[-1]), int(bid_b[-1]))
    ask_b, bid_b = ask_b[:-1], bid_b[:-1]
    two = (ask_b != ASK_DUMMY) & (bid_b != BID_DUMMY)
    mid_c = (ask_b + bid_b) // 200
    pref_all = np.where(two, np.clip(px[frow[qmsg]] // 100 - mid_c, -PRICE_CLIP, PRICE_CLIP), PRICE_CLIP)
    pos = np.searchsorted(qmsg, W)
    out[:, 5] = pref_all[pos]
    if len(look_k):
        fm_pref = pref_all[np.searchsorted(qmsg, first_msg)]
        fm_px = px[frow[first_msg]] // 100
        fm_sz = np.minimum(sz[frow[first_msg]], SIZE_CLIP)
        fm_t = tt[first_msg]

        def look(qk):
            j = np.searchsorted(look_k, qk)
            j = np.minimum(j, len(look_k) - 1)
            return look_k[j] == qk, j
        hit, j = look(out[:, 1])
        h = ed & hit
        out[h, 13] = fm_pref[j[h]]
        out[h, 14] = fm_sz[j[h]]
        out[h, 15] = fm_t[j[h]] // NS
        out[h, 16] = fm_t[j[h]] % NS
        hit, j = look(out[:, 12])
        h = rr & hit
        out[h, 13] = fm_px[j[h]] - out[h, 4]
        out[h, 14] = fm_sz[j[h]]
        out[h, 15] = fm_t[j[h]] // NS
        out[h, 16] = fm_t[j[h]] % NS
    return out, last_t, end


# ================================================================ fit: preprocessing
_TV = None


def _prep_one(job):
    d, tok, tid, out_path = job
    if os.path.exists(out_path):
        return out_path, int(np.load(out_path, mmap_mode="r").shape[0]), tid
    rows = np.ascontiguousarray(_TV.rows(d, tok))
    for attempt in range(5):
        try:
            b = _TV.books(d, tok)
            ask, bid = np.array(b[:, 0]), np.array(b[:, 2])
            break
        except (FileNotFoundError, ValueError, OSError):
            time.sleep(1 + attempt)
    else:
        raise RuntimeError(f"books unavailable for {d}/{tok}")
    msgs, _ = convert_rows(rows, ask, bid, 0, tid)
    toks = encode_msgs(msgs).astype(np.uint16)
    tmp = out_path + f".{os.getpid()}.tmp.npy"
    np.save(tmp, toks)
    os.replace(tmp, out_path)
    return out_path, len(toks), tid


def _preprocess(train, tmap, out_dir, workers):
    global _TV
    import multiprocessing as mp
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for d, _era in train.days():
        for tok in train.tickers(d):
            jobs.append((d, tok, tmap.get(tok, UNK_TICKER), os.path.join(out_dir, f"{d}_{tok}.npy")))
    _TV = train
    # big ticker-days first, dealt round-robin to forked workers (the generator module is loaded
    # from a file path, so multiprocessing.Pool cannot pickle its functions)
    jobs.sort(key=lambda j: -int(train.meta(j[0], j[1]).get("n_rows", 0)))
    if workers <= 1:
        for j in jobs:
            _prep_one(j)
    else:
        ctx = mp.get_context("fork")
        procs = [ctx.Process(target=_prep_many, args=(jobs[w::workers],)) for w in range(workers)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        bad = [p.exitcode for p in procs if p.exitcode != 0]
        if bad:
            raise RuntimeError(f"preprocessing workers failed: {bad}")
    res = [(j[3], int(np.load(j[3], mmap_mode="r").shape[0]), j[2]) for j in jobs]
    return [(p, n, tid) for p, n, tid in res if n > TRAIN_CFG["msg_seq_len"]]


def _prep_many(jobs):
    for j in jobs:
        _prep_one(j)


# ================================================================ fit: training worker (DDP)
def _get_lr(it, max_iters):
    """equities/fast_train.py:342-353 (lr_decay_iters = max_iters, min_lr = 6e-5)."""
    lr, wu, mn = TRAIN_CFG["learning_rate"], TRAIN_CFG["warmup_iters"], TRAIN_CFG["min_lr"]
    if it < wu:
        return lr * it / wu
    if it > max_iters:
        return mn
    ratio = (it - wu) / max(1, (max_iters - wu))
    ratio = min(max(ratio, 0.0), 1.0)
    return mn + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (lr - mn)


def _train_worker(rank, world, cfg):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl", store=dist.FileStore(cfg["store"], world), rank=rank,
                                world_size=world)
    fm, ie = _upstream()
    seed = int(cfg["seed"])
    torch.manual_seed(seed + rank)                       # fast_train.py:142
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = fm.Transformer(fm.ModelArgs(**MODEL_ARGS))
    for lyr in model.layers:   # causal-mask buffers only serve the manual (non-flash) path
        del lyr.attention.mask
    model.cuda()
    opt = model.configure_optimizers(TRAIN_CFG["weight_decay"], TRAIN_CFG["learning_rate"],
                                     (TRAIN_CFG["beta1"], TRAIN_CFG["beta2"]), "cuda")
    net = DDP(model, device_ids=[rank]) if world > 1 else model
    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    data = [(np.load(p, mmap_mode="r"), tid) for p, _n, tid in cfg["files"]]
    L = TRAIN_CFG["msg_seq_len"]
    E = _enc()
    unk_tok = int(ie.encode(np.array([UNK_TICKER]), *E["ticker"])[0])
    rng = random.Random(seed + rank)                     # D6 (upstream: Random(seed) on every rank)
    micro = int(cfg.get("micro", 1))
    accum_total = TRAIN_CFG["gradient_accumulation_steps"] * TRAIN_CFG["batch_size"]
    per_rank = max(1, round(accum_total / world))
    steps = max(1, per_rank // micro)

    def get_batch():                                     # fast_train.py:187-224
        arr, _tid = rng.choice(data)
        ix = torch.randint(len(arr) - L, (micro,))
        x = torch.stack([torch.from_numpy(arr[i:i + L].astype(np.int64).reshape(-1)) for i in ix.tolist()])
        for r in range(micro):                           # D4: UNK ticker dropout
            if rng.random() < P_UNK:
                x[r, 0::TOK] = unk_tok
        x = torch.cat([torch.ones((micro, 1), dtype=torch.long), x], dim=1)   # sink token
        y = x[:, 1:].contiguous()
        x = x[:, :-1].contiguous()
        return (x.pin_memory().cuda(non_blocking=True), y.pin_memory().cuda(non_blocking=True))

    deadline = float(cfg["deadline_unix"])
    margin = float(cfg.get("margin_s", 90.0))
    ckpt_every = float(cfg.get("ckpt_every_s", 900.0))
    out = cfg["ckpt_dir"]
    meta = cfg["meta"]

    def save(it, loss):
        if rank != 0:
            return
        sd = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
        obj = dict(model=sd, model_args=MODEL_ARGS, iter_num=it, config=TRAIN_CFG, meta=meta,
                   loss=float(loss))
        tmp = os.path.join(out, "ckpt.pt.tmp")
        torch.save(obj, tmp)
        os.replace(tmp, os.path.join(out, "ckpt.pt"))
        print(f"[mgpt] saved ckpt iter {it} loss {loss:.4f}", flush=True)

    X, Y = get_batch()
    it, max_iters = 0, None
    t_ck = time.time()
    t_hist = []
    lossf = float("nan")
    while True:
        t_it = time.time()
        lr = _get_lr(it, max_iters if max_iters is not None else 10 ** 9)
        for gp in opt.param_groups:
            gp["lr"] = lr
        for ms in range(steps):
            if world > 1:
                net.require_backward_grad_sync = ms == steps - 1
            with ctx:
                net(X, Y)
                loss = model.last_loss / steps
            X, Y = get_batch()
            loss.backward()
        if TRAIN_CFG["grad_clip"] != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        lossf = loss.item() * steps
        it += 1
        now = time.time()
        t_hist.append(now - t_it)
        if rank == 0 and (it % 10 == 0 or it < 5):
            print(f"[mgpt] it {it} loss {lossf:.4f} lr {lr:.2e} dt {now - t_it:.2f}s"
                  f" max_iters {max_iters}", flush=True)
        if max_iters is None and it >= 6:
            dt = float(np.median(t_hist[2:]))
            mi = it + int(max(0.0, deadline - now - margin) / dt)
            if world > 1:
                tt = torch.tensor([mi], device="cuda")
                dist.all_reduce(tt, op=dist.ReduceOp.MIN)
                mi = int(tt.item())
            max_iters = max(mi, it + 1)
            if rank == 0:
                print(f"[mgpt] s/iter {dt:.2f} -> max_iters {max_iters}", flush=True)
        stop = (max_iters is not None and it >= max_iters) or (now > deadline - margin)
        if world > 1:
            fl = torch.tensor([1 if stop else 0], device="cuda")
            dist.all_reduce(fl, op=dist.ReduceOp.MAX)
            stop = bool(fl.item())
        if stop:
            break
        if now - t_ck > ckpt_every:
            save(it, lossf)
            t_ck = time.time()
    save(it, lossf)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def _train_entry(rank, world, cfg_path, parent_pid):
    """Forked DDP worker: exits when the fit process dies (the trusted parent kills fit at the cap)."""
    import threading

    def watch():
        while True:
            if os.getppid() != parent_pid:
                os._exit(3)
            time.sleep(2.0)
    threading.Thread(target=watch, daemon=True).start()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    with open(cfg_path) as f:
        cfg = json.load(f)
    _train_worker(rank, world, cfg)


# ================================================================ sampling: decode attention kernel
# Split-sequence decode attention with the released manual path's rounding (D1): bf16 q.k^T (fp32
# accumulate, rounded to bf16), /sqrt(d), fp32 mask add and softmax, probabilities rounded to bf16,
# fp32 accumulate of probs @ v, output rounded to bf16. Two passes, so the softmax is normalised
# before the probabilities are rounded, as upstream does.
try:
    import tempfile as _tempfile
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(
        os.environ.get("LOB_CHILD_TMP") or _tempfile.gettempdir(), f"mgpt_triton_{os.getuid()}"))
    import triton
    import triton.language as tl
except Exception:  # no triton: the eager manual attention is used
    triton = None

if triton is not None:
    @triton.jit
    def _scores_kernel(Q, K, Valid, Act, Sc, Mx, Sm, S, H: tl.constexpr, NSPLIT: tl.constexpr,
                       CHUNK: tl.constexpr, BLOCK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
        bh = tl.program_id(0)
        sp = tl.program_id(1)
        b = bh // H
        d = tl.arange(0, D)
        q = tl.load(Q + bh * D + d).to(tl.float32)
        m = -float("inf")
        l = 0.0
        # slots that feed no token this step skip the cache read (their output is never used)
        nrun = tl.load(Act + b).to(tl.int32) * CHUNK
        for off in range(0, nrun, BLOCK):
            n = sp * CHUNK + off + tl.arange(0, BLOCK)
            inb = n < S
            k = tl.load(K + (bh * S + n)[:, None] * D + d[None, :], mask=inb[:, None], other=0.0).to(tl.float32)
            x = tl.sum(k * q[None, :], axis=1)
            x = x.to(tl.bfloat16).to(tl.float32) * SCALE
            vld = tl.load(Valid + b * S + n, mask=inb, other=0)
            x = tl.where((vld != 0) & inb, x, -float("inf"))
            tl.store(Sc + bh * S + n, x, mask=inb)
            m_new = tl.maximum(m, tl.max(x, 0))
            alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m - m_new))
            pp = tl.where(m_new == -float("inf"), 0.0, tl.exp(x - m_new))
            l = l * alpha + tl.sum(pp, 0)
            m = m_new
        tl.store(Mx + bh * NSPLIT + sp, m)
        tl.store(Sm + bh * NSPLIT + sp, l)

    @triton.jit
    def _pv_kernel(Sc, V, Act, Mg, Lg, Out, S, H: tl.constexpr, NSPLIT: tl.constexpr, CHUNK: tl.constexpr,
                   BLOCK: tl.constexpr, D: tl.constexpr):
        bh = tl.program_id(0)
        sp = tl.program_id(1)
        d = tl.arange(0, D)
        m = tl.load(Mg + bh)
        l = tl.load(Lg + bh)
        acc = tl.zeros([D], dtype=tl.float32)
        nrun = tl.load(Act + bh // H).to(tl.int32) * CHUNK
        for off in range(0, nrun, BLOCK):
            n = sp * CHUNK + off + tl.arange(0, BLOCK)
            inb = n < S
            x = tl.load(Sc + bh * S + n, mask=inb, other=-float("inf"))
            pp = (tl.exp(x - m) / l).to(tl.bfloat16).to(tl.float32)
            v = tl.load(V + (bh * S + n)[:, None] * D + d[None, :], mask=inb[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(pp[:, None] * v, axis=0)
        tl.store(Out + (bh * NSPLIT + sp) * D + d, acc)


if triton is not None:
    # ---- sampler v4: fused decode-step kernels (few streams per process, many processes per GPU)
    @triton.jit
    def _rmsres_kernel(Hs, Dl, W, Xn, DIM: tl.constexpr, BLK: tl.constexpr, EPS: tl.constexpr,
                       ADD: tl.constexpr):
        """h += delta (bf16 -> fp32, in place) then bf16 RMSNorm(h) * w (fp32 math)."""
        b = tl.program_id(0)
        c = tl.arange(0, BLK)
        mk = c < DIM
        h = tl.load(Hs + b * DIM + c, mask=mk, other=0.0)
        if ADD:
            h = h + tl.load(Dl + b * DIM + c, mask=mk, other=0.0).to(tl.float32)
            tl.store(Hs + b * DIM + c, h, mask=mk)
        ms = tl.sum(h * h, 0) / DIM
        w = tl.load(W + c, mask=mk, other=0.0)
        xn = (h * (1.0 / tl.sqrt(ms + EPS))) * w
        tl.store(Xn + b * DIM + c, xn.to(tl.bfloat16), mask=mk)

    @triton.jit
    def _rope_write_kernel(QKV, Pos, Feed, Cos, Sin, Qo, Kc, Vc, Valid, S, RING: tl.constexpr,
                           H: tl.constexpr, D: tl.constexpr, DIM: tl.constexpr):
        """RoPE on q, k (fp32 math, bf16 out, pairs (2i, 2i+1)); a fed slot writes k, v into its
        ring slot and marks it valid."""
        b = tl.program_id(0)
        hh = tl.program_id(1)
        i = tl.arange(0, D // 2)
        p = tl.load(Pos + b)
        cs = tl.load(Cos + p * (D // 2) + i)
        sn = tl.load(Sin + p * (D // 2) + i)
        base = b * 3 * DIM + hh * D
        qr = tl.load(QKV + base + 2 * i).to(tl.float32)
        qi = tl.load(QKV + base + 2 * i + 1).to(tl.float32)
        qo = (b * H + hh) * D
        tl.store(Qo + qo + 2 * i, (qr * cs - qi * sn).to(tl.bfloat16))
        tl.store(Qo + qo + 2 * i + 1, (qr * sn + qi * cs).to(tl.bfloat16))
        if tl.load(Feed + b) != 0:
            kr = tl.load(QKV + base + DIM + 2 * i).to(tl.float32)
            ki = tl.load(QKV + base + DIM + 2 * i + 1).to(tl.float32)
            slot = (p - 1) % RING + 1
            ko = ((b * H + hh) * S + slot) * D
            tl.store(Kc + ko + 2 * i, (kr * cs - ki * sn).to(tl.bfloat16))
            tl.store(Kc + ko + 2 * i + 1, (kr * sn + ki * cs).to(tl.bfloat16))
            dd = tl.arange(0, D)
            tl.store(Vc + ko + dd, tl.load(QKV + base + 2 * DIM + dd))
            if hh == 0:
                tl.store(Valid + b * S + slot, 1)

    @triton.jit
    def _attn1_kernel(Q, K, V, Valid, Act, Mo, Lo, Ao, S, H: tl.constexpr, NSPLIT: tl.constexpr,
                      CHUNK: tl.constexpr, BLOCK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
        """One-pass split-K decode attention (online softmax; K and V read once). Scores keep the
        bf16 rounding of the released q.k^T; probabilities stay fp32."""
        bh = tl.program_id(0)
        sp = tl.program_id(1)
        b = bh // H
        d = tl.arange(0, D)
        q = tl.load(Q + bh * D + d).to(tl.float32)
        m = -float("inf")
        l = 0.0
        acc = tl.zeros([D], dtype=tl.float32)
        nrun = tl.load(Act + b).to(tl.int32) * CHUNK
        for off in range(0, nrun, BLOCK):
            n = sp * CHUNK + off + tl.arange(0, BLOCK)
            inb = n < S
            k = tl.load(K + (bh * S + n)[:, None] * D + d[None, :], mask=inb[:, None], other=0.0).to(tl.float32)
            x = tl.sum(k * q[None, :], axis=1)
            x = x.to(tl.bfloat16).to(tl.float32) * SCALE
            vld = tl.load(Valid + b * S + n, mask=inb, other=0)
            x = tl.where((vld != 0) & inb, x, -float("inf"))
            m_new = tl.maximum(m, tl.max(x, 0))
            alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m - m_new))
            pp = tl.where(m_new == -float("inf"), 0.0, tl.exp(x - m_new))
            v = tl.load(V + (bh * S + n)[:, None] * D + d[None, :], mask=inb[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(pp[:, None] * v, axis=0)
            l = l * alpha + tl.sum(pp, 0)
            m = m_new
        tl.store(Mo + bh * NSPLIT + sp, m)
        tl.store(Lo + bh * NSPLIT + sp, l)
        tl.store(Ao + (bh * NSPLIT + sp) * D + d, acc)

    @triton.jit
    def _attn1_combine(Mo, Lo, Ao, O, NSPLIT: tl.constexpr, D: tl.constexpr):
        bh = tl.program_id(0)
        sp = tl.arange(0, NSPLIT)
        d = tl.arange(0, D)
        m = tl.load(Mo + bh * NSPLIT + sp)
        mg = tl.max(m, 0)
        w = tl.where(m == -float("inf"), 0.0, tl.exp(m - mg))
        l = tl.sum(w * tl.load(Lo + bh * NSPLIT + sp), 0)
        a = tl.load(Ao + (bh * NSPLIT + sp)[:, None] * D + d[None, :])
        o = tl.sum(w[:, None] * a, 0) / tl.where(l > 0, l, 1.0)
        tl.store(O + bh * D + d, o.to(tl.bfloat16))

    @triton.jit
    def _silu_mul_kernel(X, Y, HID: tl.constexpr, BLK: tl.constexpr):
        """silu(a) * b on the bf16 w1/w3 halves, rounded as torch rounds the two bf16 ops."""
        b = tl.program_id(0)
        c = tl.program_id(1) * BLK + tl.arange(0, BLK)
        mk = c < HID
        a = tl.load(X + b * 2 * HID + c, mask=mk, other=0.0).to(tl.float32)
        g = tl.load(X + b * 2 * HID + HID + c, mask=mk, other=0.0).to(tl.float32)
        s = (a / (1.0 + tl.exp(-a))).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + b * HID + c, (s * g).to(tl.bfloat16), mask=mk)


# ================================================================ sampling: optimised decoder
class _Decoder:
    """KV-cache decode of the upstream Transformer with its own weights (PROVENANCE.md D1).

    Same math as fast_model.Transformer.forward/generate under bf16 autocast: fp32 residual stream
    and RMSNorm, bf16 matmuls, RoPE in fp32 on the bf16 q/k. Differences are numeric only: the KV
    cache is bf16 with RoPE applied once at write (upstream keeps an fp32 cache of unrotated keys
    and rotates every cached key by its slot at every step), prefill attention is SDPA (flash; decode
    steps use the released manual attention), and the window is a ring buffer (upstream rolls the whole cache by 24 tokens per message, keeping the sink token
    in slot 0). Relative positions are identical: the sink key is re-rotated to sit immediately
    before the oldest kept token whenever the window advances, exactly where slot 0 sits in
    upstream after a roll.
    """

    def __init__(self, sd, nslots, device):
        import torch
        fm, ie = _upstream()
        self.t = torch
        self.dev = device
        self.H, self.D, self.dim = MODEL_ARGS["n_heads"], MODEL_ARGS["dim"] // MODEL_ARGS["n_heads"], MODEL_ARGS["dim"]
        self.L = MODEL_ARGS["n_layers"]
        self.V = MODEL_ARGS["vocab_size"]
        self.eps = 1e-5
        bf = torch.bfloat16
        g = lambda k: sd[k].to(device=device, dtype=torch.float32)  # noqa: E731
        self.emb = g("tok_embeddings.weight")
        self.wout = g("output.weight").to(bf)
        self.norm = g("norm.weight")
        self.layers = []
        for i in range(self.L):
            p = f"layers.{i}."
            self.layers.append(dict(
                an=g(p + "attention_norm.weight"), fn=g(p + "ffn_norm.weight"),
                wqkv=torch.cat([g(p + "attention.wq.weight"), g(p + "attention.wk.weight"),
                                g(p + "attention.wv.weight")], 0).to(bf),
                wo=g(p + "attention.wo.weight").to(bf),
                w13=torch.cat([g(p + "feed_forward.w1.weight"), g(p + "feed_forward.w3.weight")], 0).to(bf),
                w2=g(p + "feed_forward.w2.weight").to(bf)))
        cos, sin = fm.precompute_freqs_cis(self.D, POS_TABLE)    # upstream table (fp32)
        self.cos, self.sin = cos.to(device), sin.to(device)
        # relevant_mask per token position (fast_model.py:463-500)
        E = _enc()
        mk = torch.zeros(TOK, self.V, dtype=torch.bool)
        for j in range(TOK):
            lg = torch.zeros(1, self.V)
            lg = fm.Transformer.relevant_mask(None, j, lg, E, "cpu")
            mk[j] = torch.isfinite(lg[0])
        self.allowed = mk.to(device)
        self.S = RING + 1
        self.B = nslots
        self.kc = [torch.zeros(nslots, self.H, self.S, self.D, dtype=bf, device=device) for _ in range(self.L)]
        self.vc = [torch.zeros(nslots, self.H, self.S, self.D, dtype=bf, device=device) for _ in range(self.L)]
        self.valid = torch.zeros(nslots, self.S, dtype=torch.bool, device=device)
        self.valid[:, 0] = True
        self.pos = torch.zeros(nslots, dtype=torch.long, device=device)
        self.start = torch.ones(nslots, dtype=torch.long, device=device)
        self.saved = torch.zeros(nslots, self.V, dtype=bf, device=device)
        self.ar = torch.arange(nslots, device=device)
        self.har = torch.arange(self.H, device=device)
        # static step buffers (CUDA-graph replay, see capture())
        self.g_tok = torch.zeros(nslots, dtype=torch.long, device=device)
        self.g_feed = torch.zeros(nslots, dtype=torch.bool, device=device)
        self.g_out = torch.zeros(nslots, self.V, dtype=bf, device=device)
        self.ones_u8 = torch.ones(nslots, dtype=torch.uint8, device=device)
        self.prefill_batch = int(os.environ.get("MGPT_PREFILL_BATCH", "2"))
        self.graph = None
        self.tri = None
        if os.environ.get("MGPT_TRITON_ATTN", "1") == "1":
            try:
                if triton is None:
                    raise RuntimeError("triton not importable")
                k1, k2 = _scores_kernel, _pv_kernel
                self.ns = int(os.environ.get("MGPT_ATTN_NS", "8"))
                self.blk = int(os.environ.get("MGPT_ATTN_BLK", "256"))
                self.warps = int(os.environ.get("MGPT_ATTN_WARPS", "2"))
                self.chunk = triton.cdiv(triton.cdiv(self.S, self.ns), self.blk) * self.blk
                BH = nslots * self.H
                self.a_sc = torch.empty(BH, self.S, dtype=torch.float32, device=device)
                self.a_mx = torch.empty(BH, self.ns, dtype=torch.float32, device=device)
                self.a_sm = torch.empty(BH, self.ns, dtype=torch.float32, device=device)
                self.a_out = torch.empty(BH, self.ns, self.D, dtype=torch.float32, device=device)
                self.tri = (k1, k2)
            except Exception as ex:  # no triton: the eager manual attention below is used
                print(f"[mgpt] triton attention unavailable ({type(ex).__name__}: {ex})", flush=True)
        self.fused = False
        if self.tri is not None and FUSED_STEP and self.ns & (self.ns - 1) == 0:
            hid = self.layers[0]["w2"].shape[1]
            self.hid = hid
            self.cos_c, self.sin_c = self.cos.contiguous(), self.sin.contiguous()
            self.f_h = torch.zeros(nslots, self.dim, dtype=torch.float32, device=device)
            self.f_xn = torch.zeros(nslots, self.dim, dtype=bf, device=device)
            self.f_q = torch.zeros(nslots, self.H, self.D, dtype=bf, device=device)
            self.f_o = torch.zeros(nslots, self.dim, dtype=bf, device=device)
            self.f_g = torch.zeros(nslots, hid, dtype=bf, device=device)
            self.f_m = torch.zeros(nslots * self.H, self.ns, dtype=torch.float32, device=device)
            self.f_l = torch.zeros(nslots * self.H, self.ns, dtype=torch.float32, device=device)
            self.f_a = torch.zeros(nslots * self.H, self.ns, self.D, dtype=torch.float32, device=device)
            self.fused = True
            self.attn2 = os.environ.get("MGPT_ATTN_TWO_PASS", "1") == "1"
        # sink token K/V: the first token attends only to itself, so its K/V are constants
        with torch.inference_mode():
            ks, vs, _ = self._forward_seq(torch.ones(1, 1, dtype=torch.long, device=device))
        self.sink_k = [k[0, :, 0] for k in ks]   # [H, D] at position 0 (= unrotated)
        self.sink_v = [v[0, :, 0] for v in vs]

    # -- pieces -------------------------------------------------------------------------------
    def _rms(self, x, w):
        x = x.float()
        return (x * self.t.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)) * w

    def _rope(self, x, cos, sin):
        # x [..., H, D] bf16; cos/sin broadcastable to [..., 1, D/2]
        xr, xi = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
        return self.t.stack([xr * cos - xi * sin, xr * sin + xi * cos], -1).flatten(-2).to(x.dtype)

    def _slot(self, p):
        return (p - 1) % RING + 1

    def _forward_seq(self, x, write=None):
        """Causal forward over full sequences [nb, T] from position 0 (prefill, SDPA flash).
        Returns per-layer rotated K [nb,H,T,D], V, and bf16 logits of the last position. With
        `write` (slot indices) K/V go straight into those cache slots (positions 0..T-1)."""
        torch = self.t
        F = torch.nn.functional
        nb, T = x.shape
        h = self.emb[x]
        cos, sin = self.cos[:T][None, :, None, :], self.sin[:T][None, :, None, :]
        ks, vs = [], []
        for li, ly in enumerate(self.layers):
            xn = self._rms(h, ly["an"]).to(torch.bfloat16)
            q, k, v = F.linear(xn, ly["wqkv"]).view(nb, T, 3, self.H, self.D).unbind(2)
            q, k = self._rope(q, cos, sin), self._rope(k, cos, sin)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if write is None:
                ks.append(k)
                vs.append(v)
            else:
                self.kc[li][write, :, :T] = k
                self.vc[li][write, :, :T] = v
            h = h + F.linear(o.transpose(1, 2).reshape(nb, T, self.dim), ly["wo"]).float()
            xn = self._rms(h, ly["fn"]).to(torch.bfloat16)
            a, b = F.linear(xn, ly["w13"]).chunk(2, -1)
            h = h + F.linear(F.silu(a) * b, ly["w2"]).float()
        hl = self._rms(h[:, -1], self.norm).to(torch.bfloat16)
        return ks, vs, F.linear(hl, self.wout)

    # -- public -------------------------------------------------------------------------------
    def prefill(self, slots, seqs):
        """seqs: list of 1-D int arrays (sink + whole messages). Groups equal lengths."""
        torch = self.t
        groups = {}
        for s, q in zip(slots, seqs):
            groups.setdefault(len(q), []).append((s, q))
        with torch.inference_mode():
            for T, items in groups.items():
                for c0 in range(0, len(items), self.prefill_batch):
                    chunk = items[c0:c0 + self.prefill_batch]
                    sl = torch.tensor([s for s, _ in chunk], device=self.dev)
                    x = torch.tensor(np.stack([q for _, q in chunk]), dtype=torch.long, device=self.dev)
                    _, _, lg = self._forward_seq(x, write=sl)   # positions 0..T-1 -> slots 0..T-1
                    self.valid[sl] = False
                    self.valid[sl, :T] = True
                    self.pos[sl] = T
                    self.start[sl] = 1
                    self.saved[sl] = lg

    def evict(self, slots):
        """Drop the oldest message (24 tokens) of each slot and re-place the sink before the new
        oldest token (upstream KVCache.update(roll=True), fast_model.py:171-177)."""
        torch = self.t
        if not slots:
            return
        sl = torch.tensor(slots, device=self.dev)
        p = self.start[sl][:, None] + torch.arange(TOK, device=self.dev)[None]
        self.valid[sl[:, None], self._slot(p)] = False
        self.start[sl] += TOK
        ps = self.start[sl] - 1
        cos, sin = self.cos[ps][:, None, :], self.sin[ps][:, None, :]
        for li in range(self.L):
            k = self.sink_k[li][None].expand(len(slots), self.H, self.D)
            self.kc[li][sl, :, 0] = self._rope(k, cos, sin)
            self.vc[li][sl, :, 0] = self.sink_v[li][None].expand(len(slots), self.H, self.D)

    def evict_mask(self, m):
        """evict() for the slots where m (bool [B]) is set; static shapes, no host sync."""
        torch = self.t
        ar = self.ar
        p = self.start[:, None] + torch.arange(TOK, device=self.dev)[None]
        sl = self._slot(p)
        self.valid[ar[:, None], sl] = self.valid[ar[:, None], sl] & ~m[:, None]
        self.start += TOK * m.long()
        ps = self.start - 1
        cos, sin = self.cos[ps][:, None, :], self.sin[ps][:, None, :]
        m3 = m[:, None, None]
        for li in range(self.L):
            kr = self._rope(self.sink_k[li][None].expand(self.B, self.H, self.D), cos, sin)
            self.kc[li][:, :, 0] = torch.where(m3, kr, self.kc[li][:, :, 0])

    def rewind(self, slots, to_pos):
        torch = self.t
        if not slots:
            return
        sl = torch.tensor(slots, device=self.dev)
        tp = torch.tensor(to_pos, device=self.dev)
        p = tp[:, None] + torch.arange(TOK - 1, device=self.dev)[None]
        self.valid[sl[:, None], self._slot(p)] = False
        self.pos[sl] = tp

    def _step_fused(self):
        """_step_static with fused kernels (sampler v4): residual+RMSNorm, RoPE+cache write and a
        one-pass split-K attention, ~10 launches per layer instead of ~25. Same math up to fp32
        summation order, and attention probabilities kept in fp32 (the released decode rounds
        them to bf16 before P.V)."""
        torch = self.t
        F = torch.nn.functional
        B, H, D, dim = self.B, self.H, self.D, self.dim
        feed_u8 = self.g_feed.view(torch.uint8)
        act_u8 = feed_u8 if ATTN_SKIP_IDLE else self.ones_u8
        valid_u8 = self.valid.view(torch.uint8)
        self.f_h.copy_(self.emb[self.g_tok])
        delta = None
        sc = 1.0 / math.sqrt(D)
        for li, ly in enumerate(self.layers):
            _rmsres_kernel[(B,)](self.f_h, delta if delta is not None else self.f_xn, ly["an"], self.f_xn, dim, 1024,
                                 self.eps, delta is not None)
            qkv = F.linear(self.f_xn, ly["wqkv"])
            _rope_write_kernel[(B, H)](qkv, self.pos, feed_u8, self.cos_c, self.sin_c, self.f_q, self.kc[li],
                                       self.vc[li], valid_u8, self.S, RING, H, D, dim)
            if self.attn2:   # the two-pass kernels (released bf16 rounding of the probabilities)
                o = self._attn_tri(self.f_q, li, valid_u8, act_u8).reshape(B, dim)
            else:
                _attn1_kernel[(B * H, self.ns)](self.f_q, self.kc[li], self.vc[li], valid_u8, act_u8, self.f_m,
                                                self.f_l, self.f_a, self.S, H, self.ns, self.chunk, self.blk, D, sc,
                                                num_warps=self.warps)
                _attn1_combine[(B * H,)](self.f_m, self.f_l, self.f_a, self.f_o, self.ns, D)
                o = self.f_o
            d1 = F.linear(o, ly["wo"])
            _rmsres_kernel[(B,)](self.f_h, d1, ly["fn"], self.f_xn, dim, 1024, self.eps, True)
            w13 = F.linear(self.f_xn, ly["w13"])
            _silu_mul_kernel[(B, triton.cdiv(self.hid, 1024))](w13, self.f_g, self.hid, 1024)
            delta = F.linear(self.f_g, ly["w2"])
        _rmsres_kernel[(B,)](self.f_h, delta, self.norm, self.f_xn, dim, 1024, self.eps, True)
        self.g_out.copy_(F.linear(self.f_xn, self.wout))

    def _step_static(self):
        """One token per slot at self.pos (g_tok); K/V written only where g_feed. Static shapes
        only, so it can be captured in a CUDA graph. Logits land in g_out (bf16)."""
        torch = self.t
        if self.fused:
            return self._step_fused()
        F = torch.nn.functional
        B, ar, pos, feed = self.B, self.ar, self.pos, self.g_feed
        slot = self._slot(pos)
        self.valid[ar, slot] = self.valid[ar, slot] | feed
        h = self.emb[self.g_tok]
        cos, sin = self.cos[pos][:, None, :], self.sin[pos][:, None, :]
        # attention exactly as the released decode path computes it (fast_model.py:259-265):
        # bf16 q.k^T / sqrt(d), fp32 mask add and softmax, bf16 probs @ v
        if self.tri is None:
            bias = torch.zeros(self.valid.shape, dtype=torch.float32, device=self.dev)
            bias = bias.masked_fill(~self.valid, float("-inf"))[:, None, None, :]
        valid_u8 = self.valid.view(torch.uint8)
        act_u8 = feed.view(torch.uint8) if ATTN_SKIP_IDLE else self.ones_u8
        scale = math.sqrt(self.D)
        # rows (b, h, slot_b) of the cache viewed as [B*H*S, D]: one adjacent advanced index
        rix = ((ar[:, None] * self.H + self.har[None, :]) * self.S + slot[:, None]).reshape(-1)
        f2 = feed.repeat_interleave(self.H)[:, None]
        for li, ly in enumerate(self.layers):
            xn = self._rms(h, ly["an"]).to(torch.bfloat16)
            q, k, v = F.linear(xn, ly["wqkv"]).view(B, 3, self.H, self.D).unbind(1)
            q, k = self._rope(q, cos, sin), self._rope(k, cos, sin)
            kf, vf = self.kc[li].view(-1, self.D), self.vc[li].view(-1, self.D)
            kf[rix] = torch.where(f2, k.reshape(-1, self.D), kf[rix])
            vf[rix] = torch.where(f2, v.reshape(-1, self.D), vf[rix])
            if self.tri is not None:
                o = self._attn_tri(q, li, valid_u8, act_u8)
            else:
                sc = torch.matmul(q[:, :, None], self.kc[li].transpose(2, 3)) / scale
                pr = F.softmax(sc.float() + bias, dim=-1).to(torch.bfloat16)
                o = torch.matmul(pr, self.vc[li])
            h = h + F.linear(o.reshape(B, self.dim), ly["wo"]).float()
            xn = self._rms(h, ly["fn"]).to(torch.bfloat16)
            a, b = F.linear(xn, ly["w13"]).chunk(2, -1)
            h = h + F.linear(F.silu(a) * b, ly["w2"]).float()
        hl = self._rms(h, self.norm).to(torch.bfloat16)
        self.g_out.copy_(F.linear(hl, self.wout))

    def _attn_tri(self, q, li, valid_u8, act_u8):
        k1, k2 = self.tri
        BH = self.B * self.H
        k1[(BH, self.ns)](q.contiguous(), self.kc[li], valid_u8, act_u8, self.a_sc, self.a_mx, self.a_sm, self.S,
                          self.H, self.ns, self.chunk, self.blk, self.D, 1.0 / math.sqrt(self.D), num_warps=self.warps)
        mg = self.a_mx.max(1).values
        lg = (self.a_sm * self.t.exp(self.a_mx - mg[:, None]).nan_to_num(0.0)).sum(1)
        k2[(BH, self.ns)](self.a_sc, self.vc[li], act_u8, mg, lg, self.a_out, self.S, self.H, self.ns, self.chunk,
                          self.blk, self.D, num_warps=self.warps)
        return self.a_out.sum(1).view(self.B, self.H, 1, self.D).to(self.t.bfloat16)

    def capture(self):
        """Capture _step_static in a CUDA graph (one launch per decode step instead of ~250)."""
        torch = self.t
        self.g_feed.zero_()
        with torch.inference_mode():
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    self._step_static()
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._step_static()
        self.graph = g

    def step(self, tok, wmask):
        """Front-end: returns the g_out buffer (overwritten by the next step)."""
        self.g_tok.copy_(tok)
        self.g_feed.copy_(wmask)
        if self.graph is not None:
            self.graph.replay()
        else:
            with self.t.inference_mode():
                self._step_static()
        return self.g_out

    def sample(self, logits, j, gen):
        """fast_model.Transformer.generate:543-569 (temperature, relevant_mask, top-p)."""
        jr = self.t.full((logits.shape[0],), int(j), dtype=self.t.long, device=logits.device)
        return self.sample_rows(logits, jr, gen)[0]

    def sample_rows(self, logits, jrow, gen, n_draws=0):
        """Same sampler with a per-row token position. With n_draws > 0 also returns n_draws
        further independent draws per row (used to replay upstream's re-run of a timestep)."""
        torch = self.t
        F = torch.nn.functional
        lg = logits / TEMPERATURE                            # bf16, as under autocast
        lg = lg.masked_fill(~self.allowed[jrow], float("-inf"))
        sl, si = torch.sort(lg, descending=False)
        cp = sl.float().softmax(dim=-1).cumsum(dim=-1)
        rm = cp <= (1 - TOP_P)
        lg = lg.masked_fill(rm.scatter(1, si, rm), float("-inf"))
        pr = F.softmax(lg.float(), dim=-1)
        tok = torch.multinomial(pr, 1, generator=gen).squeeze(1)
        draws = torch.multinomial(pr, n_draws, replacement=True, generator=gen) if n_draws else None
        return tok, draws

    def sample_tries(self, logits, jrow, gen, target, n_max):
        """sample_rows plus, per row, the index of the first of n_max further draws that equals
        `target` (n_max + 1 if none) -- the same law as drawing them (geometric in the target's
        probability, truncated), from one uniform per row instead of n_max draws."""
        torch = self.t
        F = torch.nn.functional
        lg = logits / TEMPERATURE
        lg = lg.masked_fill(~self.allowed[jrow], float("-inf"))
        sl, si = torch.sort(lg, descending=False)
        cp = sl.float().softmax(dim=-1).cumsum(dim=-1)
        rm = cp <= (1 - TOP_P)
        lg = lg.masked_fill(rm.scatter(1, si, rm), float("-inf"))
        pr = F.softmax(lg.float(), dim=-1)
        tok = torch.multinomial(pr, 1, generator=gen).squeeze(1)
        p = pr.gather(1, target[:, None]).squeeze(1).double().clamp(0.0, 1.0)
        u = torch.rand(p.shape, generator=gen, device=p.device, dtype=torch.float64).clamp_min(1e-300)
        k = torch.floor(torch.log(u) / torch.log1p(-p.clamp(max=1.0 - 1e-16))) + 1
        k = torch.where(p >= 1.0, torch.ones_like(k), k)
        k = torch.where(p <= 0.0, torch.full_like(k, n_max + 1), k).nan_to_num(float(n_max + 1))
        return tok, k.clamp(1, n_max + 1).long()


# ================================================================ sampling: per-stream logic
class _Stream:
    def __init__(self, ctx, gen):
        self.ctx = ctx
        self.key = ctx.key
        self.tid = gen.tmap.get(ctx.token, UNK_TICKER)
        self.t0 = int(round(ctx.tod_s * 1e9))
        msgs = None
        if FAST_HISTORY and hasattr(ctx, "history_rows"):
            # rows only (no books built): the window's messages need the book only for price_ref,
            # computed from the rows (convert_window); identical to the books path (PROVENANCE
            # sampler v4), checked here against the context's own book at the cut
            hr = np.asarray(ctx.history_rows(), dtype=np.int64)[:, :6]
            msgs, last_t, end = convert_window(hr, self.t0, self.tid, WINDOW_MSGS)
            cb = np.asarray(ctx.books)[-1] if len(ctx.books) else None
            if cb is None or end != (int(cb[0]), int(cb[2])):
                msgs = None
                self.hist_fallback = True
        if msgs is None:
            hr, hb = ctx.history()
            hr = np.asarray(hr, dtype=np.int64)[:, :6]
            hb = np.asarray(hb)
            msgs, last_t = convert_rows(hr, hb[:, 0], hb[:, 2], self.t0, self.tid)
        toks = encode_msgs(msgs[-WINDOW_MSGS:]) if len(msgs) else np.zeros((0, TOK), np.int64)
        self.win = [r for r in toks]                     # tokens of the window, oldest first
        self.prev_hist_t = (int(msgs[-1, 10]) * NS + int(msgs[-1, 11])) if len(msgs) else self.t0
        # placement time (ABIDES LimitOrder.time_placed) of every order resting at the cut
        m1 = hr[:, 1] == 1
        ids1, t1 = hr[m1, 2], hr[m1, 0] + self.t0
        self.placed = {}
        l3 = np.asarray(ctx.l3, dtype=np.int64).reshape(-1, 4)
        if len(ids1) and len(l3):
            import pandas as pd
            ix = pd.Index(ids1)
            if ix.is_unique:                             # remapped ids: one add per order
                j = ix.get_indexer(l3[:, 0])
                ok = j >= 0
                self.placed = {int(a): int(b) for a, b in zip(l3[ok, 0], t1[j[ok]])}
            else:
                o = np.argsort(ids1, kind="stable")
                ids1, t1 = ids1[o], t1[o]
                j = np.minimum(np.searchsorted(ids1, l3[:, 0]), len(ids1) - 1)
                ok = ids1[j] == l3[:, 0]
                self.placed = {int(a): int(b) for a, b in zip(l3[ok, 0], t1[j[ok]])}
        L = int(ctx.log2_mid_ticks)
        tick = max(1, int(ctx.tick))
        self.p0_lo = tick * int(math.floor(2.0 ** (L - 0.5)))
        self.p0_hi = tick * int(math.ceil(2.0 ** (L + 0.5))) + tick
        self.next_id = None
        self.slot, self.kv_pending, self.kv_nmsg, self.kv_pos = None, None, 0, 0
        self.consec, self.cut_tries = 0, 0
        self.unserved = 0
        self.prev_stats = {}
        self.n_seen = 0
        self.pred = None
        self.stats = dict(msgs=0, accepted=0, engine_rejected=0, divergent=0, calls=0,
                          err_symbol=0, err_time=0, err_ref=0, err_match=0, err_cut=0, err_book=0,
                          cut_clamped=0, err_cap=0)

    # -- per call ---------------------------------------------------------------------------
    def sync(self, st, max_rows=None):
        from lobkit.lobengine import Engine  # noqa
        rows = np.asarray(st.rows, dtype=np.int64).reshape(-1, 6)
        new = rows[self.n_seen:]
        if self.pred is not None:
            pr = np.asarray(self.pred, dtype=np.int64).reshape(-1, 6)
            k = min(len(pr), len(new))
            a, b = pr[:k].copy(), new[:k].copy()
            ph = a[:, 2] >= _PLACEHOLDER
            a[ph, 2] = b[ph, 2]
            if len(new) < len(pr) and st.n_new < st.target:
                self.stats["divergent"] += 1
            elif k and not np.array_equal(a, b):
                self.stats["divergent"] += 1
        for r in new:
            if r[1] == 1:
                self.placed[int(r[2])] = int(r[0]) + self.t0
                self.next_id = max(self.next_id or 0, int(r[2]) + 1)
        self.n_seen = len(rows)
        self.prev_t = (int(rows[-1, 0]) + self.t0) if len(rows) else self.prev_hist_t
        self.st = st
        l3 = st.book.l3()
        self.eng = Engine.from_l3([tuple(int(v) for v in r) for r in l3], t=int(st.book.t), tick=100,
                                  seed=0, first_id=self.next_id if self.next_id else _PLACEHOLDER)
        self.eng.p0 = self.p0_lo
        self.need = int(st.target - st.n_new)
        if ROWS_PER_CALL and max_rows is not None:   # v4: a call returns at most max_rows rows
            self.need = min(self.need, int(max_rows))
        self.actions = []
        self.pred = []
        self.block_rows = 0
        self.block_done = self.need <= 0
        if not KEEP_KV:   # v4 keeps the rolling-error / cut counters across calls (as upstream)
            self.consec = 0
            self.cut_tries = 0
        self.stats["calls"] += 1
        self.stats["_served"] = 0

    def occupancy(self):
        """[2, OCC_W] occupied price levels (bids, asks) in cents relative to floor(mid)."""
        o = np.zeros((2, OCC_W), dtype=bool)
        e = self.eng
        bb, ba = e.best_bid(), e.best_ask()
        if bb is None or ba is None:
            return o
        mid_c = (bb + ba) // 200
        for k, sd in ((0, e.bids), (1, e.asks)):
            if sd.prices:
                r0 = np.asarray(sd.prices, dtype=np.int64) // 100 - mid_c
                rel = r0 + OCC_OFF
                o[k, rel[(rel >= 0) & (rel < OCC_W)]] = True
                if CENSORED_MATCH:   # D14: a censored -999 (bids) / +999 (asks) matches any deeper level
                    deep = (r0 <= -PRICE_CLIP) if k == 0 else (r0 >= PRICE_CLIP)
                    o[k, OCC_OFF + (-PRICE_CLIP if k == 0 else PRICE_CLIP)] = bool(deep.any())
        return o

    def window_seq(self):
        w = self.win[-WINDOW_MSGS:]
        self.win = list(w)
        seq = np.ones(1 + TOK * len(w), dtype=np.int64)    # sink token (vocab.SINK_TOK == 1)
        if w:
            seq[1:] = np.concatenate(w)
        return seq, len(w)

    def _match(self, side01, price, size, ref_time):
        """simulate.ipynb cell 16 find_matching_order on the stream's engine copy."""
        sd = self.eng.bids if side01 == 0 else self.eng.asks
        q = sd.queues.get(int(price))
        if not q and NEAREST_MATCH and sd.prices:   # D15 option
            near = min(sd.prices, key=lambda p: abs(p - int(price)))
            q = sd.queues.get(near)
            self.stats["nearest_match"] = self.stats.get("nearest_match", 0) + 1
        if not q:
            return None
        cands = list(q)
        size_only, time_only = [], []
        for o in cands:
            qty = self.eng.orders[o][2]
            tp = self.placed.get(o)
            if qty == size and tp == ref_time:
                return o
            if qty == size:
                size_only.append(o)
            elif tp == ref_time:
                time_only.append(o)
        if size_only:
            return size_only[0]
        if time_only:
            return time_only[0]
        return cands[0]

    def _censored(self, side01, rel):
        return CENSORED_MATCH and ((side01 == 0 and rel == -PRICE_CLIP) or (side01 == 1 and rel == PRICE_CLIP))

    def _match_deep(self, side01, mid_c, size, ref_time):
        """find_matching_order over every level at least PRICE_CLIP cents from the mid on that
        side (D14), same preference order: size+time, size only, time only, else the first order
        of the nearest such level."""
        sd = self.eng.bids if side01 == 0 else self.eng.asks
        first, size_only, time_only = None, None, None
        for p in sd.levels_from_best():
            if abs(p // 100 - mid_c) < PRICE_CLIP:
                continue
            for o in sd.queues[p]:
                qty = self.eng.orders[o][2]
                tp = self.placed.get(o)
                if first is None:
                    first = o
                if qty == size and tp == ref_time:
                    return o
                if qty == size:
                    size_only = size_only if size_only is not None else o
                elif tp == ref_time:
                    time_only = time_only if time_only is not None else o
        if first is None and NEAREST_MATCH and sd.prices:   # D15 option: no deep level -> deepest
            deepest = sd.prices[0] if side01 == 0 else sd.prices[-1]
            first = next(iter(sd.queues[deepest]))
        return size_only if size_only is not None else (time_only if time_only is not None else first)

    def process(self, f, max_actions, tok23_na, tok_time):
        r = self._process(f, max_actions, tok23_na, tok_time)
        if _DEBUG and r == ("err", "match"):   # diagnostics only (MGPT_DEBUG=1)
            e = self.eng
            mid_c = (e.best_bid() + e.best_ask()) // 200
            lv = lambda sd: [int(p // 100 - mid_c) for p in list(sd.levels_from_best())[:6]]  # noqa: E731
            self.dbg = (getattr(self, "dbg", []) + [dict(
                type=int(f[2]), side=int(f[3]), rel=int(f[5]), size=int(f[6]), remain=int(f[7]),
                pref=int(f[13]), size_ref=int(f[14]), bids=lv(e.bids), asks=lv(e.asks))])[-12:]
        return r

    def _process(self, f, max_actions, tok23_na, tok_time):
        """One sampled message (decoded fields f). Returns ('err', reason) to re-run the timestep,
        or ('ok', tok23) / ('rej', None) once its actions are queued (rej: engine refused all)."""
        from lobkit.api import Action  # noqa
        e = self.eng
        if int(f[0]) != self.tid:
            return "err", "symbol"
        bb, ba = e.best_bid(), e.best_ask()
        if bb is None or ba is None:
            return "err", "book"
        mid_c = (bb + ba) // 200
        et = int(f[2])
        price = (mid_c + int(f[5])) * 100
        if abs(int(f[8])) > MAX_DELTA_T_S:
            return "err", "time"
        t_abs = self.prev_t + int(f[8]) * NS + int(f[9])
        if et == 4 and int(f[13]) == NA:
            return "err", "ref"
        t = t_abs - self.t0
        if t < e.t:
            self.cut_tries += 1
            if self.cut_tries < MAX_CUT_TRIES:
                return "err", "cut"
            t, t_abs = e.t, e.t + self.t0
            self.stats["cut_clamped"] += 1
        side01 = int(f[3])
        lim_side = 1 if side01 == 0 else -1
        ref_time = int(f[15]) * NS + int(f[16])
        acts, ref = [], None
        if et == 1:
            acts = [Action.limit(t, lim_side, price, int(f[6]))]
        elif et == 2:
            acts = [Action.market(t, 1 if side01 == 1 else -1, int(f[6]))]
        elif et == 3:
            if self._censored(side01, int(f[5])):                                     # D14
                ref = self._match_deep(side01, mid_c, int(f[14]), ref_time)
            else:
                ref = self._match(side01, price + int(f[13]) * 100, int(f[14]), ref_time)   # D5
            if ref is None:
                return "err", "match"
            acts = [Action.market(t, 1 if side01 == 1 else -1, int(f[6]))]          # D7
        elif et == 4:
            cens = self._censored(side01, int(f[5]))                                  # D14
            if int(f[7]) == 0:
                ref = (self._match_deep(side01, mid_c, int(f[6]), ref_time) if cens
                       else self._match(side01, price, int(f[6]), ref_time))
                if ref is None:
                    return "err", "match"
                acts = [Action.delete(t, ref)]
            else:
                cancel = int(f[6])
                ref_size = int(f[7]) + cancel
                ref = (self._match_deep(side01, mid_c, ref_size, ref_time) if cens
                       else self._match(side01, price, ref_size, ref_time))
                if ref is None or ref_size == 0:
                    return "err", "match"
                q = e.orders[ref][2]
                if q != ref_size:                                                     # D9
                    cancel = int(q * (cancel / ref_size))
                acts = [Action.cancel(t, ref, cancel)]
        elif et == 5:
            if self._censored(side01, int(f[5])):                                     # D14
                if int(f[13]) == NA:
                    return "err", "match"
                ref = self._match_deep(side01, mid_c, int(f[14]), ref_time)
                if ref is None:
                    return "err", "match"
                price = e.orders[ref][1] - int(f[13]) * 100   # new = old - price_ref (training)
            else:
                ref = self._match(side01, price + int(f[13]) * 100, int(f[14]), ref_time)  # D5
                if ref is None:
                    return "err", "match"
            acts = [Action.delete(t, ref), Action.limit(t, lim_side, price, int(f[6]))]
        else:
            return "err", "type"
        if len(self.actions) + len(acts) > max_actions:
            self.block_done = True
            return "err", "cap"
        # price positivity is checked by the engine on price + P0, which the generator only
        # brackets; a limit whose acceptance the bracket cannot decide ends the block (D10)
        for a in acts:
            if a.kind == "LIMIT" and a.price + self.p0_lo <= 0 < a.price + self.p0_hi:
                self.block_done = True
        accepted, rows_all = False, []
        for a in acts:
            rows, rej = e.apply(_to_engine(a))
            self.actions.append(a)
            if rej is None:
                accepted = True
                rows_all += rows
        self.pred += rows_all
        if not accepted:
            self.stats["engine_rejected"] += 1
            return "rej", None
        for r in rows_all:
            if r[1] == 1:
                self.placed[int(r[2])] = int(r[0]) + self.t0
                if r[2] >= _PLACEHOLDER:
                    self.block_done = True   # fresh engine ids unknown until the first is seen
            if 1 <= r[1] <= 4:
                self.block_rows += 1
        if self.block_rows >= self.need:
            self.block_done = True
        self.prev_t = t_abs
        self.stats[f"acc_type{et}"] = self.stats.get(f"acc_type{et}", 0) + 1
        # re-encoded last token (simulate.ipynb cell 20: x_new = encode_msg(new_msg); only
        # x[:, -1], the last digit-token of time_ns_ref, is fed back through the KV cache)
        if et == 1:
            return "ok", tok23_na
        if et in (2, 3):
            ex = [r for r in rows_all if r[1] == 4]
            ref = int(ex[-1][2]) if ex else None
        tp = self.placed.get(ref) if ref is not None else None
        if tp is None:
            return "ok", tok23_na
        return "ok", tok_time[(tp % NS) % 1000]


_PLACEHOLDER = 10 ** 15


def _to_engine(a):
    k = a.kind
    if k == "LIMIT":
        return (k, a.t, a.side, a.price, a.size)
    if k == "MARKET":
        return (k, a.t, a.side, a.size)
    if k in ("EXECUTE", "CANCEL"):
        return (k, a.t, a.order_id, a.size)
    if k == "DELETE":
        return (k, a.t, a.order_id)
    if k == "CANCEL_LEVEL":
        return (k, a.t, a.side, a.price, a.size)
    return (k, a.t, a.price, a.size)


# ================================================================ Generator
class Generator:
    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir
        self.dec = None
        self.streams = {}
        self.log = []
        self.prof = {} if os.environ.get("MGPT_PROFILE") == "1" else None
        self.force_ticker = os.environ.get("MGPT_FORCE_TICKER", "1") == "1"

    # ---------------------------------------------------------------- fit
    def fit(self, train, meter, seed: int) -> None:
        t_start = time.time()
        deadline_unix = t_start + meter.remaining()
        os.makedirs(self.ckpt_dir, exist_ok=True)
        scratch = meter.scratch_dir or os.path.join(self.ckpt_dir, "..", "mgpt_scratch")
        os.makedirs(scratch, exist_ok=True)
        toks = sorted({tok for d, _ in train.days() for tok in train.tickers(d)})
        tmap = {tok: i + 1 for i, tok in enumerate(toks[:UNK_TICKER - 1])}
        workers = int(os.environ.get("MGPT_PREP_WORKERS", min(16, os.cpu_count() or 1)))
        files = _preprocess(train, tmap, os.path.join(scratch, "tokens"), workers)
        n_msgs = sum(n for _, n, _ in files)
        print(f"[mgpt] preprocessed {len(files)} ticker-days, {n_msgs} messages in "
              f"{time.time() - t_start:.0f}s", flush=True)
        meta = dict(tickers=tmap, unk=UNK_TICKER, upstream="aaron-wheeler/MarketGPT@070c3ad",
                    n_files=len(files), n_msgs=n_msgs)
        with open(os.path.join(self.ckpt_dir, "meta.json"), "w") as f:
            json.dump(meta, f)
        world = int(meter.n_gpus) if meter.n_gpus else 1
        store = os.path.join(scratch, f"ddp_store_{os.getpid()}_{int(time.time())}")
        cfg = dict(files=files, seed=int(seed), deadline_unix=deadline_unix, ckpt_dir=self.ckpt_dir,
                   store=store, meta=meta, micro=int(os.environ.get("MGPT_MICRO", "1")),
                   margin_s=float(os.environ.get("MGPT_MARGIN_S", "120")),
                   ckpt_every_s=float(os.environ.get("MGPT_CKPT_EVERY_S", "900")))
        cfg_path = os.path.join(scratch, "train_cfg.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)
        # one DDP worker per GPU, forked (the parent never initialises CUDA). spawn would have to
        # re-import this file by path in the child, which a file-loaded module cannot do.
        import torch.multiprocessing as tmp
        ctx = tmp.get_context("fork")
        procs = [ctx.Process(target=_train_entry, args=(r, world, cfg_path, os.getpid()), daemon=True)
                 for r in range(world)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        rcs = [p.exitcode for p in procs]
        if not os.path.exists(os.path.join(self.ckpt_dir, "ckpt.pt")):
            raise RuntimeError(f"training produced no checkpoint (exit codes {rcs})")

    # ---------------------------------------------------------------- sampling
    def _load(self, n_streams):
        if self.dec is not None:
            want = min(n_streams, self.max_slots)
            # every step costs all B slots: shrink the batch once few streams are left (D13)
            if want <= self.dec.B and not (self.dec.B >= 16 and self.dec.B > 2 * want):
                return
        for s in self.streams.values():   # a new decoder: no stream holds KV any more
            if s is not None:
                s.slot = None
        import torch
        t_l0 = time.time()
        if getattr(self, "_sd", None) is None:
            ck = torch.load(os.path.join(self.ckpt_dir, "ckpt.pt"), map_location="cpu", weights_only=False, mmap=True)
            self.tmap = ck["meta"]["tickers"]
            self._sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
        sd = self._sd
        dev = torch.device("cuda", torch.cuda.current_device())
        if self.dec is None:
            free, total = torch.cuda.mem_get_info(dev)
            ppg = int(os.environ.get("LOB_PROCESSES_PER_GPU", "0") or 0)
            frac = float(os.environ.get("MGPT_MEM_FRACTION", (0.9 / ppg) if ppg > 0 else
                                        os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")))
            # prefill + step workspace, CUDA graph pool. Many processes per GPU (event-locked cuts,
            # 16 per H100 under MPS) prefill one window at a time (~0.4 GiB) instead of two (v3:
            # a flat 6 GiB reserve left 1 slot per process at 16 per GPU)
            many = ppg >= 8
            reserve = (1.25 if many else 6.0) * 2 ** 30
            budget = min(free, frac * total) - reserve
            per = 2 * MODEL_ARGS["n_layers"] * (RING + 1) * MODEL_ARGS["dim"] * 2 + 12160 * 2 + RING
            self.max_slots = max(1, min(int(os.environ.get("MGPT_MAX_SLOTS", "256")), int(budget // per)))
            self.min_slots = int(os.environ.get("MGPT_MIN_SLOTS", "5" if many else "1"))
            if many:
                os.environ.setdefault("MGPT_PREFILL_BATCH", "1")
        self.dec = None
        torch.cuda.empty_cache()
        # a few spare slots: streams of later cuts join without rebuilding the decoder (idle
        # slots skip the KV read in the attention kernels)
        t_l1 = time.time()
        self.dec = _Decoder(sd, min(max(n_streams, self.min_slots), self.max_slots), dev)
        t_l2 = time.time()
        self.slot_owner = [None] * self.dec.B
        self._bufs = None
        self._graphs = None
        self._gen = None
        E = _enc()
        _, ie = _upstream()
        self.tok23_na = int(ie.encode(np.array([NA]), *E["time"])[0])
        self.tok_time = ie.encode(np.arange(1000), *E["time"]).astype(np.int64)
        V = MODEL_ARGS["vocab_size"]
        valt = np.full(V, -1, dtype=np.int64)
        valt[self.tok_time] = np.arange(1000)
        typev = np.full(V, -1, dtype=np.int64)
        typev[ie.encode(np.arange(1, 6), *E["type"])] = np.arange(1, 6)
        self.valt = torch.tensor(valt, device=dev)
        self.typev = torch.tensor(typev, device=dev)
        signv = np.zeros(V, dtype=np.int64)                  # 0 = NA / not a sign token
        signv[ie.encode(np.array([-1, 1]), *E["sign"])] = [-1, 1]
        pricev = np.full(V, -1, dtype=np.int64)
        pricev[ie.encode(np.arange(1000), *E["price"])] = np.arange(1000)
        sidev = np.zeros(V, dtype=np.int64)
        sidev[ie.encode(np.array([0, 1]), *E["side"])] = [0, 1]
        self.signv = torch.tensor(signv, device=dev)
        self.pricev = torch.tensor(pricev, device=dev)
        self.sidev = torch.tensor(sidev, device=dev)
        tk = np.zeros(UNK_TICKER + 1, dtype=np.int64)
        tk[1:] = ie.encode(np.arange(1, UNK_TICKER + 1), *E["ticker"])
        self.tick_tok = tk
        try:
            if os.environ.get("MGPT_CUDA_GRAPH", "1") == "1":
                self.dec.capture()
            else:
                self.dec.step(self.dec.g_tok, self.dec.g_feed)
        except Exception as ex:   # e.g. a triton compile failure: fall back to eager attention
            print(f"[mgpt] fast attention failed ({type(ex).__name__}: {ex}); manual attention", flush=True)
            self.dec.tri, self.dec.graph, self.dec.fused = None, None, False
            if os.environ.get("MGPT_CUDA_GRAPH", "1") == "1":
                self.dec.capture()
        print(f"[mgpt] decoder B={self.dec.B} fused={self.dec.fused}: load {t_l1 - t_l0:.1f}s, build {t_l2 - t_l1:.1f}s, "
              f"compile+capture {time.time() - t_l2:.1f}s", flush=True)

    def begin_cut(self, contexts) -> None:
        """Convert every new context's same-day history up front, in threads (rows only, see
        convert_window; the books path runs the harness's book builder in a subprocess)."""
        from concurrent.futures import ThreadPoolExecutor
        if not hasattr(self, "tmap"):
            with open(os.path.join(self.ckpt_dir, "meta.json")) as f:
                self.tmap = json.load(f)["tickers"]
        todo = [c for c in contexts if self.streams.get(c.key) is None]
        nw = max(1, min(8, (os.cpu_count() or 2) // max(1, int(os.environ.get("LOB_PROCESSES_PER_GPU", "1") or 1))))
        t0 = time.time()
        with ThreadPoolExecutor(nw) as ex:
            for c, st in zip(todo, ex.map(lambda c: _Stream(c, self), todo)):
                self.streams[c.key] = st
        print(f"[mgpt] begin_cut {len(todo)} contexts in {time.time() - t0:.1f}s ({nw} threads)", flush=True)

    def _stream(self, ctx):
        s = self.streams.get(ctx.key)
        if s is None:
            s = self.streams[ctx.key] = _Stream(ctx, self)
        return s

    def propose(self, states, max_rows, rng):
        import torch
        t_call = time.time()
        self._load(len(states))
        seed = int(rng.integers(0, 2 ** 62)) if hasattr(rng, "integers") else int(rng.randrange(2 ** 62))
        if self._gen is None:
            self._gen = torch.Generator(device=self.dec.dev)
        gen = self._gen
        self._graphs_ready(self._buffers(), gen)   # (captured between calls: every slot idle)
        gen.manual_seed(seed)
        cap = 4 * int(max_rows)
        todo = []
        live = set()
        for st in states:
            s = self._stream(st.context)
            s.sync(st, max_rows)
            live.add(id(s))
            if not s.block_done:
                todo.append(s)
        for i, o in enumerate(self.slot_owner):   # cuts that ended give their slots back
            if o is not None and id(o) not in live:
                o.slot = None
                self.slot_owner[i] = None
        # more streams than slots: short blocks, streams left out last call go first, so every
        # stream gains rows every call (the driver falls back after 3 calls without progress)
        todo.sort(key=lambda s: -s.unserved)
        self.row_cap = 10 ** 9 if len(todo) <= self.dec.B else ROW_CAP_OVERSUB
        n_steps = self._run(todo, cap, gen)
        for s in todo:
            s.unserved = 0 if s.stats.get("_served") else s.unserved + 1
        dt = time.time() - t_call
        rows = sum(s.block_rows for s in todo)
        self.n_calls = getattr(self, "n_calls", 0) + 1
        self.t_calls = getattr(self, "t_calls", 0.0) + dt
        self.rows_calls = getattr(self, "rows_calls", 0) + rows
        verbose = len(states) > 8 or os.environ.get("MGPT_VERBOSE") == "1"
        for s in todo:   # diagnostics: a stream that gained nothing this call
            if s.block_rows == 0:
                d = {k: v - s.prev_stats.get(k, 0) for k, v in s.stats.items()
                     if not k.startswith("_") and v != s.prev_stats.get(k, 0)}
                print(f"[mgpt] no rows this call: stream {s.key[:8]} need {s.need} {json.dumps(d)}", flush=True)
            s.prev_stats = dict(s.stats)
        if verbose or self.n_calls % 50 == 1:
            agg = {}
            for st in states:
                for k, v in self._stream(st.context).stats.items():
                    if not k.startswith("_"):
                        agg[k] = agg.get(k, 0) + v
            print(f"[mgpt] call {self.n_calls} streams={len(states)} todo={len(todo)} rows={rows} steps={n_steps} "
                  f"{dt:.2f}s; all calls {self.rows_calls} rows {self.t_calls:.1f}s "
                  f"({self.rows_calls / max(self.t_calls, 1e-9):.1f} rows/s) slots={self.dec.B} {json.dumps(agg)}"
                  + (f" prof {json.dumps({k: round(v, 1) for k, v in self.prof.items()})}" if self.prof else ""),
                  flush=True)
        return [self._stream(st.context).actions for st in states]

    # ---- one decode step, split in three device-only parts (each replayed as a CUDA graph in v4)
    def _pre_ops(self, bf, gen):
        """Sample a token per sampling slot, decide prefix re-runs, stage completed messages for
        the host (pinned copies) and set the decode-step inputs."""
        import torch
        D = self.dec
        ar = D.ar
        j, cur, msg_start, toks, tok23 = bf["j"], bf["cur"], bf["msg_start"], bf["toks"], bf["tok23"]
        prev_t, eng_t, cut_tries, consec = bf["prev_t"], bf["eng_t"], bf["cut_tries"], bf["consec"]
        tid_tok, errc, occ, off = bf["tid_tok"], bf["errc"], bf["occ"], bf["off"]
        h_ev, h_cap, h_toks, h_cons, h_cut, h_errc = (bf[k] for k in ("h_ev", "h_cap", "h_toks", "h_cons",
                                                                       "h_cut", "h_errc"))
        g_occ, g_flags, g_vals = bf["g_occ"], bf["g_flags"], bf["g_vals"]
        valt, typev = self.valt, self.typev
        act = j >= 0
        jj = j.clamp(0, TOK - 1)
        j0 = act & (j == 0)
        if self.force_ticker:
            tok, tries = D.sample_tries(cur, jj, gen, tid_tok, MAX_ROLLING_ERRORS)
        else:
            tok, _ = D.sample_rows(cur, jj, gen)
        if self.force_ticker and TICKER_CONDITION:   # D16
            capm = torch.zeros_like(j0)
            tok = torch.where(j0, tid_tok, tok)
            errc[:, 0] += torch.where(j0, tries - 1, 0).clamp(max=MAX_ROLLING_ERRORS)
            extra = torch.zeros_like(tries)
        elif self.force_ticker:
            capm = j0 & (tries > MAX_ROLLING_ERRORS - consec)
            tok = torch.where(j0, tid_tok, tok)
            extra = torch.where(j0, tries - 1, 0).clamp(max=MAX_ROLLING_ERRORS)
        else:   # diagnostic: sample the ticker and re-run on a wrong one, as upstream does
            capm = j0 & (tok != tid_tok) & (consec + 1 >= MAX_ROLLING_ERRORS)
            extra = (j0 & (tok != tid_tok)).long()
        errc[:, 0] += extra   # ticker re-runs (D16 counts them above, outside consec)
        consec += extra
        toks[ar, jj] = torch.where(act, tok, toks[ar, jj])
        v = valt[tok]
        a_time = act & (j == 7) & (v > MAX_DELTA_T_S)
        dns = valt[toks[:, 8]] * 1000000 + valt[toks[:, 9]] * 1000 + valt[toks[:, 10]]
        t_new = prev_t + valt[toks[:, 7]] * NS + dns
        # same order as process(): ticker, |dt_s| (token 7), then at token 17 the NA
        # price_ref of a D before the cut check, so cut_tries counts as upstream's would
        a_ref = act & (j == 17) & (typev[toks[:, 1]] == 4) & ((toks[:, 16] == 2) | (tok == 2))
        a_cut = act & (j == 17) & ~a_ref & (t_new < eng_t) & (cut_tries < MAX_CUT_TRIES)
        # find_matching_order fails only when the price level is empty (D, at token 4;
        # R/C at the referenced price, token 17). Decided early only once the cut check
        # can no longer fail (prev_t >= eng_t), so every counter stays as upstream's.
        ty = typev[toks[:, 1]]
        sd = self.sidev[toks[:, 2]]
        sg, dg = self.signv[toks[:, 3]], self.pricev[toks[:, 4]]
        rel = sg * dg
        na = (sg == 0) | (dg < 0)
        sg2, dg2 = self.signv[toks[:, 16]], self.pricev[tok]
        rel2 = rel + sg2 * dg2
        na2 = na | (sg2 == 0) | (dg2 < 0)
        cens = (((sd == 0) & (rel == -PRICE_CLIP)) | ((sd == 1) & (rel == PRICE_CLIP))) & ~na
        if not CENSORED_MATCH:
            cens = cens & False
        relx = torch.where((j == 4) | cens, rel, rel2)
        nax = torch.where(j == 4, na, torch.where(cens, na | (sg2 == 0) | (dg2 < 0), na2))
        ix = (relx + OCC_OFF).clamp(0, OCC_W - 1)
        hit_lvl = occ[ar, sd, ix] & (relx.abs() <= OCC_OFF) & ~nax
        settled = prev_t >= eng_t
        a_match = act & settled & ~hit_lvl & (((j == 4) & (ty == 4)) | ((j == 17) & ((ty == 5) | (ty == 3))))
        a_match = a_match & ~a_time & ~a_ref
        if _DEBUG or NEAREST_MATCH:
            a_match = a_match & False
        a_sym = j0 & (tok != tid_tok) if not self.force_ticker else torch.zeros_like(j0)
        abort = (a_time | a_cut | a_ref | a_match | a_sym) & ~capm
        cut_tries += a_cut
        errc[:, 1] += a_time
        errc[:, 2] += a_cut
        errc[:, 3] += a_ref
        errc[:, 4] += a_match
        consec += abort & ~a_sym
        done = act & (j == TOK - 1) & ~abort & ~capm
        event = done | capm
        cont = act & ~abort & ~event
        nf = j == -1
        feed = cont | nf
        # aborted slots restart from the message's first token (saved logits)
        m = abort[:, None] & (off[None] < (D.pos - msg_start)[:, None])
        sl = D._slot(msg_start[:, None] + off[None])
        D.valid[ar[:, None], sl] = D.valid[ar[:, None], sl] & ~m
        D.pos.copy_(torch.where(abort, msg_start, D.pos))
        cur.copy_(torch.where(abort[:, None], D.saved, cur))
        j.copy_(torch.where(abort, 0, torch.where(event, -2, j)))
        # ---- hand completed messages to the host while the decode step runs
        h_ev.copy_(event, non_blocking=True)
        h_cap.copy_(capm, non_blocking=True)
        h_toks.copy_(toks, non_blocking=True)
        h_cons.copy_(consec, non_blocking=True)
        h_cut.copy_(cut_tries, non_blocking=True)
        h_errc.copy_(errc, non_blocking=True)
        bf["feed"].copy_(feed)
        bf["nf"].copy_(nf)
        bf["cont"].copy_(cont)
        D.g_tok.copy_(torch.where(nf, tok23, tok))
        D.g_feed.copy_(feed)

    def _post_ops(self, bf):
        """After the decode step: advance positions, keep logits, move each slot's state."""
        import torch
        D = self.dec
        ar = D.ar
        j, cur, msg_start, toks, tok23 = bf["j"], bf["cur"], bf["msg_start"], bf["toks"], bf["tok23"]
        prev_t, eng_t, cut_tries, consec = bf["prev_t"], bf["eng_t"], bf["cut_tries"], bf["consec"]
        tid_tok, errc, occ, off = bf["tid_tok"], bf["errc"], bf["occ"], bf["off"]
        h_ev, h_cap, h_toks, h_cons, h_cut, h_errc = (bf[k] for k in ("h_ev", "h_cap", "h_toks", "h_cons",
                                                                       "h_cut", "h_errc"))
        g_occ, g_flags, g_vals = bf["g_occ"], bf["g_flags"], bf["g_vals"]
        valt, typev = self.valt, self.typev
        feed, nf, cont = bf["feed"], bf["nf"], bf["cont"]
        out = D.g_out
        D.pos += feed.long()
        D.saved.copy_(torch.where(nf[:, None], out, D.saved))
        msg_start.copy_(torch.where(nf, D.pos, msg_start))
        cur.copy_(torch.where(feed[:, None], out, cur))
        j.copy_(torch.where(nf, 0, torch.where(cont, j + 1, j)))

    def _upd_ops(self, bf):
        """Apply the host's decisions on completed messages (flags / values staged in g_flags,
        g_vals, g_occ): accept (window eviction), reject (rewind), free."""
        import torch
        D = self.dec
        ar = D.ar
        j, cur, msg_start, toks, tok23 = bf["j"], bf["cur"], bf["msg_start"], bf["toks"], bf["tok23"]
        prev_t, eng_t, cut_tries, consec = bf["prev_t"], bf["eng_t"], bf["cut_tries"], bf["consec"]
        tid_tok, errc, occ, off = bf["tid_tok"], bf["errc"], bf["occ"], bf["off"]
        h_ev, h_cap, h_toks, h_cons, h_cut, h_errc = (bf[k] for k in ("h_ev", "h_cap", "h_toks", "h_cons",
                                                                       "h_cut", "h_errc"))
        g_occ, g_flags, g_vals = bf["g_occ"], bf["g_flags"], bf["g_vals"]
        valt, typev = self.valt, self.typev
        g_ok, g_bad, g_free, g_ev = g_flags[0], g_flags[1], g_flags[2], g_flags[3]
        g_tok23, g_prev, g_eng, g_cons = g_vals[0], g_vals[1], g_vals[2], g_vals[3]
        occ.copy_(torch.where(g_ok[:, None, None], g_occ, occ))
        D.evict_mask(g_ev)
        okb = g_ok | g_bad
        tok23.copy_(torch.where(g_ok, g_tok23, tok23))
        prev_t.copy_(torch.where(g_ok, g_prev, prev_t))
        eng_t.copy_(torch.where(okb, g_eng, eng_t))
        consec.copy_(torch.where(okb, g_cons, consec))
        # rejected / capped messages: back to their first token (positions msg_start ..)
        m = g_bad[:, None] & (off[None] < (D.pos - msg_start)[:, None])
        sl = D._slot(msg_start[:, None] + off[None])
        D.valid[ar[:, None], sl] = D.valid[ar[:, None], sl] & ~m
        D.pos.copy_(torch.where(g_bad, msg_start, D.pos))
        cur.copy_(torch.where(g_bad[:, None], D.saved, cur))
        j.copy_(torch.where(g_free, -3, torch.where(g_ok, -1, torch.where(g_bad, 0, j))))

    def _graphs_ready(self, bf, gen):
        """Capture _pre_ops / _post_ops / _upd_ops as CUDA graphs (the per-step host cost becomes
        three replays instead of ~150 kernel launches). Captured while every slot is idle, when
        all three are no-ops on the state; `gen` is registered so replays draw exactly the random
        numbers the eager ops would."""
        import torch
        if self._graphs is not None or not GRAPH_SAMPLER:
            return
        try:
            with torch.inference_mode():
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(2):
                        self._pre_ops(bf, gen)
                        self._post_ops(bf)
                        self._upd_ops(bf)
                torch.cuda.current_stream().wait_stream(st)
                gs = []
                for k, fn in enumerate((lambda: self._pre_ops(bf, gen), lambda: self._post_ops(bf),
                                        lambda: self._upd_ops(bf))):
                    g = torch.cuda.CUDAGraph()
                    if k == 0:
                        g.register_generator_state(gen)
                    with torch.cuda.graph(g):
                        fn()
                    gs.append(g)
            torch.cuda.synchronize()
            self._graphs = gs
        except Exception as ex:   # eager ops (same results) if capture is not possible
            print(f"[mgpt] sampler graphs unavailable ({type(ex).__name__}: {ex}); eager", flush=True)
            self._graphs = False

    def _buffers(self):
        """Per-decoder step state (device + pinned host staging), allocated once."""
        import torch
        if self._bufs is not None:
            return self._bufs
        D = self.dec
        B, dev = D.B, D.dev
        L = torch.long
        b = dict(
            j=torch.full((B,), -3, dtype=L, device=dev), cur=torch.zeros_like(D.saved),
            msg_start=torch.zeros(B, dtype=L, device=dev), toks=torch.zeros(B, TOK, dtype=L, device=dev),
            tok23=torch.zeros(B, dtype=L, device=dev), prev_t=torch.zeros(B, dtype=L, device=dev),
            eng_t=torch.zeros(B, dtype=L, device=dev), cut_tries=torch.zeros(B, dtype=L, device=dev),
            consec=torch.zeros(B, dtype=L, device=dev), tid_tok=torch.zeros(B, dtype=L, device=dev),
            errc=torch.zeros(B, 5, dtype=L, device=dev),
            occ=torch.zeros(B, 2, OCC_W, dtype=torch.bool, device=dev),
            off=torch.arange(TOK, device=dev),
            h_ev=torch.zeros(B, dtype=torch.bool, pin_memory=True),
            h_cap=torch.zeros(B, dtype=torch.bool, pin_memory=True),
            h_toks=torch.zeros(B, TOK, dtype=L, pin_memory=True),
            h_cons=torch.zeros(B, dtype=L, pin_memory=True), h_cut=torch.zeros(B, dtype=L, pin_memory=True),
            h_errc=torch.zeros(B, 5, dtype=L, pin_memory=True),
            u_occ=torch.zeros(B, 2, OCC_W, dtype=torch.bool, pin_memory=True),
            g_occ=torch.zeros(B, 2, OCC_W, dtype=torch.bool, device=dev),
            u_set=torch.zeros(B, 9, dtype=L, pin_memory=True),   # slot (re)start values, see _run
            g_set=torch.zeros(B, 9, dtype=L, device=dev),
            u_flags=torch.zeros(4, B, dtype=torch.bool, pin_memory=True),
            g_flags=torch.zeros(4, B, dtype=torch.bool, device=dev),
            u_vals=torch.zeros(4, B, dtype=L, pin_memory=True),
            g_vals=torch.zeros(4, B, dtype=L, device=dev),
            feed=torch.zeros(B, dtype=torch.bool, device=dev), nf=torch.zeros(B, dtype=torch.bool, device=dev),
            cont=torch.zeros(B, dtype=torch.bool, device=dev),
            ready=torch.cuda.Event())
        self._bufs = b
        return b

    def _run(self, todo, cap, gen):
        """Continuous-batching decode with one state machine per slot (D1, D13).

        Per slot j is the index of the next token to sample (0..23), -1 = feed the previous
        message's re-encoded last token first, -2 = message complete (CPU decides), -3 = idle.
        Every iteration samples one token for every sampling slot and runs one decode step for
        every slot that has a token to feed. Re-runs that upstream decides from a message prefix
        alone (ticker, |dt_s| > 10, cut, D with NA price_ref) restart that slot at once (D13).

        Sampler v4: a stream keeps its KV slot across calls (KEEP_KV); a call resumes it at the
        message boundary where the last one stopped (the accepted message's token 23 still to
        feed, or the next message's first token), so the window is prefilled once per cut.
        """
        import torch
        D = self.dec
        B = D.B
        ar = D.ar
        bf = self._buffers()
        j, cur, msg_start, toks, tok23 = bf["j"], bf["cur"], bf["msg_start"], bf["toks"], bf["tok23"]
        prev_t, eng_t, cut_tries, consec = bf["prev_t"], bf["eng_t"], bf["cut_tries"], bf["consec"]
        tid_tok, errc, occ, off = bf["tid_tok"], bf["errc"], bf["occ"], bf["off"]
        h_ev, h_cap, h_toks, h_cons, h_cut, h_errc = (bf[k] for k in ("h_ev", "h_cap", "h_toks", "h_cons",
                                                                       "h_cut", "h_errc"))
        u_occ, g_occ, u_set, g_set = bf["u_occ"], bf["g_occ"], bf["u_set"], bf["g_set"]
        u_flags, g_flags, u_vals, g_vals = bf["u_flags"], bf["g_flags"], bf["u_vals"], bf["g_vals"]
        valt, typev = self.valt, self.typev
        j.fill_(-3)
        queue = list(todo)
        slot_s = [None] * B
        nmsg = [0] * B
        pos_host = [0] * B
        acc_call = [0] * B
        last_ok = [None] * B
        stop_at = time.time() + CALL_SECONDS
        n_steps = 0
        keep = KEEP_KV
        if not keep:
            for i, o in enumerate(self.slot_owner):
                if o is not None:
                    o.slot = None
                self.slot_owner[i] = None

        def finish(i):
            s = slot_s[i]
            for k, name in enumerate(("err_symbol", "err_time", "err_cut", "err_ref", "err_match")):
                s.stats[name] = s.stats.get(name, 0) + int(h_errc[i, k])
            if keep and pos_host[i] + 4 * TOK < POS_TABLE:
                s.slot = i                    # the slot keeps this stream's KV for its next call
                s.kv_pending = last_ok[i]     # re-encoded token 23 still to feed, or None
                s.kv_nmsg, s.kv_pos = nmsg[i], pos_host[i]   # (consec, cut_tries: kept on s)
                self.slot_owner[i] = s
            else:
                s.slot = None
                self.slot_owner[i] = None
            slot_s[i] = None

        def take_slot(s):
            """The stream's own slot if it still holds its KV, else a free one (unowned first,
            then one whose owner is not decoding this call). Returns (slot, resumed) or None."""
            if keep and s.slot is not None and self.slot_owner[s.slot] is s and slot_s[s.slot] is None:
                return s.slot, True
            busy = {id(x) for x in slot_s if x is not None} | {id(x) for x in queue}
            cand = [i for i in range(B) if slot_s[i] is None and self.slot_owner[i] is None]
            cand += [i for i in range(B) if slot_s[i] is None and self.slot_owner[i] is not None
                     and id(self.slot_owner[i]) not in busy]
            if not cand:
                return None
            i = cand[0]
            o = self.slot_owner[i]
            if o is not None:
                o.slot = None
            self.slot_owner[i] = None
            if s.slot is not None and self.slot_owner[s.slot] is s:   # (not reached: own slot is free)
                self.slot_owner[s.slot] = None
            s.slot = None
            return i, False

        with torch.inference_mode():
            while True:
                new, res = [], []
                if queue and None in slot_s:
                    waiting = []
                    while queue and None in slot_s:
                        s = queue.pop(0)
                        got = take_slot(s)
                        if got is None:
                            waiting.append(s)
                            continue
                        i, resumed = got
                        slot_s[i] = s
                        (res if resumed else new).append(i)
                    queue = waiting + queue
                if new or res:
                    seqs = []
                    for i in new:
                        seq, nm = slot_s[i].window_seq()
                        seqs.append(seq)
                        nmsg[i], pos_host[i] = nm, len(seq)
                    if new:
                        D.prefill(new, seqs)
                    u_set.zero_()
                    for i in new + res:
                        s = slot_s[i]
                        s.stats["_served"] = 1
                        acc_call[i] = 0
                        last_ok[i] = None
                        if i in res:
                            nmsg[i], pos_host[i] = s.kv_nmsg, s.kv_pos
                            pend = s.kv_pending
                        else:
                            pend = None
                            s.consec, s.cut_tries = 0, 0
                        # mode: 1 = fresh/next message (cur = saved, j = 0), 2 = feed token 23 first
                        u_set[i, 0] = 2 if pend is not None else 1
                        u_set[i, 1] = int(pend) if pend is not None else 0
                        u_set[i, 2] = s.prev_t - s.t0
                        u_set[i, 3] = int(s.eng.t)
                        u_set[i, 4] = int(self.tick_tok[s.tid])
                        u_set[i, 5] = s.consec if keep else 0
                        u_set[i, 6] = s.cut_tries if keep else 0
                        u_occ[i] = torch.from_numpy(s.occupancy())
                    g_set.copy_(u_set, non_blocking=True)
                    g_occ.copy_(u_occ, non_blocking=True)
                    m1, m2 = g_set[:, 0] == 1, g_set[:, 0] == 2
                    mm = m1 | m2
                    cur.copy_(torch.where(m1[:, None], D.saved, cur))
                    msg_start.copy_(torch.where(m1, D.pos, msg_start))
                    j.copy_(torch.where(m1, 0, torch.where(m2, -1, j)))
                    tok23.copy_(torch.where(m2, g_set[:, 1], tok23))
                    prev_t.copy_(torch.where(mm, g_set[:, 2], prev_t))
                    eng_t.copy_(torch.where(mm, g_set[:, 3], eng_t))
                    tid_tok.copy_(torch.where(mm, g_set[:, 4], tid_tok))
                    consec.copy_(torch.where(mm, g_set[:, 5], consec))
                    cut_tries.copy_(torch.where(mm, g_set[:, 6], cut_tries))
                    errc.copy_(torch.where(mm[:, None], 0, errc))
                    occ.copy_(torch.where(mm[:, None, None], g_occ, occ))
                if all(x is None for x in slot_s):
                    break
                n_steps += 1
                _t0 = time.time()
                if self._graphs:
                    self._graphs[0].replay()
                else:
                    self._pre_ops(bf, gen)
                ready = bf["ready"]
                ready.record()
                _t1 = time.time()
                if D.graph is not None:
                    D.graph.replay()
                else:
                    D._step_static()
                if self._graphs:
                    self._graphs[1].replay()
                else:
                    self._post_ops(bf)
                _t2 = time.time()
                ready.synchronize()
                _t3 = time.time()
                evs = [i for i in range(B) if h_ev[i] and slot_s[i] is not None]
                if not evs:
                    if self.prof is not None:
                        for k_, v_ in (("pre", _t1 - _t0), ("fwd_launch", _t2 - _t1), ("wait", time.time() - _t2)):
                            self.prof[k_] = self.prof.get(k_, 0.0) + v_
                    continue
                done_i = [i for i in evs if not h_cap[i]]
                fields = decode_msgs(h_toks[done_i].numpy()) if done_i else None
                ok_i, ok_v, ok_pt, ok_et = [], [], [], []
                bad_i, bad_c, bad_et = [], [], []
                ev_i, free_i = [], []
                over = time.time() > stop_at
                for i in evs:
                    s = slot_s[i]
                    s.consec = int(h_cons[i])
                    if h_cap[i]:
                        s.stats["err_cap"] += 1
                        s.block_done = True
                        bad_i.append(i)         # back to the message's first token
                        bad_c.append(s.consec)
                        bad_et.append(int(s.eng.t))
                    else:
                        s.stats["msgs"] += 1
                        s.cut_tries = int(h_cut[i])
                        kind, val = s.process(fields[done_i.index(i)], cap, self.tok23_na, self.tok_time)
                        if kind == "ok":
                            s.stats["accepted"] += 1
                            w = h_toks[i].numpy().copy()
                            w[TOK - 1] = val
                            s.win.append(w)
                            nmsg[i] += 1
                            acc_call[i] += 1
                            pos_host[i] += TOK
                            last_ok[i] = int(val)
                            if nmsg[i] > WINDOW_MSGS:
                                ev_i.append(i)
                                nmsg[i] -= 1
                            ok_i.append(i)
                            ok_v.append(int(val))
                            ok_pt.append(s.prev_t - s.t0)
                            ok_et.append(int(s.eng.t))
                        else:
                            last_ok[i] = None
                            if kind == "err":
                                s.stats["err_" + val] = s.stats.get("err_" + val, 0) + 1
                            s.consec += 1
                            if s.consec >= MAX_ROLLING_ERRORS:
                                s.stats["err_cap"] += 1
                                s.block_done = True
                                if _DEBUG:
                                    print(f"[mgpt-debug] cap {s.key[:8]} " + json.dumps(getattr(s, "dbg", [])[-6:]),
                                          flush=True)
                            bad_i.append(i)
                            bad_c.append(s.consec)
                            bad_et.append(int(s.eng.t))
                    if ((over and acc_call[i] > 0) or pos_host[i] + 3 * TOK >= POS_TABLE
                            or s.block_rows >= self.row_cap):
                        s.block_done = True
                    if s.block_done:
                        free_i.append(i)
                # host -> device state updates: pinned staging + one non-blocking copy each, so
                # the host never waits on the queued decode step (a synchronous H2D copy would)
                u_flags.zero_()
                for i in ok_i:
                    u_flags[0, i] = True
                for i, v_, pt_, et_ in zip(ok_i, ok_v, ok_pt, ok_et):
                    u_vals[0, i], u_vals[1, i], u_vals[2, i], u_vals[3, i] = v_, pt_, et_, 0
                    u_occ[i] = torch.from_numpy(slot_s[i].occupancy())
                for i, c_, et_ in zip(bad_i, bad_c, bad_et):
                    u_flags[1, i] = True
                    u_vals[3, i], u_vals[2, i] = c_, et_
                for i in ev_i:
                    u_flags[3, i] = True
                for i in free_i:
                    u_flags[2, i] = True
                g_flags.copy_(u_flags, non_blocking=True)
                g_vals.copy_(u_vals, non_blocking=True)
                g_occ.copy_(u_occ, non_blocking=True)
                if self._graphs:
                    self._graphs[2].replay()
                else:
                    self._upd_ops(bf)
                for i in free_i:
                    finish(i)
                if self.prof is not None:
                    _t4 = time.time()
                    for k_, v_ in zip(("pre", "fwd_launch", "post_launch", "wait", "events"),
                                      (_t1 - _t0, _t2 - _t1, 0.0, _t3 - _t2, _t4 - _t3)):
                        self.prof[k_] = self.prof.get(k_, 0.0) + v_
        if self.prof is not None and os.environ.get("MGPT_VERBOSE") == "1":
            print("[mgpt] prof", json.dumps({k: round(v, 2) for k, v in self.prof.items()}), flush=True)
        return n_steps

    def stats(self):
        return {k: (v.stats if v is not None else None) for k, v in self.streams.items()}


