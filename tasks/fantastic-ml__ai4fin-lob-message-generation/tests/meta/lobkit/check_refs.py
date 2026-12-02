"""Acceptance #1 (converter half): compare itch2lobster's top-N books against independent
reference reconstructions, message by message.

  meatpy     : vgreg/MeatPy @ 3fffbf61 (ITCH50MarketProcessor + LimitOrderBook), run on the
               filtered ITCH stream itch2lobster wrote with --filtered-itch.
  martinobdl : martinobdl/ITCH @ 2c3ab030 BookConstructor binary, its book CSV.

Alignment: one reference book per ITCH message that touches the symbol's book. Our rows map to
ITCH messages as: A/F/E/C/X/D -> one row; U -> two rows (3 then 1), compare after the second;
P -> one row (martinobdl prints it, MeatPy does not touch the book); Q/H rows have no counterpart.

Usage:
  python check_refs.py meatpy DIR SYM YYYY-MM-DD FILTERED_ITCH_GZ [--levels 10]
  python check_refs.py martinobdl DIR SYM BOOK_CSV [--levels 10]
"""
import argparse
import datetime
import sys

import numpy as np

ASK_DUMMY = 9999999999
BID_DUMMY = -9999999999


def load_ours(d, sym, levels):
    msg = np.load(f"{d}/{sym}.msg.npy")
    book = np.load(f"{d}/{sym}.book{levels}.npy", mmap_mode="r")
    return msg, book


def our_index(msg, include_p):
    src = msg[:, 6]
    typ = msg[:, 1]
    ok = np.isin(src, [ord(c) for c in "AFECcXD"])
    ok |= (src == ord("U")) & (typ == 1)
    if include_p:
        ok |= src == ord("P")
    return np.nonzero(ok)[0]


def report(name, ours_idx, msg, book, ref_books, ref_times, levels):
    n_ref = len(ref_books)
    n_our = len(ours_idx)
    print(f"[{name}] reference books: {n_ref}, our aligned rows: {n_our}")
    n = min(n_ref, n_our)
    ob = np.asarray(book[ours_idx[:n]])
    rb = np.asarray(ref_books[:n])
    bad_rows = np.nonzero((ob != rb).any(axis=1))[0]
    tmis = None
    if ref_times is not None:
        tm = msg[ours_idx[:n], 0] != np.asarray(ref_times[:n])
        tmis = int(tm.sum())
    print(f"[{name}] compared {n}: book mismatches {len(bad_rows)}; timestamp mismatches {tmis}")
    if len(bad_rows):
        i = bad_rows[0]
        print(f"  first mismatch at aligned #{i} (row {ours_idx[i]}): ours msg={msg[ours_idx[i]].tolist()}")
        print(f"  ours  top3: {ob[i, :12].tolist()}")
        print(f"  ref   top3: {rb[i, :12].tolist()}")
    ok = n_ref == n_our and len(bad_rows) == 0 and (tmis in (None, 0))
    print(f"[{name}] RESULT: {'EXACT MATCH' if ok else 'MISMATCH'}")
    return ok


def run_meatpy(d, sym, day, filt, levels):
    from meatpy.itch50 import ITCH50MarketProcessor, ITCH50MessageReader
    from meatpy.itch50.itch50_market_message import (
        AddOrderMessage, AddOrderMPIDMessage, OrderCancelMessage, OrderDeleteMessage,
        OrderExecutedMessage, OrderExecutedPriceMessage, OrderReplaceMessage)
    from meatpy.lob import LimitOrderBook

    # MeatPy's own hook: do not buffer execution-priority warnings (non-front executions are
    # legitimate in ITCH); the book effect is identical (execute_trade_price fallback).
    LimitOrderBook.skip_exception = lambda self, e: True

    msg, book = load_ours(d, sym, levels)
    idx = our_index(msg, include_p=False)
    y, m, dd = map(int, day.split("-"))
    proc = ITCH50MarketProcessor(sym, datetime.datetime(y, m, dd))
    inst = f"{sym:<8}".encode()
    refs = np.empty((1 << 16, 4 * levels), dtype=np.int64)
    times = np.empty(1 << 16, dtype=np.int64)
    nref = 0
    book_types = (AddOrderMessage, AddOrderMPIDMessage, OrderCancelMessage, OrderDeleteMessage,
                  OrderExecutedMessage, OrderExecutedPriceMessage, OrderReplaceMessage)
    with ITCH50MessageReader(filt) as reader:
        for message in reader:
            touches = False
            if isinstance(message, (AddOrderMessage, AddOrderMPIDMessage)):
                touches = message.stock == inst
            elif isinstance(message, OrderReplaceMessage):
                touches = message.original_ref in proc._order_refs
            elif isinstance(message, book_types):
                touches = message.order_ref in proc._order_refs
            proc.process_message(message)
            if touches:
                lob = proc.current_lob
                if nref == len(refs):
                    refs = np.resize(refs, (2 * len(refs), 4 * levels))
                    times = np.resize(times, 2 * len(times))
                row = refs[nref]
                row[0::4] = ASK_DUMMY
                row[1::4] = 0
                row[2::4] = BID_DUMMY
                row[3::4] = 0
                for l, lv in enumerate(lob.get_ask_levels(levels)):
                    row[4 * l] = int(lv.price)
                    row[4 * l + 1] = int(lv.volume)
                for l, lv in enumerate(lob.get_bid_levels(levels)):
                    row[4 * l + 2] = int(lv.price)
                    row[4 * l + 3] = int(lv.volume)
                times[nref] = int(message.timestamp)
                nref += 1
    return report("meatpy", idx, msg, book, refs[:nref], times[:nref], levels)


def run_martinobdl(d, sym, csv_path, levels):
    msg, book = load_ours(d, sym, levels)
    idx = our_index(msg, include_p=True)
    import pandas as pd
    df = pd.read_csv(csv_path)
    nlev = (df.shape[1] - 1) // 4
    assert nlev >= levels, (nlev, levels)
    times = df.iloc[:, 0].to_numpy(dtype=np.int64)
    refs = np.empty((len(df), 4 * levels), dtype=np.int64)
    for l in range(levels):
        bp, bv, ap, av = (df.iloc[:, 1 + 4 * l + j] for j in range(4))
        refs[:, 4 * l] = np.where(ap.isna(), ASK_DUMMY, np.round(ap.fillna(0).to_numpy(float) * 10000)).astype(np.int64)
        refs[:, 4 * l + 1] = av.fillna(0).to_numpy(np.int64)
        refs[:, 4 * l + 2] = np.where(bp.isna(), BID_DUMMY, np.round(bp.fillna(0).to_numpy(float) * 10000)).astype(np.int64)
        refs[:, 4 * l + 3] = bv.fillna(0).to_numpy(np.int64)
    # martinobdl stores prices as double dollars and prints them with the default ostream
    # precision (6 significant digits), so a price with more digits (e.g. a $199,999.99 stub
    # quote) is printed rounded. Compare our books through the same formatting.
    ours = np.asarray(book).copy()
    pc = np.r_[0:4 * levels:2]
    pv = ours[:, pc]
    real = (pv != ASK_DUMMY) & (pv != BID_DUMMY)
    if real.any():
        u, inv = np.unique(pv[real], return_inverse=True)
        mapped = np.array([round(float(f"{x / 10000.0:.6g}") * 10000) for x in u], dtype=np.int64)
        pv[real] = mapped[inv]
    ours[:, pc] = pv
    return report("martinobdl", idx, msg, ours, refs, times, levels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["meatpy", "martinobdl"])
    ap.add_argument("dir")
    ap.add_argument("sym")
    ap.add_argument("rest", nargs="+")
    ap.add_argument("--levels", type=int, default=10)
    a = ap.parse_args()
    if a.which == "meatpy":
        ok = run_meatpy(a.dir, a.sym, a.rest[0], a.rest[1], a.levels)
    else:
        ok = run_martinobdl(a.dir, a.sym, a.rest[0], a.levels)
    sys.exit(0 if ok else 1)
