"""LOBS5 arm (Nagy et al., ICAIF 2023, arXiv 2309.00638).

Port of peernagy/LOBS5 @ 40e45cff3e681062c43a6ee13ba2580087e6de7d (MIT). The upstream checkout is
imported read-only from  $LOB_UPSTREAM/lobs5  (only lob/, s5/ and the top-level .py files).
What is imported (not copied): lob.encoding (Vocab, decode_msg, decode_time), lob.init_train
(init_train_state), lob.train_helpers (create_train_state, train_step, update_learning_rate_per_step,
linear_warmup, cosine_annealing), lob.validation_helpers (syntax_validation_matrix,
append_hid_msg), lob.inference_no_errcorr (_make_generate_token_scannable -> _generate_token,
_add_time_tokens, TIME_START_I/TIME_END_I), preproc.transform_L2_state, s5.* (the model).

Ported to numpy (upstream does these in pandas/jax over LOBSTER csv files; checked equal on real
rows, see PROVENANCE.md): Message_Tokenizer.preproc + _add_orig_msg_features (lob/encoding.py),
encode_msg (lob/encoding.py), process_book_files(use_raw_book_repr=True) (preproc.py),
LOBSTER_Dataset.causal_mask + epoch sampling (lob/lobster_dataloader.py), the epoch/LR loop of
lob/train.py, and the message->simulator step of inference_no_errcorr._generate_msg/get_sim_msg
(the trusted engine replaces JAX-LOB; JAX-LOB's lenient unmatched cancel stays in-method as
CANCEL_LEVEL). Every deviation is listed in PROVENANCE.md.

Config: ICAIF 6.3M model (bin/run_experiments/run_lobster.sh / run_lobster_medium.sh): d_model 128,
6 fused layers, 2 message layers, 1+1 book layers, P=256, 8 blocks, bidirectional, batchnorm,
half_glu1, ssm_lr 5e-4, wd 0.05, global batch 32 (medium), causal masking, 500-message context,
book volume image of 500 ticks. One pooled model across tickers and eras.
"""
from __future__ import annotations
# release-harness declarations (read by AST, see the task's edits/run_task.py)
LOBGEN_INTERPRETER = "jax"
LOBGEN_GUARD_ONE_REPLICA = True

import json
import os
import zlib
import sys
import threading
import time
import queue
from argparse import Namespace
from types import ModuleType

import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

# --------------------------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------------------------
NS = 1_000_000_000
N_MSG = 500                    # msg_seq_len
MSG_LEN = 22                   # Message_Tokenizer.MSG_LEN
SEQ_LEN = N_MSG * MSG_LEN      # 11,000 tokens
BOOK_DEPTH = 500               # book_depth / n_vol_series
BOOK_DIM = BOOK_DEPTH + 1      # 501
TICK = 100                     # upstream hard-codes tick_size=100 (preproc, transform_L2_state, inference)
L2_STATE_N = 20                # inference_no_errcorr.l2_state_n (book levels fed back during generation)
SESSION_START_S = 34200        # LOBSTER files start at 09:30:00
ASK_DUMMY = 9999999999
BID_DUMMY = -9999999999
NA_VAL = -9999                 # lob.encoding.NA_VAL
MASK_VAL, HIDDEN_VAL = -10000, -20000
MASK_TOK, HIDDEN_TOK, NA_TOK = 0, 1, 2
# int32 images of the LOBSTER dummies: upstream feeds the int64 csv book through jnp (x64 off), so
# 9999999999 wraps to 1410065407 and -9999999999 to -1410065407; both index outside the volume image.
ASK_DUMMY_32 = int(np.int64(ASK_DUMMY).astype(np.int32))
BID_DUMMY_32 = int(np.int64(BID_DUMMY).astype(np.int32))

# run_train.py defaults overridden by bin/run_experiments/run_lobster_medium.sh (= run_lobster.sh up to
# bsz / num_devices / data dir).
LOBS5_ARGS = dict(
    C_init="trunc_standard_normal", prenorm=True, batchnorm=True, bidirectional=True,
    blocks=8, bsz=32, d_model=128, clip_eigs=True, activation_fn="half_glu1", dt_global=False,
    epochs=100, jax_seed=42, lr_factor=1, n_layers=6, opt_config="standard", p_dropout=0.0,
    ssm_lr_base=0.0005, ssm_size_base=256, warmup_end=1, weight_decay=0.05, msg_seq_len=500,
    use_book_data=True, use_simple_book=False, book_transform=True, masking="causal",
    num_devices=1,
    # run_train.py defaults not overridden by the script
    n_message_layers=2, n_book_pre_layers=1, n_book_post_layers=1, discretization="zoh",
    mode="pool", conj_sym=True, dt_min=0.001, dt_max=0.1, bn_momentum=0.95, lr_min=0.0,
    cosine_anneal=True, book_depth=500,
)
GEN_UNROLL_CACHED = 17         # token-loop unroll when a compile cache exists (fewer launches; ~90 s compile)
MAX_ROUNDS = 16                # generation rounds per propose call (see Generator.propose)
NOOP_BUDGET = 4                # messages per target row before unfilled executions count as rejects
ACTION_FACTOR = 4              # api: at most 4*max_rows actions per stream per call
WARM_SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256)  # every batch shape sampling uses
CACHE_DIR = "jax_cache"        # persistent XLA compilation cache, written during fit, read by sampling
CKPT_FILE = "lobs5_state.msgpack"
META_FILE = "lobs5_meta.json"

# token layout (Message_Tokenizer.TOK_LENS = 1,1,2,1,1,3,2,3,2,1,2,3)
FIELD_START = (0, 1, 2, 4, 5, 6, 9, 11, 14, 16, 17, 19)
FIELD_END = (1, 2, 4, 5, 6, 9, 11, 14, 16, 17, 19, 22)


# --------------------------------------------------------------------------------------------
# upstream import
# --------------------------------------------------------------------------------------------
_UP = None


def _upstream_root():
    base = os.environ.get("LOB_UPSTREAM", "/opt/upstream")
    return os.path.join(base, "lobs5")


def _up():
    """Import the upstream modules once. lob.inference_no_errcorr imports AlphaTrade's JAX-LOB at
    module level (JAXLOB_Configuration, OrderBook, LobState, JaxOrderBookArrays); none of it is used
    on the token path, and the commit's submodule pin 469e515a lacks JAXLOB_Configuration, so those
    names are stubbed unless a real gymnax_exchange is importable."""
    global _UP
    if _UP is not None:
        return _UP
    root = _upstream_root()
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from gymnax_exchange.jaxob.jaxob_config import JAXLOB_Configuration  # noqa: F401
        import gymnax_exchange.jaxob.jorderbook  # noqa: F401
    except Exception:
        for name in ["gymnax_exchange", "gymnax_exchange.jaxob", "gymnax_exchange.jaxob.jaxob_config",
                     "gymnax_exchange.jaxob.jorderbook", "gymnax_exchange.jaxob.JaxOrderBookArrays"]:
            sys.modules[name] = ModuleType(name)
        sys.modules["gymnax_exchange.jaxob.jaxob_config"].JAXLOB_Configuration = object
        sys.modules["gymnax_exchange.jaxob.jorderbook"].OrderBook = object
        sys.modules["gymnax_exchange.jaxob.jorderbook"].LobState = object
    import jax  # noqa: F401
    import lob.encoding as encoding
    import lob.validation_helpers as valh
    import lob.train_helpers as th
    import lob.init_train as init_train
    import lob.inference_no_errcorr as inf
    import lob.lob_seq_model as lsm
    import preproc
    import s5.ssm as s5ssm
    import s5.ssm_init as s5init
    _UP = Namespace(encoding=encoding, valh=valh, th=th, init_train=init_train, inf=inf, lsm=lsm,
                    preproc=preproc, s5ssm=s5ssm, s5init=s5init)
    return _UP


_ENC = None


def _enc_tables():
    """Vocab().ENCODING as numpy (keys, values) per field."""
    global _ENC
    if _ENC is None:
        root = _upstream_root()
        if root not in sys.path:
            sys.path.insert(0, root)
        from lob.encoding import Vocab
        v = Vocab()
        _ENC = {k: (np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
                for k, (a, b) in v.ENCODING.items()}
        _ENC["_n"] = len(v)
    return _ENC


# --------------------------------------------------------------------------------------------
# numpy ports of the upstream preprocessing (checked bit-equal against upstream, PROVENANCE.md)
# --------------------------------------------------------------------------------------------
def _ffill(x):
    ok = ~np.isnan(x)
    idx = np.where(ok, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    return x[idx]


def lobs5_proc(t, typ, oid, size, price, direction, books40):
    """Message_Tokenizer.preproc + _add_orig_msg_features (lob/encoding.py:368-471) on rows already
    restricted to event types 1-4 (one LOBSTER 'file'). Books are the LOBSTER book AFTER each row.
    Returns int64 [n-1, 14] = (order_id, event_type, direction, price_abs, price, size, delta_t_s,
    delta_t_ns, time_s, time_ns, price_ref, size_ref, time_s_ref, time_ns_ref) for rows 1..n-1."""
    t = np.asarray(t, np.int64)
    n = len(t)
    dt = np.zeros(n, np.int64)
    dt[1:] = t[1:] - t[:-1]
    sz = np.minimum(np.asarray(size, np.int64), 9999)
    mid = (np.asarray(books40[:, 0], np.float64) + np.asarray(books40[:, 2], np.float64)) / 2
    pref = np.full(n, np.nan)
    pref[1:] = np.floor(mid[:-1] / TICK) * TICK
    prel = np.clip(np.asarray(price, np.float64) - pref, -99900, 99900) / 100
    out = np.empty((n - 1, 14), np.int64)
    out[:, 0] = oid[1:]
    out[:, 1] = typ[1:]
    out[:, 2] = ((np.asarray(direction[1:], np.int64) + 1) // 2)
    out[:, 3] = price[1:]
    out[:, 4] = np.trunc(prel[1:]).astype(np.int64)
    out[:, 5] = sz[1:]
    out[:, 6] = dt[1:] // NS
    out[:, 7] = dt[1:] % NS
    out[:, 8] = t[1:] // NS
    out[:, 9] = t[1:] % NS
    out[:, 10:14] = NA_VAL
    # original-message features: left merge of types 2/3/4 onto the type-1 row with the same id
    ptyp = out[:, 1]
    adds = np.nonzero(ptyp == 1)[0]
    mods = np.nonzero((ptyp >= 2) & (ptyp <= 4))[0]
    if len(adds) and len(mods):
        aid = out[adds, 0]
        order = np.argsort(aid, kind="stable")
        sid = aid[order]
        pos = np.searchsorted(sid, out[mods, 0])
        pos_c = np.minimum(pos, len(sid) - 1)
        hit = (pos < len(sid)) & (sid[pos_c] == out[mods, 0])
        src = adds[order[pos_c[hit]]]
        dst = mods[hit]
        out[dst, 10] = out[src, 4]
        out[dst, 11] = out[src, 5]
        out[dst, 12] = out[src, 8]
        out[dst, 13] = out[src, 9]
    return out


def lobs5_proc_tail(t, typ, oid, size, price, direction, book_rows, n_tail):
    """The last n_tail rows of lobs5_proc(...) (rows n-n_tail..n-1, n_tail <= n-1), reading only the
    book rows they need (book_rows(idx) -> [len(idx), 40]): the row before each message and the row
    before each referenced add. Bit-equal to lobs5_proc(...)[-n_tail:] (checked)."""
    t = np.asarray(t, np.int64)
    n = len(t)
    js = np.arange(n - n_tail, n)

    def rel(px, b):
        pr = np.floor(((b[:, 0].astype(np.float64) + b[:, 2]) / 2) / TICK) * TICK
        return np.trunc(np.clip(np.asarray(px, np.float64) - pr, -99900, 99900) / 100).astype(np.int64)

    out = np.empty((n_tail, 14), np.int64)
    out[:, 0] = oid[js]
    out[:, 1] = typ[js]
    out[:, 2] = (np.asarray(direction[js], np.int64) + 1) // 2
    out[:, 3] = price[js]
    out[:, 4] = rel(price[js], np.asarray(book_rows(js - 1)))
    out[:, 5] = np.minimum(np.asarray(size[js], np.int64), 9999)
    dt = t[js] - t[js - 1]
    out[:, 6] = dt // NS
    out[:, 7] = dt % NS
    out[:, 8] = t[js] // NS
    out[:, 9] = t[js] % NS
    out[:, 10:14] = NA_VAL
    mods = np.nonzero((out[:, 1] >= 2) & (out[:, 1] <= 4))[0]
    adds = np.nonzero(np.asarray(typ[1:]) == 1)[0] + 1  # the merge sees proc rows only (row >= 1)
    if len(adds) and len(mods):
        aid = np.asarray(oid)[adds]
        order = np.argsort(aid, kind="stable")
        sid = aid[order]
        pos = np.searchsorted(sid, out[mods, 0])
        pos_c = np.minimum(pos, len(sid) - 1)
        hit = (pos < len(sid)) & (sid[pos_c] == out[mods, 0])
        k = adds[order[pos_c[hit]]]
        dst = mods[hit]
        out[dst, 10] = rel(price[k], np.asarray(book_rows(k - 1)))
        out[dst, 11] = np.minimum(np.asarray(size[k], np.int64), 9999)
        out[dst, 12] = t[k] // NS
        out[dst, 13] = t[k] % NS
    return out


def lobs5_book(books40, price_offset=0):
    """process_book_files(use_raw_book_repr=True) (preproc.py:181-238): prepend the change of the
    mid price (rounded to the nearest 100, ffilled through empty sides) in ticks (preproc.py:179-187). Returns int32
    [n, 41] with the int64->int32 wrap of upstream's jnp conversion. `price_offset` is added before
    the round-half-even step so a relative frame reproduces absolute-frame rounding."""
    ba = np.asarray(books40[:, 0], np.float64)
    bb = np.asarray(books40[:, 2], np.float64)
    ba[ba == ASK_DUMMY] = np.nan
    bb[bb == BID_DUMMY] = np.nan
    ba, bb = _ffill(ba), _ffill(bb)
    pr = np.round((ba + bb) / 2 + price_offset, -2)
    pr = np.nan_to_num(pr, nan=0.0)
    md = np.zeros(len(pr), np.float64)
    md[1:] = np.diff(pr / 100)
    out = np.empty((len(pr), 41), np.int64)
    out[:, 0] = np.trunc(md).astype(np.int64)
    out[:, 1:] = books40
    return out.astype(np.int32)


def _enc(field, x):
    ks, vs = _enc_tables()[field]
    i = np.searchsorted(ks, x)
    return vs[np.minimum(i, len(ks) - 1)]  # jnp gather clamps out-of-range indices


def _special(x):
    return (x == MASK_VAL) | (x == HIDDEN_VAL) | (x == NA_VAL)


def _split_signed(x):
    """split_field(x, 1, 3, True): (sign with 0 -> -1, |x| mod 1000); specials tiled."""
    sp = _special(x)
    s = np.sign(x)
    s = np.where(s == 0, -1, s)
    d = np.abs(x) % 1000
    return np.where(sp, x, s), np.where(sp, x, d)


def _split(x, n):
    """split_field(x, n, 3, False): n base-1000 digits, most significant first."""
    sp = _special(x)
    ex = 1000 ** np.arange(n - 1, -1, -1, dtype=np.int64)
    d = (np.abs(x)[:, None] // ex) % 1000
    return np.where(sp[:, None], x[:, None], d)


def lobs5_encode(proc):
    """encode_msg / encode_msgs / encode_time (lob/encoding.py:81-141): [m, 14] -> [m, 22] tokens."""
    p = np.asarray(proc, np.int64)
    m = len(p)
    tok = np.empty((m, MSG_LEN), np.int64)
    tok[:, 0] = _enc("event_type", p[:, 1])
    tok[:, 1] = _enc("direction", p[:, 2])
    s, d = _split_signed(p[:, 4])
    tok[:, 2] = _enc("sign", s)
    tok[:, 3] = _enc("price", d)
    tok[:, 4] = _enc("size", p[:, 5])
    tc = np.concatenate([p[:, 6:7], _split(p[:, 7], 3), _split(p[:, 8], 2), _split(p[:, 9], 3)], 1)
    tok[:, 5:14] = _enc("time", tc)
    s, d = _split_signed(p[:, 10])
    tok[:, 14] = _enc("sign", s)
    tok[:, 15] = _enc("price", d)
    tok[:, 16] = _enc("size", p[:, 11])
    tok[:, 17:22] = _enc("time", np.concatenate([_split(p[:, 12], 2), _split(p[:, 13], 3)], 1))
    return tok


def causal_mask_last(seq_last, rng):
    """LOBSTER_Dataset.causal_mask (lob/lobster_dataloader.py:122-147) with
    _select_sequential_causal_mask_no_time (:184-199): one MSK token in the last message (the target), the
    rest of its field and every later field HID. Modifies seq_last [22] in place, returns y."""
    f = int(rng.integers(0, 11))
    if f == 6:
        f += 2
    elif f >= 7:
        f += 1
    i = int(rng.integers(FIELD_START[f], FIELD_END[f]))
    y = int(seq_last[i])
    seq_last[i] = MASK_TOK
    seq_last[i + 1:] = HIDDEN_TOK
    return y


# --------------------------------------------------------------------------------------------
# model construction (glue of lob/init_train.py:init_train_state without the param init)
# --------------------------------------------------------------------------------------------
def syntax_mask_np():
    """numpy port of lob/validation_helpers.py:26 syntax_validation_matrix (the eager jnp original
    issues ~10^5 tiny device ops: ~50 s per process). Bit-equal (checks/t_syntax_mask.py)."""
    up = _up()
    MT = up.encoding.Message_Tokenizer
    E = _enc_tables()
    V = E["_n"]
    mask = np.zeros((int(MT.MSG_LEN), V), dtype=bool)
    for i in range(int(MT.MSG_LEN)):
        field = MT.get_field_from_idx(i)[0]
        mask[i, E[MT.FIELD_ENC_TYPES[field]][1]] = True
    for f in ("price", "price_ref"):
        i = FIELD_START[MT.FIELD_I[f]]
        row = np.zeros(V, dtype=bool)
        row[_enc("sign", np.array([1, -1]))] = True
        mask[i] = row
    mask[:, [MASK_TOK, HIDDEN_TOK, NA_TOK]] = False
    mask[int(MT.NEW_MSG_LEN):, NA_TOK] = True
    return mask


def _model_cls(args):
    up = _up()
    import jax.numpy as jnp
    from jax.scipy.linalg import block_diag
    ssm_size = args.ssm_size_base
    block_size = int(ssm_size / args.blocks)
    Lambda, _, B, V, B_orig = up.s5init.make_DPLR_HiPPO(block_size)
    if args.conj_sym:
        block_size = block_size // 2
        ssm_size = ssm_size // 2
    Lambda = Lambda[:block_size]
    V = V[:, :block_size]
    Vc = V.conj().T
    Lambda = (Lambda * jnp.ones((args.blocks, block_size))).ravel()
    V = block_diag(*([V] * args.blocks))
    Vinv = block_diag(*([Vc] * args.blocks))
    ssm_init_fn = up.s5ssm.init_S5SSM(
        H=args.d_model, P=ssm_size, Lambda_re_init=Lambda.real, Lambda_im_init=Lambda.imag,
        V=V, Vinv=Vinv, C_init=args.C_init, discretization=args.discretization,
        dt_min=args.dt_min, dt_max=args.dt_max, conj_sym=args.conj_sym, clip_eigs=args.clip_eigs,
        bidirectional=args.bidirectional)
    from functools import partial
    return partial(
        up.lsm.BatchFullLobPredModel, ssm=ssm_init_fn, d_output=_enc_tables()["_n"],
        d_model=args.d_model, d_book=BOOK_DIM, n_message_layers=args.n_message_layers,
        n_fused_layers=args.n_layers, n_book_pre_layers=args.n_book_pre_layers,
        n_book_post_layers=args.n_book_post_layers, activation=args.activation_fn,
        dropout=args.p_dropout, mode=args.mode, prenorm=args.prenorm, batchnorm=args.batchnorm,
        bn_momentum=args.bn_momentum)


def _infer_state_cls():
    """(params, batch_stats) pytree read by valh.predict. A namedtuple, not a dataclass: the driver
    loads this file under a module name that is not in sys.modules, which dataclasses require."""
    from collections import namedtuple
    return namedtuple("InferState", ["params", "batch_stats"])


# --------------------------------------------------------------------------------------------
# fit-side data preparation
# --------------------------------------------------------------------------------------------
_PREP_TRAIN = None
_PREP_DIR = None


def _prep_one(job):
    """One ticker-day -> scratch/<day>_<token>.tok.npy (int16 [n-1, 22]) and .book.npy
    (int32 [n, 41]); the 'file' is the LOBSTER session [09:30, close) restricted to types 1-4."""
    day, tok = job
    train = _PREP_TRAIN
    base = os.path.join(_PREP_DIR, f"{day}_{tok}")
    if os.path.exists(base + ".book.npy") and os.path.exists(base + ".tok.npy"):
        return job, int(np.load(base + ".tok.npy", mmap_mode="r").shape[0])
    try:
        meta = train.meta(day, tok)
        close_s = int(meta.get("close_s", 57600))
        rows = train.rows(day, tok)
        typ = np.asarray(rows[:, 1])
        tt = np.asarray(rows[:, 0])
        sel = np.nonzero((typ >= 1) & (typ <= 4) & (tt >= SESSION_START_S * NS) & (tt < close_s * NS))[0]
        if len(sel) < N_MSG + 2:
            return job, 0
        r = np.asarray(rows[sel])
        b = np.asarray(train.books(day, tok)[sel])
        proc = lobs5_proc(r[:, 0], r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5], b)
        toks = lobs5_encode(proc).astype(np.int16)
        bk = lobs5_book(b)
        np.save(base + ".book.npy.tmp.npy", bk)
        np.save(base + ".tok.npy.tmp.npy", toks)
        os.replace(base + ".book.npy.tmp.npy", base + ".book.npy")
        os.replace(base + ".tok.npy.tmp.npy", base + ".tok.npy")
        return job, int(len(toks))
    except Exception as e:  # a broken ticker-day is skipped, not fatal
        print(f"[lobs5] prep {day}/{tok} failed: {e!r}", flush=True)
        return job, 0


def _prepare_data(train, out_dir, meter, n_workers):
    global _PREP_TRAIN, _PREP_DIR
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(d, t) for d, _era in train.days() for t in train.tickers(d)]
    _PREP_TRAIN, _PREP_DIR = train, out_dir
    res = []
    t0 = time.time()
    if n_workers > 1:
        # fork workers pulling from a queue: nothing but (day, token) tuples is pickled (the
        # driver loads this file under a module name pickle cannot import, so no Pool.imap)
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        jq, rq = ctx.Queue(), ctx.Queue()
        for j in jobs:
            jq.put(j)
        for _ in range(n_workers):
            jq.put(None)

        def worker():
            while True:
                j = jq.get()
                if j is None:
                    break
                rq.put(_prep_one(j))

        procs = [ctx.Process(target=worker, daemon=True) for _ in range(n_workers)]
        for pr in procs:
            pr.start()
        while len(res) < len(jobs):
            try:
                res.append(rq.get(timeout=5.0))
            except queue.Empty:
                if not any(pr.is_alive() for pr in procs):
                    break
            if meter.remaining() < 600:
                print("[lobs5] stopping data prep early (budget)", flush=True)
                break
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
    else:
        for j in jobs:
            res.append(_prep_one(j))
            if meter.remaining() < 600:
                break
    files = sorted((os.path.join(out_dir, f"{d}_{t}"), n) for (d, t), n in res if n >= N_MSG + 1)
    print(f"[lobs5] data prep: {len(files)} ticker-days, {sum(n for _, n in files):,} messages, "
          f"{time.time() - t0:.0f}s", flush=True)
    return files


class _Batcher:
    """Upstream LOBSTER_Dataset + DataLoader(shuffle=True, drop_last=True): per epoch every file
    gets a random offset in [0, 500) and is cut into non-overlapping 500-message windows; windows
    are shuffled; each window's last message gets the causal mask. Runs in background threads."""

    def __init__(self, files, bsz, seed, n_threads=3, depth=16):
        self.toks = [np.load(f + ".tok.npy", mmap_mode="r") for f, _ in files]
        self.books = [np.load(f + ".book.npy", mmap_mode="r") for f, _ in files]
        self.bsz = bsz
        self.rng = np.random.default_rng(seed)
        self.q = queue.Queue(maxsize=depth)
        self.stop = False
        self.epoch = 0
        self._idx_lock = threading.Lock()
        self._windows = np.zeros((0, 2), np.int64)
        self._pos = 0
        self.steps_per_epoch = sum((len(t) - 250) // N_MSG for t in self.toks) // bsz
        self.threads = [threading.Thread(target=self._run, args=(seed * 1000 + k,), daemon=True)
                        for k in range(n_threads)]
        for th in self.threads:
            th.start()

    def _new_epoch(self):
        w = []
        for fi, t in enumerate(self.toks):
            off = int(self.rng.integers(0, N_MSG))
            k = (len(t) - off) // N_MSG
            if k > 0:
                w.append(np.stack([np.full(k, fi), off + N_MSG * np.arange(k)], 1))
        w = np.concatenate(w)
        self.rng.shuffle(w)
        self._windows, self._pos = w, 0
        self.epoch += 1

    def _take(self):
        with self._idx_lock:
            if self._pos + self.bsz > len(self._windows):
                self._new_epoch()
            sel = self._windows[self._pos:self._pos + self.bsz]
            self._pos += self.bsz
            return sel

    def _run(self, seed):
        rng = np.random.default_rng(seed)
        while not self.stop:
            sel = self._take()
            m = np.empty((self.bsz, N_MSG, MSG_LEN), np.int32)
            bk = np.empty((self.bsz, N_MSG, 41), np.int32)
            y = np.empty(self.bsz, np.int32)
            for j, (fi, s) in enumerate(sel):
                m[j] = self.toks[fi][s:s + N_MSG]
                bk[j] = self.books[fi][s:s + N_MSG]
                y[j] = causal_mask_last(m[j, -1], rng)
            item = (m.reshape(self.bsz, SEQ_LEN), y, bk)
            while not self.stop:
                try:
                    self.q.put(item, timeout=1.0)
                    break
                except queue.Full:
                    pass

    def get(self):
        return self.q.get()

    def close(self):
        self.stop = True


# --------------------------------------------------------------------------------------------
# per-stream sampling state
# --------------------------------------------------------------------------------------------
class _Stream:
    __slots__ = ("m_seq", "b_raw", "p_mid", "t0", "t_last", "n_gen", "seed", "target", "held", "fail_run", "mirror", "tidx_t", "tidx_id", "new_adds", "n_seen",
                 "pending", "pending_t", "fallback")


class _L3Mirror:
    """The stream's resting orders, kept from the cut's L3 plus every row the engine emitted (the
    same replay the engine does), so level queries do not rebuild the whole book through
    BookView.l3(). Levels keep time priority (insertion order), as the engine's queues do."""
    __slots__ = ("o", "lv", "n_side")

    def __init__(self, l3):
        self.o = {}
        self.lv = {}
        self.n_side = {1: 0, -1: 0}
        for oid, side, price, size in np.asarray(l3, np.int64).reshape(-1, 4):
            self._add(int(oid), int(side), int(price), int(size))

    def _add(self, oid, side, price, size):
        self.o[oid] = [side, price, size]
        self.lv.setdefault((side, price), {})[oid] = None
        self.n_side[side] += 1

    def _remove(self, oid):
        side, price, _ = self.o.pop(oid)
        q = self.lv[(side, price)]
        del q[oid]
        if not q:
            del self.lv[(side, price)]
        self.n_side[side] -= 1

    def apply(self, rows):
        for t, typ, oid, size, price, side in rows:
            typ, oid = int(typ), int(oid)
            if typ == 1:
                self._add(oid, int(side), int(price), int(size))
            elif typ in (2, 4):
                o = self.o.get(oid)
                if o is not None:
                    o[2] -= int(size)
                    if o[2] <= 0:
                        self._remove(oid)
            elif typ == 3:
                if oid in self.o:
                    self._remove(oid)

    def level(self, side, price):
        """[(id, size)] at (side, price) in time priority."""
        q = self.lv.get((side, price))
        return [] if not q else [(oid, self.o[oid][2]) for oid in q]

    def side_volume(self, side, price=None):
        """Total resting volume of `side` (at prices an opposite aggressor limited at `price` takes)."""
        tot = 0
        for (sd, p), q in self.lv.items():
            if sd != side or (price is not None and (p < price if side > 0 else p > price)):
                continue
            tot += sum(self.o[oid][2] for oid in q)
        return tot


def _pad_book(b41):
    """[k, 41] -> [k, 1 + 4*L2_STATE_N] with empty levels as the wrapped LOBSTER dummies."""
    k = len(b41)
    out = np.zeros((k, 1 + 4 * L2_STATE_N), np.int32)
    out[:, 1::4] = ASK_DUMMY_32
    out[:, 3::4] = BID_DUMMY_32
    out[:, :41] = b41
    return out


def _wrap32(x):
    return np.asarray(x, np.int64).astype(np.int32)


def _price_parity_offset(ctx):
    """P0 is a multiple of the tick, so floor-based quantities are frame-invariant; only the
    round-half-even mid of process_book needs the parity of P0/100, given by Context.p0_mod_100
    (mid_mod_100 is a fallback for harnesses without it; ambiguous when the cut mid is on a half
    tick)."""
    p0m = getattr(ctx, "p0_mod_100", None)
    if p0m is not None:
        return TICK * (int(p0m) % 2)
    try:
        b = ctx.books[-1]
        mid_rel = (int(b[0]) + int(b[2])) / 2.0
        k = int(round(mid_rel / TICK))
        return TICK * ((int(ctx.mid_mod_100) - k) % 2)
    except Exception:
        return 0


class _BookWindow:
    """Books of hist rows [i0, n) indexed by hist-row index (rebuilt by Context.history)."""

    def __init__(self, books, offset):
        self.b = books
        self.off = offset

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        if idx.size and idx.min() < self.off:
            raise IndexError("book row before the fetched window")
        return np.asarray(self.b[idx - self.off])


def _hist_rows(ctx, since):
    """Same-day rows from `since` seconds before the cut, and their books when they come together
    (older harness); with Context.history_rows no books are built (None)."""
    if hasattr(ctx, "history_rows"):
        try:
            return np.asarray(ctx.history_rows(since_s=since), np.int64), None
        except TypeError:
            pass
    try:
        hr, hb = ctx.history(since_s=since) if since is not None else ctx.history()
    except TypeError:
        hr, hb = ctx.history()
    return np.asarray(hr, np.int64), hb


def _book_window(ctx, hr, i0):
    """Books for hist rows i0.. (hr ends at the cut; history(since_s) returns a suffix of it)."""
    since = max(0.0, -float(hr[i0, 0]) / NS) + 1e-3
    wr, wb = ctx.history(since_s=since)
    off = len(hr) - len(wr)
    if off > i0:  # rounding left the window short: take everything
        wr, wb = ctx.history(since_s=since + 1.0)
        off = len(hr) - len(wr)
    return _BookWindow(wb, off)


def _init_stream_template(ctx):
    """Context -> (tokens [500,22], book rows [500,81], p_mid, t0_abs, time index, fallback flag).
    The LOBS5 input is built exactly as generate_data.py's dataset would for a LOBSTER file of
    this session: the last 500 type 1-4 messages before the cut, books after each of them."""
    t0 = int(round(float(ctx.tod_s) * NS))
    since = float(ctx.tod_s) - SESSION_START_S + 1.0  # only the session is needed (the 'file')
    hr, hb = _hist_rows(ctx, since if since > 0 else None)
    if np.sum((hr[:, 1] >= 1) & (hr[:, 1] <= 4) & (hr[:, 0] + t0 >= SESSION_START_S * NS)) < N_MSG + 1:
        hr, hb = _hist_rows(ctx, None)
    tabs = hr[:, 0] + t0
    typ = hr[:, 1]
    is14 = (typ >= 1) & (typ <= 4)
    sel = np.nonzero(is14 & (tabs >= SESSION_START_S * NS))[0]
    fallback = 0
    if len(sel) < N_MSG + 1:  # thin session before the cut: extend into pre-market rows
        sel = np.nonzero(is14)[0]
        fallback = 1
    r = hr[sel]
    off = _price_parity_offset(ctx)
    if len(sel) < N_MSG + 1:  # left-pad by repeating the first row (never seen in practice)
        if hb is None:
            hb = _book_window(ctx, hr, int(sel[0]) if len(sel) else 0)
        b = np.asarray(hb[sel], np.int64)
        pad = N_MSG + 1 - len(sel)
        r = np.concatenate([np.repeat(r[:1], pad, 0), r])
        b = np.concatenate([np.repeat(b[:1], pad, 0), b])
        fallback = 2
        proc = lobs5_proc(r[:, 0] + t0, r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5], b)[-N_MSG:]
        book = lobs5_book(b, price_offset=off)[-N_MSG:]
    else:
        if hb is None:
            # rows came without books (Context.history_rows): find the book rows the template reads
            # (dry run), then rebuild books only from the earliest of them to the cut
            need = [hr_idx[-(N_MSG + 1):] for hr_idx in (sel,)]

            def probe(idx):
                need.append(np.asarray(idx))
                return np.zeros((len(idx), 40), np.int64)
            lobs5_proc_tail(r[:, 0] + t0, r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5],
                            lambda idx: probe(sel[idx]), N_MSG)
            hb = _book_window(ctx, hr, int(np.concatenate(need).min()))
        proc = lobs5_proc_tail(r[:, 0] + t0, r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5],
                               lambda idx: hb[sel[idx]], N_MSG)
        win = np.asarray(hb[sel[-(N_MSG + 1):]], np.int64)
        if np.any(win[:, 0] == ASK_DUMMY) or np.any(win[:, 2] == BID_DUMMY):
            if isinstance(hb, _BookWindow):
                hb = _book_window(ctx, hr, int(sel[0]))
            win = np.asarray(hb[sel], np.int64)  # an empty side: the ffill may reach further back
        book = lobs5_book(win, price_offset=off)[-N_MSG:]
    toks = lobs5_encode(proc).astype(np.int32)
    bc = ctx.books[-1]
    ask, bid = int(bc[0]), int(bc[2])
    p_mid = (((ask + bid) // 2) // TICK) * TICK  # _get_safe_mid_price (both sides present at a cut)
    # add-time index of the orders resting at the cut (JAX-LOB get_order_at_time looks up by time)
    l3 = np.asarray(ctx.l3, np.int64).reshape(-1, 4)
    a1 = np.nonzero(typ == 1)[0]
    keep = a1[np.isin(hr[a1, 2], l3[:, 0])]
    order = np.argsort(tabs[keep], kind="stable")
    tidx_t = tabs[keep][order]
    tidx_id = hr[keep, 2][order]
    t_last = int(r[-1, 0]) + t0  # the last context message (the model's clock continues from it)
    return toks, _pad_book(book), p_mid, t0, tidx_t, tidx_id, fallback, t_last


def _enable_compile_cache(path):
    """Point JAX's persistent compilation cache at `path` (before anything compiles)."""
    import jax
    try:
        jax.config.update("jax_compilation_cache_dir", path)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
        # XLA's own autotune cache puts its directory into the compile options, i.e. into every
        # cache key, and sampling reads the cache from a private copy at another path
        jax.config.update("jax_persistent_cache_enable_xla_caches", "none")
    except Exception as e:  # an older/newer jax without these options: compile as usual
        print(f"[lobs5] compile cache unavailable: {e!r}", flush=True)


def _warm_compile_cache(ckpt_dir, device, deadline):
    """Fit-side helper run in a forked process before the parent initialises JAX: with only the
    sampling GPU type visible as one device (as a sampling child sees it), compile the sampling step
    for every batch shape into ckpt_dir/jax_cache. Only shapes matter (weights are arguments), so it
    runs on the init checkpoint while the parent trains."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    try:
        while not (os.path.exists(os.path.join(ckpt_dir, META_FILE))
                   and os.path.exists(os.path.join(ckpt_dir, CKPT_FILE))):
            if time.time() > deadline:
                return
            time.sleep(2.0)
        g = Generator(ckpt_dir)
        g._cache_write = True
        g._ensure_model()
        for B in WARM_SIZES:
            if time.time() > deadline:
                break
            t0 = time.time()
            m = np.zeros((B, SEQ_LEN), np.int32)
            b = np.zeros((B, N_MSG, 1 + 4 * L2_STATE_N), np.int32)
            keys = g._jkeys(np.zeros(B, np.uint32), np.zeros(B, np.uint32))
            out = g._jstep(g._tstate, m, b, keys)
            np.asarray(out[1])
            print(f"[lobs5] compile cache: batch {B} in {time.time() - t0:.0f}s", flush=True)
    except Exception as e:  # the cache is an optimisation only
        print(f"[lobs5] compile-cache warm-up failed: {e!r}", flush=True)


# --------------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------------
class Generator:
    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir
        self._model = None
        self._cache_write = False
        self._bucket = None
        self._base_seed = None
        self._templates = {}
        self._streams = {}
        self._stats = dict(calls=0, rows_proposed=0, by_type=[0, 0, 0, 0, 0], cancel_id=0,
                           cancel_level=0, cancel_level_large=0, cancel_unmatched=0,
                           time_clamped=0, ctx_fallback=0, noop_regen=0, noop_budget=0, ioc_nofill=0, ioc_partial=0, gen_s=0.0, host_s=0.0, init_s=0.0)

    # ------------------------------------------------------------------ fit
    def fit(self, train, meter, seed: int) -> None:
        t_start = time.time()
        os.makedirs(self.ckpt_dir, exist_ok=True)
        scratch = os.path.join(meter.scratch_dir, "lobs5_data")
        n_workers = int(os.environ.get("LOBS5_PREP_WORKERS", max(1, min(16, (os.cpu_count() or 4) // 2))))
        files = _prepare_data(train, scratch, meter, n_workers)  # before jax is initialised (fork)
        if not files:
            raise RuntimeError("LOBS5: no usable training data")

        warm_proc = None
        try:  # compile the sampling step for every batch shape while training runs (see helper)
            import multiprocessing as mp
            dev = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
            warm_proc = mp.get_context("fork").Process(
                target=_warm_compile_cache,
                args=(self.ckpt_dir, dev, time.time() + min(1800.0, max(0.0, meter.remaining() - 600))),
                daemon=True)
            warm_proc.start()
        except Exception as e:
            print(f"[lobs5] compile-cache warm-up not started: {e!r}", flush=True)

        up = _up()
        import jax
        import jax.numpy as jnp
        import flax
        from flax import jax_utils

        n_dev = jax.local_device_count()
        print(f"[lobs5] devices visible={n_dev} meter.n_gpus={meter.n_gpus}", flush=True)
        args = Namespace(**LOBS5_ARGS)
        args.num_devices = n_dev
        args.jax_seed = int(seed)
        assert args.bsz % n_dev == 0, (args.bsz, n_dev)
        b_dev = args.bsz // n_dev
        state, model_cls = up.init_train.init_train_state(
            args, n_classes=_enc_tables()["_n"], seq_len=SEQ_LEN, book_dim=BOOK_DIM,
            book_seq_len=N_MSG)
        n_params = int(sum(x.size for x in jax.tree_util.tree_leaves(
            jax.tree_util.tree_map(lambda x: x[0], state.params))))

        def save(step, extra):
            host = jax.device_get(jax.tree_util.tree_map(
                lambda x: x[0], {"params": state.params, "batch_stats": state.batch_stats}))
            blob = flax.serialization.msgpack_serialize(flax.serialization.to_state_dict(host))
            tmp = os.path.join(self.ckpt_dir, CKPT_FILE + ".tmp")
            with open(tmp, "wb") as f:
                f.write(blob)
            os.replace(tmp, os.path.join(self.ckpt_dir, CKPT_FILE))
            meta = dict(args=vars(args), step=int(step), n_params=n_params, **extra)
            tmp = os.path.join(self.ckpt_dir, META_FILE + ".tmp")
            with open(tmp, "w") as f:
                json.dump(meta, f, indent=1)
            os.replace(tmp, os.path.join(self.ckpt_dir, META_FILE))

        save(0, dict(note="init"))
        batcher = _Batcher(files, args.bsz, seed)
        p_book = jax.pmap(lambda bk: up.preproc.transform_L2_state(
            bk.reshape(-1, 41), BOOK_DEPTH, TICK).reshape(bk.shape[0], N_MSG, BOOK_DIM))
        devs = jax.local_devices()
        ts_m = jax.device_put_sharded([np.ones((b_dev, SEQ_LEN), np.float32)] * n_dev, devs)
        ts_b = jax.device_put_sharded([np.ones((b_dev, SEQ_LEN), np.float32)] * n_dev, devs)
        rng = jax.random.PRNGKey(int(seed))
        _, train_rng = jax.random.split(rng)

        def device_batch():
            m, y, bk = batcher.get()
            m = m.reshape(n_dev, b_dev, SEQ_LEN)
            y = y.reshape(n_dev, b_dev)
            img = p_book(bk.reshape(n_dev, b_dev, N_MSG, 41))
            return m, y, img

        # throughput probe (results discarded) to size the schedule to the budget
        t_c = time.time()
        for _ in range(3):
            m, y, img = device_batch()
            _s, loss = up.th.train_step(state, train_rng, (m, img), y, (ts_m, ts_b), True)
            jax.block_until_ready(loss)
        compile_s = time.time() - t_c
        t_c = time.time()
        n_probe = 20
        for _ in range(n_probe):
            m, y, img = device_batch()
            _s, loss = up.th.train_step(state, train_rng, (m, img), y, (ts_m, ts_b), True)
        jax.block_until_ready(loss)
        del _s
        step_s = (time.time() - t_c) / n_probe
        reserve = 150.0
        budget_steps = int(max(1.0, meter.remaining() - reserve) / step_s)
        total = max(100, min(budget_steps, args.epochs * batcher.steps_per_epoch))
        warm = max(1, int(round(total * args.warmup_end / args.epochs)))
        print(f"[lobs5] params={n_params:,} compile={compile_s:.0f}s step={step_s * 1e3:.1f}ms "
              f"steps/epoch={batcher.steps_per_epoch} planned_steps={total} warmup={warm} "
              f"remaining={meter.remaining():.0f}s", flush=True)

        ssm_lr = args.ssm_lr_base
        lr = args.lr_factor * ssm_lr
        step = 0
        losses = []
        last_ckpt = time.time()
        ckpt_every = float(os.environ.get("LOBS5_CKPT_EVERY_S", 900))
        t_log = time.time()
        t_win = None
        while step < total and meter.remaining() > reserve:
            if step < warm:
                decay_fn, end_step = up.th.linear_warmup, warm
            else:
                decay_fn, end_step = up.th.cosine_annealing, total - warm
            m, y, img = device_batch()
            train_rng, drop_rng = jax.random.split(train_rng)
            state, loss = up.th.train_step(state, drop_rng, (m, img), y, (ts_m, ts_b), True)
            lr_params = (decay_fn, ssm_lr, lr, step, end_step, args.opt_config, args.lr_min)
            state, step = up.th.update_learning_rate_per_step(lr_params, state)
            losses.append(loss)
            if step % 500 == 0:
                # re-plan the horizon from the recent step time (shrink only, so the cosine still
                # reaches lr_min before the cap when the host slows down)
                now = time.time()
                if t_win is not None:
                    recent = (now - t_win) / 500
                    new_total = step + int(max(0.0, meter.remaining() - reserve) / max(recent, 1e-4))
                    if new_total < total:
                        total = max(new_total, step + 1, warm + 1)
                t_win = now
            if time.time() - t_log > 60:
                ls = float(np.mean([float(x[0]) for x in losses[-200:]]))
                print(f"[lobs5] step {step}/{total} epoch {batcher.epoch} loss {ls:.4f} "
                      f"remaining {meter.remaining():.0f}s", flush=True)
                losses = losses[-200:]
                t_log = time.time()
            if time.time() - last_ckpt > ckpt_every:
                save(step, dict(planned_steps=total, epoch=batcher.epoch))
                last_ckpt = time.time()
        batcher.close()
        ls = float(np.mean([float(x[0]) for x in losses[-200:]])) if losses else float("nan")
        save(step, dict(planned_steps=total, epoch=batcher.epoch, final=True, loss_last200=ls,
                        fit_wall_s=time.time() - t_start, step_ms=step_s * 1e3))
        if warm_proc is not None and warm_proc.is_alive():
            warm_proc.join(timeout=max(1.0, meter.remaining() - 30))
        print(f"[lobs5] fit done: step {step}, loss {ls:.4f}, {time.time() - t_start:.0f}s", flush=True)

    # ------------------------------------------------------------------ sampling
    def _ensure_model(self):
        if self._model is not None:
            return
        t0 = time.time()
        cache = os.path.join(self.ckpt_dir, CACHE_DIR)
        # the unrolled token loop is faster at small batches but compiles for ~90 s per shape, so it
        # is used only when the shapes come precompiled from the fit (or are being compiled there)
        unroll = GEN_UNROLL_CACHED if (self._cache_write or os.path.isdir(cache)) else 1
        unroll = int(os.environ.get("LOBS5_UNROLL", unroll))
        if self._cache_write:
            os.makedirs(cache, exist_ok=True)
            _enable_compile_cache(cache)
        elif os.path.isdir(cache):
            # the checkpoint is read-only at sampling and JAX touches an access-time file next to
            # every entry it reads, so the (few MB) cache is read from a private writable copy
            try:
                import shutil
                import tempfile
                priv = os.path.join(tempfile.mkdtemp(prefix="lobs5_xla_"), CACHE_DIR)
                shutil.copytree(cache, priv)
                for root, dirs, files in os.walk(priv):
                    os.chmod(root, 0o700)
                    for fn in files:
                        os.chmod(os.path.join(root, fn), 0o600)
                _enable_compile_cache(priv)
            except Exception as e:
                print(f"[lobs5] compile cache not used: {e!r}", flush=True)
        up = _up()
        import jax
        import jax.numpy as jnp
        import flax
        with open(os.path.join(self.ckpt_dir, META_FILE)) as f:
            meta = json.load(f)
        args = Namespace(**meta["args"])
        with open(os.path.join(self.ckpt_dir, CKPT_FILE), "rb") as f:
            sd = flax.serialization.msgpack_restore(f.read())
        InferState = _infer_state_cls()
        tstate = InferState(params=jax.tree_util.tree_map(jnp.asarray, sd["params"]),
                            batch_stats=jax.tree_util.tree_map(jnp.asarray, sd["batch_stats"]))
        model = _model_cls(args)(training=False, step_rescale=1.0)
        encoder = up.encoding.Vocab().ENCODING
        inf, valh, encoding = up.inf, up.valh, up.encoding
        valid_mask_array = jnp.asarray(syntax_mask_np())
        ts_s, _ = valh.get_idx_from_field("time_s")
        _, tn_e = valh.get_idx_from_field("time_ns")
        dts_s, dts_e = valh.get_idx_from_field("delta_t_s")
        dtn_s, dtn_e = valh.get_idx_from_field("delta_t_ns")
        L = MSG_LEN

        def gen_row(train_state, m_seq, b_seq, rng):
            # token part of inference_no_errcorr._generate_msg (lines 664-745), verbatim calls
            last_start_i = m_seq.shape[0] - L
            time_init_s, time_init_ns = encoding.decode_time(
                m_seq[last_start_i + ts_s: last_start_i + tn_e], encoder)
            m_seq = valh.append_hid_msg(m_seq)
            gts = inf._make_generate_token_scannable(train_state, model, args.batchnorm,
                                                     valid_mask_array, -1)
            (m_seq, b_seq, mask_i, rng), _ = jax.lax.scan(gts, (m_seq, b_seq, 0, rng), xs=None,
                                                          length=inf.TIME_START_I, unroll=unroll)
            m_seq = inf._add_time_tokens(m_seq, encoder, time_init_s, time_init_ns, last_start_i,
                                         ts_s, tn_e, dts_s, dts_e, dtn_s, dtn_e)
            (m_seq, b_seq, mask_i, rng), _ = jax.lax.scan(gts, (m_seq, b_seq, inf.TIME_END_I, rng),
                                                          xs=None, length=L - inf.TIME_END_I,
                                                          unroll=unroll)
            return m_seq, encoding.decode_msg(m_seq[-L:], encoder)

        def step(train_state, m_seq, b_raw, keys):
            B = b_raw.shape[0]
            img = up.preproc.transform_L2_state(b_raw.reshape(B * N_MSG, -1), BOOK_DEPTH, TICK)
            img = img.reshape(B, N_MSG, BOOK_DIM)
            return jax.vmap(gen_row, in_axes=(None, 0, 0, 0))(train_state, m_seq, img, keys)

        self._jstep = jax.jit(step)
        self._jkeys = jax.jit(jax.vmap(lambda sd, k: jax.random.fold_in(jax.random.PRNGKey(sd), k)))
        self._tstate = tstate
        self._jax = jax
        self._model = model
        self._meta = meta
        self._stats["init_s"] += time.time() - t0

    def begin_cut(self, contexts) -> None:
        self._ensure_model()
        for c in contexts:
            if c.key not in self._templates:
                t0 = time.time()
                self._templates[c.key] = _init_stream_template(c)
                self._stats["ctx_fallback"] += int(self._templates[c.key][6] > 0)
                self._stats["init_s"] += time.time() - t0

    def _stream(self, sid, ctx):
        st = self._streams.get(sid)
        if st is None:
            if ctx.key not in self._templates:
                self.begin_cut([ctx])
            toks, book, p_mid, t0, tidx_t, tidx_id, fb, t_last = self._templates[ctx.key]
            st = _Stream()
            st.m_seq = toks.reshape(-1).copy()
            st.b_raw = book.copy()
            st.p_mid = int(p_mid)
            st.t0 = t0
            st.t_last = t_last
            st.n_gen = 0
            st.seed = None
            st.target = None
            st.tidx_t, st.tidx_id = tidx_t, tidx_id
            st.new_adds = {}
            st.n_seen = 0
            st.pending = False
            st.pending_t = None
            st.held = []
            st.fail_run = 0
            st.mirror = _L3Mirror(ctx.l3)
            st.fallback = fb
            self._streams[sid] = st
        return st

    @staticmethod
    def _seed(rng):
        if isinstance(rng, np.random.Generator):
            return int(rng.integers(0, 2**31 - 1))
        if isinstance(rng, (int, np.integer)):
            return int(rng) & 0x7FFFFFFF
        if hasattr(rng, "randrange"):
            return int(rng.randrange(2**31 - 1))
        return int(np.random.default_rng().integers(0, 2**31 - 1))

    def _sync(self, st, state):
        """After the engine applied the previous message: ingest new type-1 rows (add times for the
        JAX-LOB time lookup) and append the new book row (inference_no_errcorr._generate_msg,
        lines 765-787: _get_new_mid_price, p_change, get_L2_state(l2_state_n=20), roll b_seq)."""
        rows = state.rows
        k = len(rows)
        if k > st.n_seen:
            new = np.asarray(rows[st.n_seen:k])
            st.mirror.apply(new)
            for r in new[new[:, 1] == 1]:
                # a resting order is found again by the time the MODEL gave it (its own clock),
                # as JAX-LOB stored the generated time with the order
                ta = st.pending_t if st.pending_t is not None else int(r[0]) + st.t0
                st.new_adds.setdefault(ta, []).append(int(r[2]))
            st.n_seen = k
        if not st.pending:
            return
        self._append_book(st, state.book)
        st.pending = False

    def _pick_bucket(self, n):
        """Batch shape for n streams: exact up to 8 (small processes serve <= 5 streams), else the
        smallest of B/16, B/4, B (B = a power of two fixed per process: 3 compiles)."""
        if n <= 8:
            return n
        if self._bucket is None or n > self._bucket:
            Bk = 16
            while Bk < n:
                Bk *= 2
            self._bucket = max(self._bucket or 0, Bk)
        for cand in (max(8, self._bucket // 16), max(8, self._bucket // 4)):
            if n <= cand:
                return cand
        return self._bucket

    def _sync_noop(self, st, state):
        """Within-call regeneration after a no-op: append the (unchanged) book row now."""
        self._append_book(st, state.book)
        st.pending = False

    @staticmethod
    def _append_book(st, bv):
        bb, ba = bv.best_bid(), bv.best_ask()
        p_new = st.p_mid if (bb is None or ba is None) else (((ba + bb) // 2) // TICK) * TICK
        p_change = (p_new - st.p_mid) // TICK
        row = np.empty(1 + 4 * L2_STATE_N, np.int32)
        row[0] = p_change
        row[1:] = _wrap32(bv.top(L2_STATE_N))
        st.b_raw[:-1] = st.b_raw[1:]
        st.b_raw[-1] = row
        st.p_mid = int(p_new)

    def _find_by_time(self, st, bv, side, t_ref):
        """JAX-LOB get_order_at_time: first resting order on `side` placed at time t_ref."""
        lo = np.searchsorted(st.tidx_t, t_ref, side="left")
        hi = np.searchsorted(st.tidx_t, t_ref, side="right")
        cands = list(st.tidx_id[lo:hi]) + st.new_adds.get(t_ref, [])
        for oid in cands:
            o = bv.order(int(oid))
            if o is not None and o[0] == side:
                return int(oid), o
        return None, None

    def propose(self, states, max_rows, rng):
        """One batched LOBS5 decode per call: every live stream gets its next message. A message the
        live book certainly rejects, or a no-op (unfilled type-4 IOC), is a JAX-LOB no-op: upstream
        simply generates the next message from the unchanged book. Here that next message is
        generated in the NEXT call's batched decode (the stream keeps its slot) instead of in extra
        serial rounds; the rejected actions are held and submitted, in order, in front of the first
        action the engine may accept, so every reject is still counted and the engine sees exactly
        the same action sequence. The no-progress semantics of the per-call rounds are kept: after
        MAX_ROUNDS consecutive failed messages the held rejects are submitted on their own (a
        non-empty block with no gain), as a call that exhausted its rounds did."""
        self._ensure_model()
        jax = self._jax
        A = _action_cls()
        t_h = time.time()
        sids = []
        seen = {}
        for s in states:
            k = s.context.key
            j = seen.get(k, 0)
            seen[k] = j + 1
            sids.append((k, j))
        sts = [self._stream(sid, s.context) for sid, s in zip(sids, states)]
        for st, s in zip(sts, states):
            self._sync(st, s)
        S = len(states)
        if self._base_seed is None:
            self._base_seed = self._seed(rng)
        for st, sid in zip(sts, sids):
            if st.seed is None:  # per-stream randomness: identical whatever the batching
                st.seed = (self._base_seed ^ zlib.crc32(f"{sid[0]}|{sid[1]}".encode())) & 0x7FFFFFFF
        cap = ACTION_FACTOR * int(max(1, max_rows))
        out = [[] for _ in range(S)]
        # three fixed batch shapes per process (one XLA compile each): the smallest of B/16, B/4, B
        # that holds the live streams (B = the first call's power of two, grown if ever exceeded)
        Bk = self._pick_bucket(S)
        # serial in-call rounds only when every live stream is in a failing run (then a call of the
        # serial scheme would have produced nothing either, so the driver's whole-shard stall count
        # advances exactly as before); otherwise one batched decode per call
        tail = S <= max(8, (self._bucket or 0) // 16) and all(st.fail_run > 0 for st in sts)
        rounds = max(1, min(MAX_ROUNDS, cap)) if tail else 1
        todo = list(range(S))
        self._stats["host_s"] += time.time() - t_h
        for rnd in range(rounds):
            if not todo:
                break
            t_h = time.time()
            n = len(todo)
            if rnd:
                Bk = self._pick_bucket(n)
            m = np.empty((Bk, SEQ_LEN), np.int32)
            b = np.empty((Bk, N_MSG, 1 + 4 * L2_STATE_N), np.int32)
            for r in range(Bk):
                st = sts[todo[r if r < n else 0]]
                m[r] = st.m_seq
                b[r] = st.b_raw
            keys = self._jkeys(np.array([sts[todo[r if r < n else 0]].seed for r in range(Bk)], np.uint32),
                               np.array([sts[todo[r if r < n else 0]].n_gen for r in range(Bk)], np.uint32))
            self._stats["host_s"] += time.time() - t_h
            t_g = time.time()
            m_new, dec = self._jstep(self._tstate, m, b, keys)
            m_new = np.asarray(m_new)
            dec = np.asarray(dec).astype(np.int64)
            self._stats["gen_s"] += time.time() - t_g
            t_h = time.time()
            nxt = []
            for r, i in enumerate(todo):
                st, s = sts[i], states[i]
                st.m_seq = m_new[r].copy()
                st.target = int(getattr(s, "target", 0) or 0)
                prng = np.random.default_rng((st.seed, st.n_gen))
                a, doomed = self._map(st, dec[r], s.book, prng, A)
                st.n_gen += 1
                self._stats["rows_proposed"] += 1
                st.pending = True  # the next decode appends the book row (unchanged after a no-op)
                if not doomed:
                    out[i] = st.held + [a]
                    st.held = []
                    st.fail_run = 0
                    continue
                self._stats["noop_regen"] += 1
                if a is not None:
                    st.held.append(a)
                st.fail_run += 1
                if st.fail_run >= MAX_ROUNDS or len(st.held) >= cap:
                    # what a call that ran out of rounds returned: its rejects (empty if all no-ops)
                    out[i] = st.held
                    st.held = []
                    st.fail_run = 0
                elif tail:
                    self._sync_noop(st, s)
                    nxt.append(i)
            todo = nxt
            self._stats["host_s"] += time.time() - t_h
        if tail:
            for i in todo:  # rounds exhausted inside this call: return its rejects, as before
                st = sts[i]
                out[i] = st.held
                st.held = []
                st.fail_run = 0
        self._stats["host_s"] += time.time() - t_h
        self._stats["calls"] += 1
        if self._stats["calls"] % 100 == 1:
            try:
                peak = jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 2**30
            except Exception:
                peak = float("nan")
            print("[lobs5] " + json.dumps(dict(self._stats, streams=S, peak_gib=round(peak, 2))), flush=True)
        return out

    def _map(self, st, d, bv, prng, A):
        """Generated message -> (engine action or None for a no-op, certainly_rejected). The JAX-LOB
        step of get_sim_msg/process_order_array: GENERAL_EXCHANGE mode, cancel_mode
        CANCEL_UNIFORM_AND_LARGE (set explicitly by inference_no_errcorr), type 4 as IOC (the
        JAXLOB_Configuration default it instantiates); id lookup by time as at AlphaTrade 469e515a."""
        et, dirn, rel, size = int(d[1]), int(d[2]), int(d[4]), int(d[5])
        side = 1 if dirn == 1 else -1
        price = st.p_mid + rel * TICK
        t_abs = int(d[8]) * NS + int(d[9])
        st.pending_t = t_abs
        # the model's clock continues from its last context message; the engine's starts at the cut.
        # Generation in upstream starts right after the last conditioning message, so the model's
        # clock is mapped onto the engine's by anchoring that message at the cut.
        t_rel = t_abs - st.t_last
        t_now = int(bv.t)
        if t_rel < t_now:  # safety only (cannot happen: model times never decrease)
            t_rel = t_now
            self._stats["time_clamped"] += 1
        self._stats["by_type"][min(max(et, 0), 4)] += 1
        bad_size = size <= 0
        if et == 1:  # new limit order
            return A.limit(t_rel, side, price, size), bad_size or _wipes(bv, side, price, size)
        if et == 4:
            # execution: an immediate-or-cancel order of the opposite side limited at the generated
            # price (JAXLOB_Configuration default Type4Interpretation.IOC, which the commit's
            # inference_no_errcorr instantiates): it fills up to `size` against the resting side at
            # prices at or better than p, and nothing rests. With nothing to fill it is a no-op.
            if bad_size:
                return A.limit(t_rel, -side, price, size), True
            fill, total = _crossing_volume(bv, side, price, st.mirror)
            q = min(size, fill)
            if q <= 0:
                # nothing rests at prices the execution can take: in JAX-LOB a valid order that
                # simply does not fill (a no-op), not a rejected one. There is no engine action for
                # it; the next message is generated from the unchanged book (counted in ioc_nofill).
                self._stats["ioc_nofill"] += 1
                if st.target and st.n_gen > NOOP_BUDGET * st.target:
                    # a stream that keeps producing unfilled executions (it has used more than
                    # NOOP_BUDGET messages per target row) would hold its shard until the deadline;
                    # its no-ops are now submitted as the engine-rejected CANCEL_LEVEL at the empty
                    # level, so the driver's no-progress rule hands it to the fallback.
                    self._stats["noop_budget"] += 1
                    return A.cancel_level(t_rel, side, price, max(size, 1)), True
                return None, True
            if q < size:
                self._stats["ioc_partial"] += 1
            return A.limit(t_rel, -side, price, q), bool(total is not None and q >= total)
        # 2/3: cancel / delete -> order looked up by its original time (time_ref), else lenient
        ts_r, tn_r = int(d[12]), int(d[13])
        oid = None
        if ts_r != NA_VAL and tn_r != NA_VAL and ts_r >= 0 and tn_r >= 0:
            oid, o = self._find_by_time(st, bv, side, ts_r * NS + tn_r)
        if oid is not None:
            self._stats["cancel_id"] += 1
            if size >= o[2]:
                return A.delete(t_rel, oid), _last_on_side(bv, o[0], o[2], st.mirror)
            return A.cancel(t_rel, oid, size), bad_size
        # CANCEL_UNIFORM_AND_LARGE fallback at (side, price)
        lvl = st.mirror.level(side, price)
        if len(lvl) and size > 0 and any(z >= size for _, z in lvl):
            self._stats["cancel_level"] += 1
            return A.cancel_level(t_rel, side, price, size), False
        if len(lvl) and size > 0:  # no order large enough: a uniformly drawn one is removed
            self._stats["cancel_level_large"] += 1
            pick = lvl[int(prng.integers(0, len(lvl)))]
            return A.delete(t_rel, int(pick[0])), _last_on_side(bv, side, int(pick[1]), st.mirror)
        self._stats["cancel_unmatched"] += 1  # JAX-LOB no-op; the engine rejects it
        return A.cancel_level(t_rel, side, price, size), True

    def stats(self):
        return dict(self._stats)


def _crossing_volume(bv, rest_side, price, mirror):
    """Resting volume on `rest_side` at prices an aggressor limited at `price` can take, and the
    side's total volume (None when the side extends beyond what was summed)."""
    top = bv.top(L2_STATE_N)
    if rest_side > 0:
        ps, vs, dummy = top[2::4], top[3::4], BID_DUMMY
        cross = ps >= price
    else:
        ps, vs, dummy = top[0::4], top[1::4], ASK_DUMMY
        cross = ps <= price
    real = ps != dummy
    fill = int(vs[real & cross].sum())
    if real.all() and cross[real].all():  # may continue beyond 20 levels: use the full L3
        return mirror.side_volume(rest_side, price), mirror.side_volume(rest_side)
    return fill, (int(vs[real].sum()) if not real.all() else None)


def _wipes(bv, side, price, size):
    """True only if an aggressive order of `side` limited at `price` certainly consumes the whole
    opposite side (the engine's empty_side reject). Decided only when the side has < 20 levels."""
    top = bv.top(L2_STATE_N)
    if side > 0:
        ps, vs, dummy = top[0::4], top[1::4], ASK_DUMMY
        cross = ps <= price
    else:
        ps, vs, dummy = top[2::4], top[3::4], BID_DUMMY
        cross = ps >= price
    real = ps != dummy
    if real.all() or not real.any():
        return False
    return bool(cross[real].all() and size >= int(vs[real].sum()))


def _last_on_side(bv, side, remaining, mirror):
    """True only if removing an order of `remaining` shares certainly empties its side."""
    top = bv.top(2)
    if side > 0:
        p2, v1 = top[6], top[3]
        alone = p2 == BID_DUMMY
    else:
        p2, v1 = top[4], top[1]
        alone = p2 == ASK_DUMMY
    return bool(alone and int(v1) == int(remaining) and mirror.n_side[side] == 1)


def _action_cls():
    """lobkit.api.Action (the harness puts lobkit on sys.path)."""
    try:
        from lobkit.api import Action
    except Exception:  # pragma: no cover - harness layout fallback
        from api import Action
    return Action
