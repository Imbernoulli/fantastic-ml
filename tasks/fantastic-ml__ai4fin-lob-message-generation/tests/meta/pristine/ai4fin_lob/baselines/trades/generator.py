"""TRADES baseline arm: port of DeepMarket @ 8f1f89b, models/diffusers/TRADES.

Berti, Prenkaj, Velardi, "TRADES: Generating Realistic Market Simulations with Diffusion
Models", ECAI 2025 (arXiv 2502.07071). Upstream: github.com/LeonardoBerti00/DeepMarket @
8f1f89b7285c79a73f528b88b60f74ce58faadc4 (MIT). The model, objective and sampler are imported
from the read-only upstream checkout at $LOB_UPSTREAM/deepmarket; this file holds only what the
harness forces to change (data plumbing, batching across streams, the world-agent loop on top of
the trusted engine). Every ported line and every deviation is listed in PROVENANCE.md.

Representation (upstream utils/utils_data.py preprocess_data + normalize_messages): one row per
LOBSTER message of type 1 / 3 / 4 (types 2, 5, 6, 7 dropped), features
    [dt seconds, event (0 new, 1 delete, 2 execution), size, price/100, direction, depth]
with direction flipped for executions (the aggressor side), depth = ticks from the same-side best
(book after the row for type 1, before it otherwise), z-scored with training statistics. The
conditioning is the previous 255 rows plus the 256 top-10 books before each of them and before the
generated row (cond_type 'full', concatenation). One order per denoising run, 100 DDPM steps.
"""
from __future__ import annotations
# release-harness declarations (read by AST, see the task's edits/run_task.py)
LOBGEN_GUARD_ONE_REPLICA = True

import json
import math
import os
import random
import sys
import time
import types

import numpy as np

# ----------------------------------------------------------------------------- constants
UPSTREAM_NAME = "deepmarket"
UPSTREAM_COMMIT = "8f1f89b7285c79a73f528b88b60f74ce58faadc4"
_UP_TOPLEVEL = ("constants", "configuration", "utils", "models", "preprocessing")
NS = 1_000_000_000
RTH_OPEN_S = 34200.0           # LOBSTER files cover 09:30-close (34200000 ms ...)
ASK_DUMMY = 9999999999
BID_DUMMY = -9999999999
SEQ = 256                      # HP_TRADES_FIXED seq_size
COND = SEQ - 1                 # MASKED_SEQ_SIZE = 1
LEN_ORDER = 6
DEPTH_UNIT = 100               # upstream hard-codes one cent (x10000 price units) per depth step
MAX_ROWS_PER_TICKER_DAY = 400_000   # data-loading cap (see PROVENANCE: memory/time, not method)
VAL_BATCHES, VAL_BATCH = 100, 512   # run.py limit_val_batches=100, TEST_BATCH_SIZE=512
CKPT_EVERY_S = 900.0
MAX_RESAMPLE_ROUNDS = 32
MAX_CANDIDATES = 32
LR_WARMUP_STEPS = 1000
SAMPLER = "fast"            # "fast" (CUDA graphs) or "reference" (upstream RNG path); same math
GRAPH_BUCKETS = (4, 8, 16, 32, 64, 128, 256, 512, 1024)
WARM_BUCKETS = 6               # buckets compiled into the checkpoint's cache at the end of fit
PROCESSES_PER_GPU = 4
FAST_DENOISER = True          # exact algebraic rewrite of the denoiser for sampling (D20)
CHECK_MIRROR = False          # tests: compare the L3 mirror with BookView.l3() on every cancel
KEEP_UPSTREAM_XT_ORIG = False     # True reproduces upstream's sampler bug (D17); tests only
CAND_BATCH = 128
CAND_PER_ACC = 1.0             # first-round candidates per stream = ceil(CAND_PER_ACC / acceptance)
_KEPT_TYPES = (1, 3, 4)


# ----------------------------------------------------------------------------- upstream import
_UP = None


def _upstream_dir():
    root = os.environ.get("LOB_UPSTREAM", "/opt/upstream")
    return os.path.join(root, UPSTREAM_NAME)


def _up():
    """Import the upstream modules (read-only checkout) without leaking their generic top-level
    names (constants, utils, models, ...) into the harness's sys.modules."""
    global _UP
    if _UP is not None:
        return _UP
    path = _upstream_dir()
    os.environ.setdefault("MPLBACKEND", "Agg")
    if "wandb" not in sys.modules:
        # wandb is imported at module top by diffusion_engine.py but only used when IS_WANDB;
        # a stub keeps a network client library out of the process.
        sys.modules["wandb"] = types.ModuleType("wandb")
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in _UP_TOPLEVEL}
    sys.path.insert(0, path)
    try:
        import constants as cst
        import configuration
        from models.diffusers.diffusion_engine import DiffusionEngine
        from models.diffusers.TRADES.TRADES_hparam import HP_TRADES_FIXED
    finally:
        sys.path.remove(path)
        mods = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in _UP_TOPLEVEL}
        sys.modules.update(saved)
    _UP = types.SimpleNamespace(cst=cst, Configuration=configuration.Configuration,
                                DiffusionEngine=DiffusionEngine, HP_FIXED=HP_TRADES_FIXED, mods=mods)
    return _UP


def _make_config(up):
    """configuration.Configuration() with run.run()'s HP_TRADES_FIXED overrides (run.py:81-96)."""
    cfg = up.Configuration()
    HP = up.cst.LearningHyperParameter
    for p in HP:
        if p.value in up.HP_FIXED:
            cfg.HYPER_PARAMETERS[p] = up.HP_FIXED[p.value]
    cfg.FILENAME_CKPT = "lobgen_TRADES"
    cfg.IS_WANDB = False
    cfg.SAMPLING_TYPE = "DDPM"
    return cfg


# ----------------------------------------------------------------------------- representation
def _tick_at(px_abs):
    return 100 if px_abs >= 10000 else 1


def kept_mask(types_):
    """preprocess_data: drop event types 2, 5, 6, 7 (utils_data.py:246)."""
    t = np.asarray(types_)
    return (t == 1) | (t == 3) | (t == 4)


def order_features(t_ns, typ, size, price, dirn, books_after, t_prev_ns=None):
    """Port of utils_data.preprocess_data (TRADES branch, utils_data.py:237-373) on KEPT rows.

    Inputs are kept rows (types 1/3/4) and the top-10 book after each of them. Returns
    (orders [n, 6] float64 with columns time-diff, event 0/1/2, size, price (raw units),
    direction (flipped for executions), depth; book_before [n, 40] int64). Row 0 has no
    previous book: upstream drops it (utils_data.py:298); callers never use row 0 as a window row.
    """
    n = len(t_ns)
    t_s = np.asarray(t_ns, dtype=np.float64) / 1e9
    dt = np.empty(n, dtype=np.float64)
    dt[1:] = np.diff(t_s)
    dt[0] = 0.0 if t_prev_ns is None else t_s[0] - t_prev_ns / 1e9
    typ = np.asarray(typ)
    dirn = np.asarray(dirn, dtype=np.int64)
    price = np.asarray(price, dtype=np.int64)
    books_after = np.asarray(books_after, dtype=np.int64)
    idx = np.arange(n)
    idx = np.where(typ == 1, idx, idx - 1)          # utils_data.py:283: book after (new) / before (others)
    idx[idx < 0] = 0
    bid = books_after[idx, 2]
    ask = books_after[idx, 0]
    depth = np.where(dirn == 1, (bid - price) // DEPTH_UNIT, (price - ask) // DEPTH_UNIT)
    # an empty same side (dummy price) gives a meaningless depth; LOBSTER dummies make it < 0
    # for both sides here, so max(., 0) (utils_data.py:292) maps it to 0
    depth = np.maximum(depth, 0)
    ev = np.select([typ == 1, typ == 3, typ == 4], [0, 1, 2], 0)   # utils_data.py:153-155
    d = dirn * np.where(typ == 4, -1, 1)                               # utils_data.py:370-371
    orders = np.stack([dt, ev.astype(np.float64), np.asarray(size, np.float64),
                       price.astype(np.float64), d.astype(np.float64), depth.astype(np.float64)], 1)
    book_before = np.empty_like(books_after)
    book_before[1:] = books_after[:-1]                                  # LOBDataset np.roll(lob, 1)
    book_before[0] = 0
    return orders, book_before


def _floor_tick(x, tick):
    return np.floor(x / tick) * tick


def _empty_px(p, s):
    return (p == ASK_DUMMY) | (p == BID_DUMMY) | ((p == 0) & (s == 0))


def anchors(books, tick):
    """Price frame: the book's mid floored to the tick grid (how P0 is defined at a cut).
    Deviation D3 (PROVENANCE): upstream z-scores absolute prices of one stock; the task hides the
    absolute level, so prices enter relative to the book before the generated row."""
    b = np.asarray(books)
    a = b[..., 0].astype(np.float64)
    bd = b[..., 2].astype(np.float64)
    ra = ~_empty_px(b[..., 0], b[..., 1])
    rb = ~_empty_px(b[..., 2], b[..., 3])
    m = np.where(ra & rb, (a + bd) / 2.0, np.where(ra, a, np.where(rb, bd, 0.0)))
    return _floor_tick(m, tick)


_STAT_KEYS = ("time", "size", "price", "depth", "lob_price", "lob_size")


STAT_SAMPLE_ROWS = 20_000
CLIP_Q = 0.001


def _stat_samples(o, bb, anc, n_max=STAT_SAMPLE_ROWS, seed=0):
    """Raw normalised quantities of up to n_max rows (each row in the frame of its own previous
    book; rows without a previous book are skipped)."""
    ok = ~_empty_px(bb[:, 0], bb[:, 1]) | ~_empty_px(bb[:, 2], bb[:, 3])
    idx = np.nonzero(ok)[0]
    if len(idx) > n_max:
        idx = np.sort(np.random.default_rng(seed).choice(idx, n_max, replace=False))
    o, bb, anc = o[idx], bb[idx], anc[idx]
    p = bb[:, 0::2].astype(np.float64)
    sz = bb[:, 1::2].astype(np.float64)
    lp = np.where(_empty_px(p, sz), 0.0, (p - anc[:, None]) / 100.0)
    return {"time": o[:, 0], "size": o[:, 2], "price": (o[:, 3] - anc) / 100.0, "depth": o[:, 5],
            "lob_price": lp.ravel(), "lob_size": sz.ravel()}


def _finish_stats(samples):
    """mean / std (ddof=1, pandas' default in utils_data.normalize_messages) of each quantity after
    winsorising at its [0.1%, 99.9%] quantiles (Deviation D7: ITCH carries stub quotes, e.g. asks at
    $199,999.99, that put depth/price z-scales in the thousands and overflow the fp32 VLB; the
    clip bounds are stored and applied to every input before the z-score)."""
    d = {}
    for k in _STAT_KEYS:
        v = np.asarray(samples.get(k, np.zeros(0)), dtype=np.float64)
        if len(v) < 2:
            d.update({"mean_" + k: 0.0, "std_" + k: 1.0, "lo_" + k: -1e300, "hi_" + k: 1e300})
            continue
        lo, hi = np.quantile(v, [CLIP_Q, 1 - CLIP_Q])
        v = np.clip(v, lo, hi)
        sd = float(np.std(v, ddof=1))
        d.update({"mean_" + k: float(np.mean(v)), "std_" + k: sd if sd > 0 else 1.0,
                  "lo_" + k: float(lo), "hi_" + k: float(hi)})
    return d


def _cat_samples(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in _STAT_KEYS}


def stats_from_rows(rows, books_after, tick):
    """Same statistics from raw kept rows (used for tickers without training data)."""
    o, bb = order_features(rows[:, 0], rows[:, 1], rows[:, 3], rows[:, 4], rows[:, 5], books_after)
    o, bb = o[1:], bb[1:]
    return _finish_stats(_stat_samples(o, bb, anchors(bb, tick)))


class Norm:
    """Per-stock z-scores (utils_data.normalize_messages / z_score_orderbook with the stock's own
    training statistics, as LOBSTERDataBuilder and load_compute_normalization_terms do)."""

    def __init__(self, d):
        self.d = d

    def orders(self, o, anchor):
        """o: [..., 6] raw (prices in the context frame); anchor broadcastable."""
        d = self.d
        x = np.array(o, dtype=np.float64, copy=True)
        z = lambda v, k: (np.clip(v, d["lo_" + k], d["hi_" + k]) - d["mean_" + k]) / d["std_" + k]
        x[..., 0] = z(x[..., 0], "time")
        x[..., 2] = z(x[..., 2], "size")
        x[..., 3] = z((x[..., 3] - anchor) / 100.0, "price")
        x[..., 5] = z(x[..., 5], "depth")
        return x

    def books(self, b, anchor):
        d = self.d
        x = np.array(b, dtype=np.float64, copy=True)
        p = x[..., 0::2]
        p = np.where(_empty_px(p, x[..., 1::2]), 0.0, (p - anchor) / 100.0)
        z = lambda v, k: (np.clip(v, d["lo_" + k], d["hi_" + k]) - d["mean_" + k]) / d["std_" + k]
        x[..., 0::2] = z(p, "lob_price")
        x[..., 1::2] = z(x[..., 1::2], "lob_size")
        return x


# ----------------------------------------------------------------------------- training data
def _books_retry(tv, day, tok, sel, tries=6):
    """TrainView.books with retries: the size-capped shared book cache can evict a file between
    its build and our read when many builders run concurrently."""
    for k in range(tries):
        try:
            return np.asarray(tv.books(day, tok)[sel], dtype=np.int64)
        except (FileNotFoundError, ValueError, OSError):
            if k == tries - 1:
                raise
            time.sleep(1.0 + 2.0 * k)


def _prep_ticker_day(args):
    """One ticker-day -> compact float32 arrays in scratch. Runs in a forked worker (CPU only)."""
    tv, day, tok, out_dir, cap, seed = args
    try:
        r = np.asarray(tv.rows(day, tok))
        meta = tv.meta(day, tok)
        close_s = float(meta.get("close_s", 57600))
        t_s = r[:, 0] / 1e9
        sel = np.nonzero((t_s >= RTH_OPEN_S) & (t_s < close_s) & kept_mask(r[:, 1]))[0]
        if len(sel) < SEQ + 2:
            return None
        bk = _books_retry(tv, day, tok, sel)
        rr = r[sel]
        o, bb = order_features(rr[:, 0], rr[:, 1], rr[:, 3], rr[:, 4], rr[:, 5], bk)
        b1 = bk[len(bk) // 2]
        tick = _tick_at(int(b1[2]) if b1[2] != BID_DUMMY else int(b1[0]))
        anc = anchors(bb, tick)
        # statistics over the whole RTH day (upstream: the full training set of the stock)
        sums = _stat_samples(o[1:], bb[1:], anc[1:], seed=seed)
        if len(o) > cap:
            s0 = int(np.random.default_rng(seed).integers(0, len(o) - cap + 1))
            o, bb, anc = o[s0:s0 + cap], bb[s0:s0 + cap], anc[s0:s0 + cap]
            o[0, 0] = 0.0
            bb[0] = 0
        # float32 storage stays exact relative to a day reference price
        ref = float(anc[len(anc) // 2])
        o[:, 3] -= ref
        p = bb[:, 0::2].astype(np.float64)
        p = np.where(_empty_px(p, bb[:, 1::2]), np.nan, p - ref)
        bf = np.empty(bb.shape, dtype=np.float32)
        bf[:, 0::2] = p
        bf[:, 1::2] = bb[:, 1::2]
        f = os.path.join(out_dir, f"{day}_{tok}.npz")
        np.savez(f, o=o.astype(np.float32), b=bf, a=(anc - ref).astype(np.float32))
        return (day, tok, f, len(o), sums)
    except Exception as e:  # a bad ticker-day must not kill fit
        return ("ERR", day, tok, repr(e))


def _fork_map(fn, jobs, tmp_dir, nproc=None):
    """map() over forked workers. Pool would pickle `fn` by module name, which fails when the
    harness loads this file under a private module name; forked Processes inherit it instead."""
    import multiprocessing as mp
    import pickle
    nproc = nproc or max(1, min(16, (os.cpu_count() or 4) - 2))
    nproc = min(nproc, len(jobs)) or 1

    def work(w):
        for i in range(w, len(jobs), nproc):
            r = fn(jobs[i])
            with open(os.path.join(tmp_dir, f"res{i}.pkl"), "wb") as f:
                pickle.dump(r, f)
    ctx = mp.get_context("fork")
    ps = [ctx.Process(target=work, args=(w,)) for w in range(nproc)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    out = []
    for i in range(len(jobs)):
        f = os.path.join(tmp_dir, f"res{i}.pkl")
        try:
            with open(f, "rb") as fh:
                out.append(pickle.load(fh))
            os.remove(f)
        except OSError:
            out.append(("ERR", "?", "?", "worker died"))
    return out


def _build_dataset(train, scratch, seed, log):
    days = [d for d, _ in train.days()]
    val_day = days[-1]
    jobs = []
    pdir = os.path.join(scratch, "prep")
    os.makedirs(pdir, exist_ok=True)
    for i, d in enumerate(days):
        for j, tok in enumerate(train.tickers(d)):
            jobs.append((train, d, tok, pdir, MAX_ROWS_PER_TICKER_DAY, seed * 100003 + i * 1009 + j))
    res = _fork_map(_prep_ticker_day, jobs, pdir)
    ok = [x for x in res if x is not None and x[0] != "ERR"]
    errs = [x for x in res if x is not None and x[0] == "ERR"]
    if errs:
        log(f"prep errors: {errs[:5]} (+{max(0, len(errs) - 5)})")
    toks = sorted({x[1] for x in ok})
    tix = {t: i for i, t in enumerate(toks)}
    sums = {}
    for x in ok:
        if x[0] != val_day:
            sums.setdefault(x[1], []).append(x[4])
    for x in ok:                      # a token seen only on the validation day
        if x[1] not in sums:
            sums[x[1]] = [x[4]]
    stats = {t: _finish_stats(_cat_samples(sums[t])) for t in toks}
    out = {}
    for part, sel in (("train", [x for x in ok if x[0] != val_day]), ("val", [x for x in ok if x[0] == val_day])):
        n = sum(x[3] for x in sel)
        O = np.lib.format.open_memmap(os.path.join(scratch, f"{part}_o.npy"), "w+", np.float32, (n, LEN_ORDER))
        B = np.lib.format.open_memmap(os.path.join(scratch, f"{part}_b.npy"), "w+", np.float32, (n, 40))
        A = np.lib.format.open_memmap(os.path.join(scratch, f"{part}_a.npy"), "w+", np.float32, (n,))
        K = np.lib.format.open_memmap(os.path.join(scratch, f"{part}_k.npy"), "w+", np.int64, (n,))
        starts = []
        pos = 0
        for _, tok, f, m, _ in sel:
            z = np.load(f)
            O[pos:pos + m] = z["o"]
            B[pos:pos + m] = z["b"]
            A[pos:pos + m] = z["a"]
            K[pos:pos + m] = tix[tok]
            # window [s, s+256): row s needs a real previous book (s >= 1 within the segment)
            starts.append(np.arange(pos + 1, pos + m - SEQ + 1, dtype=np.int64))
            pos += m
            os.remove(f)
        O.flush(); B.flush(); A.flush(); K.flush()
        st = np.concatenate(starts) if starts else np.zeros(0, np.int64)
        np.save(os.path.join(scratch, f"{part}_starts.npy"), st)
        out[part] = (n, len(st))
    log(f"dataset: train rows {out['train'][0]} windows {out['train'][1]}; val day {val_day} rows "
        f"{out['val'][0]} windows {out['val'][1]}; tokens {len(toks)}")
    return {"tokens": toks, "stats": stats, "val_day": val_day, "sizes": out}


# ----------------------------------------------------------------------------- training worker
_ST_COLS = tuple(f"{a}_{k}" for k in _STAT_KEYS for a in ("mean", "std", "lo", "hi"))


def _stat_tensor(torch, stats, toks, dev):
    return torch.tensor([[stats[t][c] for c in _ST_COLS] for t in toks], dtype=torch.float32, device=dev)


def _torch_batch(torch, O, B, A, K, S, s, dev):
    """GPU batch assembly: same arithmetic as Norm.orders / Norm.books, per-token statistics."""
    w = s[:, None] + torch.arange(SEQ, device=dev)[None, :]
    a = A[s + SEQ - 1][:, None]
    st = S[K[s + SEQ - 1]]                                   # [k, 12]
    c = {name: st[:, i][:, None] for i, name in enumerate(_ST_COLS)}
    o = O[w].clone()
    b = B[w].clone()
    def z(v, k, e=0):
        g = lambda n: c[n][..., None] if e else c[n]
        return (torch.minimum(torch.maximum(v, g("lo_" + k)), g("hi_" + k)) - g("mean_" + k)) / g("std_" + k)
    o[..., 0] = z(o[..., 0], "time")
    o[..., 2] = z(o[..., 2], "size")
    o[..., 3] = z((o[..., 3] - a) / 100.0, "price")
    o[..., 5] = z(o[..., 5], "depth")
    p = b[..., 0::2]
    p = torch.where(torch.isnan(p), torch.zeros_like(p), (p - a[..., None]) / 100.0)
    b[..., 0::2] = z(p, "lob_price", 1)
    b[..., 1::2] = z(b[..., 1::2], "lob_size", 1)
    return o[:, :COND].contiguous(), o[:, COND:].contiguous(), b.contiguous()


def _save_ckpt(torch, eng, path, extra):
    tmp = path + ".tmp"
    with eng.ema.average_parameters():
        sd = {k: v.detach().cpu().clone() for k, v in eng.state_dict().items()}
    torch.save({"state_dict": sd, **extra}, tmp)
    os.replace(tmp, path)


def _train_worker(rank, world, scratch, ckpt_dir, seed, deadline_wall, reserve_s, status_dir):
    """One DDP rank (or the single-GPU trainer). Replicates DiffusionEngine.training_step /
    validation_step / on_validation_epoch_end / configure_optimizers and run.py's Trainer
    settings (EarlyStopping patience 6 min_delta 0.005, val_check_interval 0.5)."""
    import torch
    log = _logger(os.path.join(status_dir, f"rank{rank}.log"))
    try:
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        if world > 1:
            import torch.distributed as dist
            dist.init_process_group("nccl", init_method="file://" + os.path.join(scratch, "ddp_init"),
                                    world_size=world, rank=rank)
        # main.py set_repoducibility + set_torch (TF32 for training, as upstream main.py)
        torch.manual_seed(seed + rank)
        np.random.seed((seed + rank) % (2**32))
        random.seed(seed + rank)
        torch.set_default_dtype(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        up = _up()
        cfg = _make_config(up)
        HP = up.cst.LearningHyperParameter
        bs = cfg.HYPER_PARAMETERS[HP.BATCH_SIZE]
        eng = up.DiffusionEngine(cfg).to(dev)
        eng.train()
        opt = torch.optim.Adam([{"params": eng.diffuser.parameters()},
                                {"params": eng.type_embedder.parameters(), "lr": 0.01}],
                               lr=cfg.HYPER_PARAMETERS[HP.LEARNING_RATE])
        sj = json.load(open(os.path.join(ckpt_dir, "stats.json")))
        S = _stat_tensor(torch, sj["tokens"], sj["token_list"], dev)
        O = torch.from_numpy(np.load(os.path.join(scratch, "train_o.npy"))).to(dev)
        B = torch.from_numpy(np.load(os.path.join(scratch, "train_b.npy"))).to(dev)
        A = torch.from_numpy(np.load(os.path.join(scratch, "train_a.npy"))).to(dev)
        K = torch.from_numpy(np.load(os.path.join(scratch, "train_k.npy"))).to(dev)
        starts = np.load(os.path.join(scratch, "train_starts.npy"))
        vO = torch.from_numpy(np.load(os.path.join(scratch, "val_o.npy"))).to(dev)
        vB = torch.from_numpy(np.load(os.path.join(scratch, "val_b.npy"))).to(dev)
        vA = torch.from_numpy(np.load(os.path.join(scratch, "val_a.npy"))).to(dev)
        vK = torch.from_numpy(np.load(os.path.join(scratch, "val_k.npy"))).to(dev)
        vst = np.load(os.path.join(scratch, "val_starts.npy"))
        vrng = np.random.default_rng(seed + 7)
        vsel = np.sort(vrng.choice(vst, size=min(len(vst), VAL_BATCHES * VAL_BATCH), replace=False))
        vsel = vsel[rank::world]
        per_rank = len(starts) // world
        steps_per_epoch = max(1, math.ceil(per_rank / bs))
        val_every = max(1, steps_per_epoch // 2)          # val_check_interval = 0.5
        log(f"rank {rank}/{world}: windows {len(starts)} steps/epoch {steps_per_epoch} val every {val_every}")
        params = [p for p in eng.parameters() if p.requires_grad]
        base_lr = opt.param_groups[0]["lr"]
        best_val, wait, min_delta, patience = float("inf"), 0, 0.005, 6
        es_best = float("inf")
        step, epoch, n_skip = 0, 0, 0
        last_ck = time.time()
        stop = False

        def validate():
            eng.eval()
            losses = []
            with torch.no_grad(), eng.ema.average_parameters():
                for i in range(0, len(vsel), VAL_BATCH):
                    s = torch.from_numpy(vsel[i:i + VAL_BATCH]).to(dev)
                    co, x0, cl = _torch_batch(torch, vO, vB, vA, vK, S, s, dev)
                    eng.forward(co, x0, cl, is_train=False)
                    bl, _, _ = eng.loss()
                    losses.append(float(torch.mean(bl)))
                    eng.diffuser.init_losses()
            eng.train()
            v = torch.tensor([sum(losses), len(losses)], dtype=torch.float64, device=dev)
            if world > 1:
                torch.distributed.all_reduce(v)
            return float(v[0] / max(1.0, float(v[1])))

        def on_val(v):
            # DiffusionEngine.on_validation_epoch_end (diffusion_engine.py:217-240)
            nonlocal best_val, wait, es_best
            saved = False
            if v < best_val:
                if v - best_val > -0.002:
                    for g in opt.param_groups[:1]:
                        g["lr"] /= 2
                best_val = v
                if rank == 0:
                    _save_ckpt(torch, eng, os.path.join(ckpt_dir, "model.pt"),
                               {"val_ema": v, "step": step, "epoch": epoch})
                saved = True
            else:
                for g in opt.param_groups[:1]:
                    g["lr"] /= 2
            # EarlyStopping(monitor=val_ema_loss, mode=min, patience=6, min_delta=0.005)
            if v < es_best - min_delta:
                es_best, wait = v, 0
            else:
                wait += 1
            log(f"val step {step} epoch {epoch}: {v:.5f} best {best_val:.5f} saved {saved} "
                f"lr {opt.param_groups[0]['lr']:.2e} es_wait {wait}")
            return wait >= patience

        t_start = time.time()
        while not stop:
            perm = np.random.default_rng(seed * 7919 + epoch).permutation(len(starts))[rank::world][:per_rank]
            for i in range(0, len(perm), bs):
                s = torch.from_numpy(starts[perm[i:i + bs]]).to(dev)
                co, x0, cl = _torch_batch(torch, O, B, A, K, S, s, dev)
                # DiffusionEngine.training_step (diffusion_engine.py:127-154)
                eng.forward(co, x0, cl, is_train=True)
                batch_loss, L_simple, L_vlb = eng.loss()
                loss = torch.mean(batch_loss)
                if step < LR_WARMUP_STEPS:
                    # Deviation D18: linear warm-up to upstream's lr 1e-3. Without it the denoiser
                    # collapses within ~200 steps to eps_hat ~ 0 (L_simple stuck at E||eps|| = 2.75),
                    # on pooled and on single-stock data alike, with or without the VLB term.
                    opt.param_groups[0]["lr"] = base_lr * (step + 1) / LR_WARMUP_STEPS
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if world > 1:
                    for p in params:
                        if p.grad is not None:
                            torch.distributed.all_reduce(p.grad)
                            p.grad /= world
                # run.py:111 (upstream): 'gradient_clip_val=5.0 if during training comes out the
                # error "nan" impose gradient clip' - it does here (Deviation D8), plus a guard that
                # skips a batch whose gradients are still non-finite
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                bad = torch.stack([loss.detach()] + [p.grad.detach().abs().max() for p in params
                                                     if p.grad is not None]).isfinite().all()
                if bool(bad):
                    opt.step()
                    eng.sampler.update_losses(eng.t.cpu(), batch_loss[0].detach().cpu())
                    eng.ema.update()
                else:
                    n_skip += 1
                    if n_skip % 100 == 1:
                        pf = [n for n, p in eng.named_parameters() if p.grad is not None
                              and not bool(torch.isfinite(p.grad).all())][:6]
                        log(f"skipped non-finite batch at step {step} (total {n_skip}): loss {float(loss)} "
                            f"L_simple {float(L_simple.mean())} L_vlb {float(L_vlb.mean())} bad grads {pf} "
                            f"inputs finite {[bool(torch.isfinite(x).all()) for x in (co, x0, cl)]}")
                eng.diffuser.init_losses()
                step += 1
                if step % 1000 == 0 and rank == 0:
                    log(f"step {step} loss {float(loss):.4f} simple {float(L_simple.mean()):.4f} "
                        f"vlb {float(L_vlb.mean()):.4f} {(time.time() - t_start) / step * 1e3:.1f} ms/step")
                if step % val_every == 0:
                    if on_val(validate()):
                        stop = True
                        break
                now = time.time()
                if rank == 0 and now - last_ck > CKPT_EVERY_S:
                    _save_ckpt(torch, eng, os.path.join(ckpt_dir, "latest.pt"), {"step": step, "epoch": epoch})
                    last_ck = now
                # budget: leave time for a closing validation (Lightning would validate at the
                # half-epoch; the fit cap cuts the epoch, so we validate where the cap falls)
                flag = torch.tensor([1.0 if deadline_wall - now < reserve_s else 0.0], device=dev)
                if world > 1:
                    torch.distributed.all_reduce(flag)
                if float(flag) > 0:
                    on_val(validate())
                    stop = True
                    break
            epoch += 1
        if rank == 0:
            _save_ckpt(torch, eng, os.path.join(ckpt_dir, "latest.pt"), {"step": step, "epoch": epoch})
        open(os.path.join(status_dir, f"rank{rank}.done"), "w").write(str(step))
        if world > 1:
            torch.distributed.destroy_process_group()
    except Exception:
        import traceback
        log("FAILED\n" + traceback.format_exc())
        open(os.path.join(status_dir, f"rank{rank}.failed"), "w").write(traceback.format_exc())
        raise


def _logger(path):
    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        try:
            with open(path, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass
    return log


# ----------------------------------------------------------------------------- stream state
class _Stream:
    """World-agent bookkeeping for one rollout (ABIDES/agent/WorldAgent.py)."""

    __slots__ = ("key", "ptr", "k_t", "k_typ", "k_size", "k_px", "k_dir", "k_books", "t_wake",
                 "last_bid", "last_ask", "n_none", "n_noop", "norm", "n_ok", "n_scan", "book")

    def __init__(self, ctx, stats):
        self.key = ctx.key
        self.ptr = 0
        rows, books = np.asarray(ctx.rows), np.asarray(ctx.books)
        sel = _cond_select(rows, ctx.tod_s)
        hist = None
        if ctx.token in stats:
            self.norm = Norm(stats[ctx.token])
        else:
            # Deviation D4: a ticker without training data (unseen tickers) gets the same
            # statistics computed from its own same-day pre-cut history.
            hist = tuple(np.asarray(x) for x in ctx.history())
            hs = _cond_select(hist[0], ctx.tod_s)
            if len(hs) < SEQ + 1:
                hs = np.nonzero(kept_mask(hist[0][:, 1]))[0]
            self.norm = Norm(stats_from_rows(hist[0][hs], hist[1][hs], ctx.tick))
        if len(sel) < SEQ + 1:
            rows, books = hist if hist is not None else tuple(np.asarray(x) for x in ctx.history())
            sel = _cond_select(rows, ctx.tod_s)
            if len(sel) < SEQ + 1:      # too few RTH rows: let pre-open rows fill the window
                sel = np.nonzero(kept_mask(rows[:, 1]))[0]
        sel = sel[-(SEQ + 8):]
        self.k_t = list(rows[sel, 0])
        self.k_typ = list(rows[sel, 1])
        self.k_size = list(rows[sel, 3])
        self.k_px = list(rows[sel, 4])
        self.k_dir = list(rows[sel, 5])
        self.k_books = list(books[sel])
        self.t_wake = 0                 # the cut is the world agent's first generating wakeup
        b = books[-1]
        self.last_bid = int(b[2]) if b[2] != BID_DUMMY else None
        self.last_ask = int(b[0]) if b[0] != ASK_DUMMY else None
        self.n_none = 0
        self.n_ok = 0
        self.n_scan = 0
        self.n_noop = 0
        self.book = _L3Mirror(np.asarray(ctx.l3))

    def absorb(self, state):
        rows = state.rows
        n = len(rows)
        if n <= self.ptr:
            return
        r = np.asarray(rows[self.ptr:n])
        b = np.asarray(state.books[self.ptr:n])
        self.book.apply(r)
        m = kept_mask(r[:, 1])
        for i in np.nonzero(m)[0]:
            self.k_t.append(r[i, 0]); self.k_typ.append(r[i, 1]); self.k_size.append(r[i, 3])
            self.k_px.append(r[i, 4]); self.k_dir.append(r[i, 5]); self.k_books.append(b[i])
        self.ptr = n
        keep = SEQ + 8
        if len(self.k_t) > 4 * keep:
            for a in ("k_t", "k_typ", "k_size", "k_px", "k_dir", "k_books"):
                setattr(self, a, getattr(self, a)[-keep:])

    def window(self, tick):
        """Raw conditioning (orders [255, 6] in the window frame, books [256, 40], anchor)."""
        L = SEQ + 1
        t = np.array(self.k_t[-L:], dtype=np.int64)
        o, bb = order_features(t, np.array(self.k_typ[-L:]), np.array(self.k_size[-L:]),
                               np.array(self.k_px[-L:]), np.array(self.k_dir[-L:]),
                               np.array(self.k_books[-L:]))
        cur = np.asarray(self.k_books[-1], dtype=np.int64)
        anchor = float(anchors(cur, tick))
        cond = o[-COND:]                          # rows k-254 .. k (each with its previous book)
        books = np.concatenate([bb[-COND:], cur[None, :]], 0)   # + book before the target
        return cond, books, anchor


class _L3Mirror:
    """The stream's resting orders, kept from the context's L3 snapshot plus the engine's emitted
    rows (every visible book change is a row: 1 adds, 2/3/4 reduce or remove by id). Used only to
    answer the world agent's cancel-matching query without rebuilding the full L3 list each call;
    `_match_cancel` on BookView.l3() gives the same answer (checked in tests)."""

    __slots__ = ("lv", "px", "where")

    def __init__(self, l3):
        import bisect  # noqa: F401
        self.lv = {1: {}, -1: {}}          # side -> price -> {id: size} (insertion = time priority)
        self.px = {1: [], -1: []}          # side -> sorted prices
        self.where = {}                    # id -> (side, price)
        for oid, side, price, size in np.asarray(l3).reshape(-1, 4).tolist():
            self._add(int(oid), int(side), int(price), int(size))

    def _add(self, oid, side, price, size):
        import bisect
        q = self.lv[side].get(price)
        if q is None:
            q = self.lv[side][price] = {}
            bisect.insort(self.px[side], price)
        q[oid] = size
        self.where[oid] = (side, price)

    def _reduce(self, oid, size):
        import bisect
        w = self.where.get(oid)
        if w is None:
            return
        side, price = w
        q = self.lv[side][price]
        left = q[oid] - size
        if left > 0:
            q[oid] = left
            return
        del q[oid]
        del self.where[oid]
        if not q:
            del self.lv[side][price]
            ps = self.px[side]
            del ps[bisect.bisect_left(ps, price)]

    def apply(self, rows):
        for t, typ, oid, size, price, d in np.asarray(rows).reshape(-1, 6).tolist():
            if typ == 1:
                self._add(int(oid), int(d), int(price), int(size))
            elif 2 <= typ <= 4:
                self._reduce(int(oid), int(size))

    def _levels_book_order(self, prices_by_side):
        """[(side, price)] in ABIDES book order: asks best (lowest) first, then bids best first."""
        out = [(-1, p) for p in sorted(prices_by_side.get(-1, ()))]
        out += [(1, p) for p in sorted(prices_by_side.get(1, ()), reverse=True)]
        return out

    def match_cancel(self, price, size, want_side):
        """WorldAgent.py:566-578 / 589-601 on the mirror (see `_match_cancel`)."""
        import bisect
        for side in (-1, 1):
            q = self.lv[side].get(price)
            if q:
                best, bk = None, None
                for oid, sz in q.items():
                    k = abs(sz - size)
                    if bk is None or k < bk:
                        best, bk = oid, k
                return best
        if not self.px[want_side]:
            return None
        # nearest price over the whole book: candidates are the levels adjacent to `price`
        cand = {}
        dmin = None
        for side in (-1, 1):
            ps = self.px[side]
            j = bisect.bisect_left(ps, price)
            for p in ps[max(0, j - 1):j + 1]:
                d = abs(p - price)
                if dmin is None or d < dmin:
                    dmin, cand = d, {side: [p]}
                elif d == dmin:
                    cand.setdefault(side, []).append(p)
        best, bk = None, None
        for side, p in self._levels_book_order(cand):
            for oid, sz in self.lv[side][p].items():
                k = abs(sz - size)
                if bk is None or k < bk:
                    best, bk = oid, k
        return best


def _cond_select(rows, tod_s):
    tabs = tod_s + rows[:, 0] / 1e9
    return np.nonzero((tabs >= RTH_OPEN_S) & kept_mask(rows[:, 1]))[0]


# ----------------------------------------------------------------------------- generator
def _make_fast_denoiser(torch, nn_):
    """An exact algebraic rewrite of the TRADES denoiser forward for sampling (speed only).

    Upstream's self-attention (Transformer.py:451-479) with one head computes
    e[l, k] = (sum_j q[l, j]) * (sum_i k[k, i]) / sqrt(d)  (the einsum 'b h l j, b h k i -> b h l k')
    and then uses only the diagonal of softmax_k(e) ('b h l l, b h l j -> b h l j'), so
      * q and k enter only through their row sums: x @ Wq^T @ 1 = x . Wq.sum(0) (same for k);
      * the attention output is a per-token scalar times v, and to_out has no bias, so
        to_out(att * v) = att * (x @ (Wo @ Wv)^T).
    One GEMM [d -> d + 2] therefore replaces the q, k, v and out projections, and att_ll =
    exp(e_ll - logsumexp_k e_lk) replaces the full softmax + diagonal read. fc_noise and fc_var
    share one GEMM. LayerNorms, MLPs (train-mode dropout), embeddings are the upstream modules.
    Returns None when the structure differs (e.g. more than one head)."""
    F = torch.nn.functional
    try:
        blocks = list(nn_.layers.layers)
        if any(getattr(b, "num_heads", 0) != 1 for b in blocks) or nn_.gen_sequence_size != 1:
            return None
    except AttributeError:
        return None

    class FastBlock(torch.nn.Module):
        def __init__(self, b):
            super().__init__()
            d = b.d_model
            with torch.no_grad():
                W = torch.cat([b.to_out.weight @ b.to_v.weight,
                               (b.to_q.weight.sum(0) * (1 / (d ** 0.5)))[None, :],
                               b.to_k.weight.sum(0)[None, :]], 0)
            self.register_buffer("W", W.detach().clone())
            self.d = d
            self.mlp, self.ln1, self.ln2 = b.mlp, b.layer_norm1, b.layer_norm2

        def forward(self, x):
            z = F.linear(x, self.W)
            vo, qs, ks = z[..., :self.d], z[..., self.d], z[..., self.d + 1]
            att = torch.exp(qs * ks - torch.logsumexp(qs[..., :, None] * ks[..., None, :], dim=-1))
            out_att = self.ln1(torch.nan_to_num(att)[..., None] * vo + x)
            return self.ln2(self.mlp(out_att) + out_att)

    class FastNN(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.register_buffer("pos", m.pos_embed.detach().clone())
            self.register_buffer("temb", m.t_embedder.detach().clone())
            self.ln = m.layer_norm
            self.blocks = torch.nn.ModuleList([FastBlock(b) for b in m.layers.layers])
            with torch.no_grad():
                self.register_buffer("Wh", torch.cat([m.fc_noise.weight, m.fc_var.weight], 0).detach().clone())
                self.register_buffer("bh", torch.cat([m.fc_noise.bias, m.fc_var.bias], 0).detach().clone())
            self.out = m.output_size

        def forward(self, x, cond_orders, t, cond_lob):
            full = torch.cat([torch.cat([cond_orders, x], dim=1), cond_lob], dim=-1) + self.pos
            full = self.ln(full + self.temb[t][:, None, :])
            for b in self.blocks:
                full = b(full)
            h = F.linear(full.reshape(full.shape[0], -1), self.Wh, self.bh)
            return h[:, None, :self.out], h[:, None, self.out:]

    return FastNN(nn_)


_CC_SET = False


def _use_compile_cache(ckpt_dir, populate=False):
    """Point inductor / triton at a compile cache. At fit time (populate=True) the cache is written
    into ckpt_dir/compile_cache; a sampling process copies it to its private temp dir (the ckpt dir
    is read-only there) so each shard skips most of the ~7 s per batch-size compile."""
    global _CC_SET
    if _CC_SET:
        return
    _CC_SET = True
    src = os.path.join(ckpt_dir, "compile_cache")
    if populate:
        dst = src
        os.makedirs(dst, exist_ok=True)
    else:
        if not os.path.isdir(src):
            return
        import shutil
        import tempfile
        dst = tempfile.mkdtemp(prefix="trades_cc_")
        try:
            shutil.copytree(src, dst, dirs_exist_ok=True)
        except OSError:
            return
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(dst, "inductor")
    os.environ["TRITON_CACHE_DIR"] = os.path.join(dst, "triton")


class Generator:
    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir
        self._model = None
        self._streams = {}
        self.stats = {"none_size": 0, "none_depth": 0, "none_cancel": 0, "noop_zero": 0,
                      "rounds": 0, "calls": 0, "orders": 0, "draws": 0, "scanned": 0, "gpu_s": 0.0, "call_s": 0.0, "empty": 0}

    # -------------------------------------------------------------- fit
    def fit(self, train, meter, seed: int) -> None:
        t0 = time.time()
        deadline_wall = t0 + meter.remaining()
        ckpt_dir = meter.ckpt_dir or self.ckpt_dir
        scratch = os.path.join(meter.scratch_dir, "trades")
        status = os.path.join(scratch, "status")
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(status, exist_ok=True)
        log = _logger(os.path.join(status, "fit.log"))
        np.random.seed(seed % (2**32))
        random.seed(seed)
        ds = _build_dataset(train, scratch, seed, log)
        st = {"token_list": ds["tokens"], "tokens": ds["stats"], "val_day": ds["val_day"]}
        json.dump(st, open(os.path.join(ckpt_dir, "stats.json"), "w"), indent=1)
        json.dump({"arm": "TRADES", "upstream": f"DeepMarket@{UPSTREAM_COMMIT}", "seed": seed},
                  open(os.path.join(ckpt_dir, "meta.json"), "w"))
        log(f"prep took {time.time() - t0:.0f}s")
        world = max(1, int(getattr(meter, "n_gpus", 1) or 1))
        # closing validation: 100 x 512 windows x 100 denoiser passes, split over ranks
        reserve = 60.0 + 600.0 / world + 90.0 * WARM_BUCKETS / 4  # closing validation (7.5 min on 1 GPU) + compile-cache warm-up
        ok = self._run_ranks(world, scratch, ckpt_dir, seed, deadline_wall, reserve, status, log)
        if not ok and world > 1:
            log("multi-GPU training failed to start; falling back to one GPU")
            ok = self._run_ranks(1, scratch, ckpt_dir, seed, deadline_wall, reserve, status, log)
        if not ok:
            log("forked training failed; training in-process")
            _train_worker(0, 1, scratch, ckpt_dir, seed, deadline_wall, reserve, status)
        if not os.path.exists(os.path.join(ckpt_dir, "model.pt")) and os.path.exists(os.path.join(ckpt_dir, "latest.pt")):
            os.replace(os.path.join(ckpt_dir, "latest.pt"), os.path.join(ckpt_dir, "model.pt"))
        if SAMPLER == "fast":
            self._warm_compile_cache(ckpt_dir, deadline_wall, log)
        log(f"fit done in {time.time() - t0:.0f}s")

    @staticmethod
    def _warm_compile_cache(ckpt_dir, deadline_wall, log):
        """After training (all ranks have exited, so this process may now use CUDA): compile and
        capture the sampler once per batch bucket into ckpt_dir/compile_cache. Optional speed-up;
        failures and a short budget just leave sampling to compile on its own."""
        try:
            _use_compile_cache(ckpt_dir, populate=True)
            g = Generator(ckpt_dir)
            g._load()
            for b in GRAPH_BUCKETS[:WARM_BUCKETS]:
                if deadline_wall - time.time() < 40:
                    break
                c = np.zeros((b, COND, LEN_ORDER), np.float32)
                g._sample_fast(c, np.zeros((b, SEQ, 40), np.float32))
            log(f"compile cache warmed: {sorted(g._graphs)}")
        except Exception as e:
            log(f"compile cache warm-up skipped: {e!r}"[:300])

    @staticmethod
    def _run_ranks(world, scratch, ckpt_dir, seed, deadline_wall, reserve, status, log):
        import multiprocessing as mp
        for f in os.listdir(status):
            if f.endswith((".done", ".failed")):
                os.remove(os.path.join(status, f))
        try:
            os.remove(os.path.join(scratch, "ddp_init"))
        except OSError:
            pass
        ctx = mp.get_context("fork")
        procs = [ctx.Process(target=_train_worker,
                             args=(r, world, scratch, ckpt_dir, seed, deadline_wall, reserve, status))
                 for r in range(world)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        done = all(os.path.exists(os.path.join(status, f"rank{r}.done")) for r in range(world))
        if not done:
            log(f"ranks exit codes {[p.exitcode for p in procs]}")
        # a rank that trained but died late still leaves a usable checkpoint
        return done or os.path.exists(os.path.join(ckpt_dir, "model.pt"))

    # -------------------------------------------------------------- sampling
    def _load(self):
        if self._model is not None:
            return
        if SAMPLER == "fast":
            _use_compile_cache(self.ckpt_dir)
        import torch
        # Deviation D15: TF32 matmuls at sampling (upstream samples in fp32; it trains in TF32).
        # Numeric-only; +44% denoiser throughput on H100, needed to fit the 1.5 h sampling cap.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        up = _up()
        cfg = _make_config(up)
        self._torch = torch
        eng = up.DiffusionEngine(cfg)
        sd = torch.load(os.path.join(self.ckpt_dir, "model.pt"), map_location="cpu", weights_only=True)
        eng.load_state_dict(sd["state_dict"])
        eng = eng.to(up.cst.DEVICE)
        # WorldAgent receives the Lightning module straight from load_from_checkpoint, which
        # leaves it in train mode (no .eval() anywhere in ABIDES/): dropout stays active.
        eng.train()
        for p in eng.parameters():
            p.requires_grad = False
        self._eng = eng
        self._dev = up.cst.DEVICE
        self._stats = json.load(open(os.path.join(self.ckpt_dir, "stats.json")))["tokens"]
        self._type_w = eng.type_embedder.weight.data.detach().cpu().numpy().astype(np.float32)
        self._graphs, self._graphs_ok = {}, True
        if SAMPLER == "fast":
            self._compile_denoiser()
        self._model = True

    def _compile_denoiser(self):
        """torch.compile (inductor) of the TRADES denoiser module: kernel fusion only, the same
        forward. Dynamo re-reads the module source, so the upstream top-level packages are made
        importable in this (sampling) process unless the names are already taken."""
        torch = self._torch
        for k, v in _UP.mods.items():
            sys.modules.setdefault(k, v)
        self._fast_nn = None
        if FAST_DENOISER:
            fn = _make_fast_denoiser(torch, self._eng.diffuser.NN)
            if fn is not None:
                self._fast_nn = fn.to(self._dev).train()
        self._nn_eager = self._fast_nn if self._fast_nn is not None else self._eng.diffuser.NN
        try:
            import torch._inductor.config as icfg
            icfg.compile_threads = 1          # compile in-process (no worker pool in the sandbox)
            import torch._dynamo.config as dcfg
            dcfg.cache_size_limit = max(dcfg.cache_size_limit, 2 * len(GRAPH_BUCKETS))
            if self._fast_nn is not None:
                self._fast_nn = torch.compile(self._fast_nn, dynamic=False)
            else:
                self._eng.diffuser.NN = torch.compile(self._eng.diffuser.NN, dynamic=False)
        except Exception as e:
            print(json.dumps({"trades_compile_failed": repr(e)[:300]}), flush=True)

    def begin_cut(self, contexts) -> None:
        self._load()
        keep = {c.key for c in contexts}
        self._streams = {k: v for k, v in self._streams.items() if k in keep}

    def _sample(self, cond, lob):
        """DiffusionEngine.sample -> GaussianDiffusion.ddpm_sample (gaussian_diffusion.py:127-141)
        with the L_simple / L_vlb bookkeeping of ddpm_single_step removed: those terms read
        noise_t.detach() and draw no random numbers, so the returned x_t is unchanged."""
        torch = self._torch
        eng = self._eng
        dif = eng.diffuser
        dev = self._dev
        cond = torch.from_numpy(cond.astype(np.float32)).to(dev)
        lob = torch.from_numpy(lob.astype(np.float32)).to(dev)
        x = torch.zeros(cond.shape[0], 1, LEN_ORDER, device=dev, dtype=torch.float32)
        with torch.no_grad():
            x_0, cond_orders = eng.type_embedding(x, cond)
            x_0 = torch.zeros_like(x_0)
            orig_cond_orders = cond_orders.detach().clone()
            orig_cond_lob = lob.detach().clone()
            T = dif.num_diffusionsteps
            t = torch.full(size=(x_0.shape[0],), fill_value=T - 1, device=dev, dtype=torch.int64)
            x_t, noise = dif.forward_reparametrized(x_0, t)
            x_t_orig = x_t
            gs, d = dif.gen_seq_size, x_0.shape[-1]
            for _ in range(T - 1, -1, -1):
                x_t_aug, c_o, c_l = dif.augment(x_t, orig_cond_orders, orig_cond_lob)
                # Deviation D17: upstream (gaussian_diffusion.py:135-139) passes x_t_orig, the initial
                # x_T, to every posterior step, so the chain never advances and samples ~ x_T. The
                # anchor uses standard ancestral DDPM: each posterior uses the CURRENT x_t.
                x_prev = x_t_orig if KEEP_UPSTREAM_XT_ORIG else x_t
                x_t = self._ddpm_step(x_t_aug, x_prev, t, c_o, c_l, gs, d)
                t -= 1
        return x_t[:, 0, :].float().cpu().numpy()

    # ---------------------------------------------------------------- fast sampler (speed only)
    def _chain(self, cond, lob):
        """The same ancestral DDPM chain as `_sample` (D17), written for speed:
        * Gaussian draws come from the CUDA generator instead of torch.distributions on the CPU
          (same N(0, 1), different random stream);
        * the conditioning tokens' augmentations (per-token MLPs of the constant conditioning
          orders and books) are computed once instead of in every step;
        * per-step schedule constants are scalars instead of repeated tensors, and the t = 0
          noise is masked arithmetically instead of by data-dependent indexing (no host sync).
        The denoiser (TRADES.forward incl. its attention einsums, train-mode dropout) and the
        posterior arithmetic of ddpm_single_step are unchanged. Graph-capturable."""
        torch = self._torch
        eng = self._eng
        dif = eng.diffuser
        aug = dif.feature_augmenter
        nn_ = self._fast_nn if getattr(self, "_fast_nn", None) is not None else dif.NN
        B = cond.shape[0]
        T = dif.num_diffusionsteps
        x = torch.zeros(B, 1, LEN_ORDER, device=cond.device, dtype=torch.float32)
        x_0, cond_orders = eng.type_embedding(x, cond)
        c_aug = aug.fwd_mlp(cond_orders)                    # [B, 255, 64], constant
        l_aug = aug.fwd_cond_lob(lob)                       # [B, 256, 64], constant
        d = x_0.shape[-1]
        acp = dif.alphas_cumprod
        x_t = torch.sqrt(1 - acp[T - 1]) * torch.randn(B, 1, d, device=cond.device)
        for i in range(T - 1, -1, -1):
            t = torch.full((B,), i, device=cond.device, dtype=torch.int64)
            x_aug = aug.fwd_mlp(x_t)
            noise_t, v = nn_(x_aug, c_aug, t, l_aug)
            noise_t, v = dif.deaugment(noise_t, v)
            beta_t = dif.betas[i]
            alpha_t = 1 - beta_t
            frac = (v + 1) / 2
            log_var_t = frac * torch.log(beta_t) + (1 - frac) * dif.posterior_log_var_clipped[i]
            std_t = torch.sqrt(torch.exp(log_var_t))
            z = torch.randn(B, 1, d, device=cond.device)
            if i == 0:
                z = z * 0.0
            x_t = 1 / torch.sqrt(alpha_t) * (x_t - (beta_t / torch.sqrt(1 - acp[i]) * noise_t)) + (std_t * z)
        return x_t[:, 0, :]

    def _sample_fast(self, cond, lob):
        """Runs `_chain` through a CUDA graph per padded batch size (rows are independent in the
        denoiser, so padding rows are computed and dropped). Falls back to eager `_chain`."""
        torch = self._torch
        n = cond.shape[0]
        bucket = next((b for b in GRAPH_BUCKETS if b >= n), None)
        dev = self._dev
        c = torch.from_numpy(cond.astype(np.float32))
        lb = torch.from_numpy(lob.astype(np.float32))
        if bucket is None or not self._graphs_ok:
            with torch.no_grad():
                return self._chain(c.to(dev), lb.to(dev)).float().cpu().numpy()
        gr = self._graphs.get(bucket)
        if gr is None:
            try:
                tc = time.time()
                gr = self._capture(bucket)
                self.stats["capture_s"] = self.stats.get("capture_s", 0.0) + time.time() - tc
            except Exception as e:
                # compile or capture unsupported here: drop the compiled module, retry eager graphs,
                # then plain eager; all are the same computation
                print(json.dumps({"trades_capture_failed": repr(e)[:300]}), flush=True)
                eager = getattr(self, "_nn_eager", None)
                cur = self._fast_nn if getattr(self, "_fast_nn", None) is not None else self._eng.diffuser.NN
                if eager is not None and cur is not eager:
                    if getattr(self, "_fast_nn", None) is not None:
                        self._fast_nn = eager
                    else:
                        self._eng.diffuser.NN = eager
                    self._graphs = {}
                    return self._sample_fast(cond, lob)
                self._graphs_ok = False
                with torch.no_grad():
                    return self._chain(c.to(dev), lb.to(dev)).float().cpu().numpy()
            self._graphs[bucket] = gr
        g, s_cond, s_lob, s_out = gr
        s_cond[:n].copy_(c, non_blocking=True)
        s_lob[:n].copy_(lb, non_blocking=True)
        if n < bucket:
            s_cond[n:, :, 1] = 0.0                 # valid type ids for the padding rows
        g.replay()
        return s_out[:n].float().cpu().numpy()

    def _capture(self, B):
        torch = self._torch
        dev = self._dev
        s_cond = torch.zeros(B, COND, LEN_ORDER, device=dev)
        s_lob = torch.zeros(B, SEQ, 40, device=dev)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st), torch.no_grad():
            for _ in range(2):                     # warm-up (cuBLAS workspaces, allocator)
                self._chain(s_cond, s_lob)
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            s_out = self._chain(s_cond, s_lob)
        return (g, s_cond, s_lob, s_out)

    def _ddpm_step(self, x_t_aug, x_t, t, cond_orders, cond_lob, gs, d):
        """GaussianDiffusion.ddpm_single_step (gaussian_diffusion.py:148-189), sampling part."""
        torch = self._torch
        dif = self._eng.diffuser
        from einops import repeat
        beta_t = dif.betas[t]
        alpha_t = 1 - beta_t
        alpha_cumprod_t = dif.alphas_cumprod[t]
        beta_t = repeat(beta_t, 'b -> b l d', l=gs, d=d)
        alpha_t = repeat(alpha_t, 'b -> b l d', l=gs, d=d)
        alpha_cumprod_t = repeat(alpha_cumprod_t, 'b -> b l d', l=gs, d=d)
        noise_t, v = dif.NN(x_t_aug, cond_orders, t, cond_lob)
        if dif.IS_AUGMENTATION:
            noise_t, v = dif.deaugment(noise_t, v)
        frac = (v + 1) / 2
        max_log = torch.log(beta_t)
        min_log = dif.posterior_log_var_clipped[t]
        min_log = repeat(min_log, 'b -> b l d', l=gs, d=d)
        log_var_t = frac * max_log + (1 - frac) * min_log
        var_t = torch.exp(log_var_t)
        std_t = torch.sqrt(var_t)
        z = torch.distributions.normal.Normal(0, 1).sample(x_t.shape).to(self._dev, non_blocking=True)
        indexes = torch.where(t == 0)
        z[indexes] = 0.0
        return 1 / torch.sqrt(alpha_t) * (x_t - (beta_t / torch.sqrt(1 - alpha_cumprod_t) * noise_t)) + (std_t * z)

    def _postprocess(self, g, s: _Stream, top, l3):
        """WorldAgent._postprocess_generated_TRADES (WorldAgent.py:493-614) in the relative frame;
        empty book levels are tested explicitly instead of ABIDES' price == 0."""
        n = s.norm.d
        direction = -1 if g[6] < 0 else 1
        order_type = int(np.argmin(np.sum(np.abs(self._type_w - g[1:4]), axis=1))) + 1
        if order_type in (2, 3):
            order_type += 1
        size = round(float(g[4]) * n["std_size"] + n["mean_size"], 0)
        depth = round(float(g[7]) * n["std_depth"] + n["mean_depth"], 0)
        tsec = float(g[0]) * n["std_time"] + n["mean_time"]
        if size < 0 or size > 1000:
            self.stats["none_size"] += 1
            return None
        if tsec <= 0:
            tsec = 0.0000001
        ask_p, bid_p = top[0::4], top[2::4]
        ask_ok, bid_ok = ask_p != ASK_DUMMY, bid_p != BID_DUMMY
        order_id, price = 0, 0
        if order_type == 1:
            if direction == 1:
                if bid_ok[0]:
                    s.last_bid = int(bid_p[0])
                bp = s.last_bid if s.last_bid is not None else 0
                price = bp - depth * DEPTH_UNIT
                if bid_ok[-1] and price < bid_p[-1]:
                    self.stats["none_depth"] += 1
                    return None
            else:
                if ask_ok[0]:
                    s.last_ask = int(ask_p[0])
                ap = s.last_ask if s.last_ask is not None else 0
                price = ap + depth * DEPTH_UNIT
                if ask_ok[-1] and price > ask_p[-1]:
                    self.stats["none_depth"] += 1
                    return None
        elif order_type == 3:
            if direction == 1:
                if not bid_ok[0]:
                    self.stats["none_cancel"] += 1
                    return None
                s.last_bid = int(bid_p[0])
                price = bid_p[0] - depth * DEPTH_UNIT
                want_side = 1
            else:
                if not ask_ok[0]:
                    self.stats["none_cancel"] += 1
                    return None
                s.last_ask = int(ask_p[0])
                price = ask_p[0] + depth * DEPTH_UNIT
                want_side = -1
            order_id = s.book.match_cancel(price, size, want_side)
            if CHECK_MIRROR:
                ref = _match_cancel(l3(), price, size, want_side)
                self.stats["mirror_checks"] = self.stats.get("mirror_checks", 0) + 1
                if ref != order_id:
                    self.stats["mirror_mismatch"] = self.stats.get("mirror_mismatch", 0) + 1
            if order_id is None:
                self.stats["none_cancel"] += 1
                return None
        elif order_type == 4:
            price = ask_p[0] if direction == 1 else bid_p[0]
            order_id = 0
            direction = -direction
        return (tsec, order_type, order_id, size, price, direction)

    def propose(self, states, max_rows, rng):
        self._load()
        torch = self._torch
        self.stats["calls"] += 1
        seed = int(rng.integers(0, 2**62)) if hasattr(rng, "integers") else int(rng.random() * 2**62)
        torch.manual_seed(seed)
        out = [[] for _ in states]
        streams = []
        for st in states:
            s = self._streams.get(st.context.key)
            if s is None or len(st.rows) < s.ptr:
                s = _Stream(st.context, self._stats)
                self._streams[st.context.key] = s
            s.absorb(st)
            streams.append(s)
        live = list(range(len(states)))
        tops = [st.book.top(10) for st in states]
        l3s = [_Cached(st.book.l3) for st in states]   # the book does not change within a call
        rounds = 0
        win = {}
        t_call = time.time()
        # Upstream redraws from the SAME conditional until a draw is valid (the window does not
        # change: invalid draws place nothing, and a quantity-0 draw only advances the clock).
        # Each stream draws m_i i.i.d. candidates in ONE batched denoising run per call, scanned
        # in order; a stream whose candidates all fail places nothing this call and redraws from
        # the same conditional in the next call (same book, same clock), so the distribution of
        # what it places is unchanged. m_i is ~2x the expected draws per valid order, tripled for
        # a stream that came up empty (so the driver's 3-empty-calls fallback stays ~1e-6), and
        # raised to fill the smallest batch when only a few streams are left.
        acc_g = (self.stats["orders"] + 1.0) / (self.stats["scanned"] + 2.0)
        windows = {}
        rounds = 0
        todo = list(live)
        while todo and rounds < MAX_RESAMPLE_ROUNDS:
            rounds += 1
            ms = []
            for i in todo:
                s = streams[i]
                acc = (s.n_ok + 4.0 * acc_g) / (s.n_scan + 4.0)      # per stream, shrunk to global
                m = math.ceil(CAND_PER_ACC / max(acc, 0.02)) * (2 ** min(s.n_none, 3))
                if rounds > 1:
                    m = max(m, 4)      # an at-risk stream's in-call redraws
                ms.append(max(1, min(MAX_CANDIDATES, m)))
            cond = np.empty((len(todo), COND, LEN_ORDER))
            lob = np.empty((len(todo), SEQ, 40))
            for j, i in enumerate(todo):
                if i not in windows:
                    c, b, a = streams[i].window(states[i].context.tick)
                    windows[i] = (streams[i].norm.orders(c, a), streams[i].norm.books(b, a))
                cond[j], lob[j] = windows[i]
            reps = np.array(ms)
            t0 = time.time()
            sampler = self._sample_fast if SAMPLER == "fast" else self._sample
            gen = sampler(np.repeat(cond, reps, axis=0), np.repeat(lob, reps, axis=0))
            self.stats["gpu_s"] += time.time() - t0
            self.stats["draws"] += len(gen)
            off = 0
            again = []
            for j, i in enumerate(todo):
                s, st = streams[i], states[i]
                placed = False
                for k in range(ms[j]):
                    self.stats["scanned"] += 1
                    s.n_scan += 1
                    o = self._postprocess(gen[off + k], s, tops[i], l3s[i])
                    if o is None:
                        continue
                    a = self._place(o, s, st)
                    if a is None:      # quantity 0: WorldAgent ignores it, time still passes
                        continue
                    out[i].append(a)
                    s.n_ok += 1
                    placed = True
                    break
                off += ms[j]
                if placed:
                    s.n_none = 0
                elif s.n_none >= 1:
                    again.append(i)    # a second empty call in a row: keep drawing now
                else:
                    s.n_none += 1      # first empty call: redraw (same conditional) next call
                    self.stats["empty"] += 1
            todo = again
        self.stats["rounds"] += rounds
        self.stats["call_s"] += time.time() - t_call
        if self.stats["calls"] % 50 == 1:
            print(json.dumps({"trades_stats": self.stats}), flush=True)
        return out

    def _place(self, o, s: _Stream, st):
        """WorldAgent.wakeup / placeOrder timing (WorldAgent.py:148-191, 225-272): an order
        generated at wakeup W is placed at W + d + 1us, and the next wakeup is the placement time
        + d + 1us again, so consecutive generated orders are d_k + d_{k+1} + 2us apart."""
        from_api = _api()
        tsec, typ, oid, size, price, direction = o
        d_ns = int(round(tsec * 1e9))
        t_place = max(s.t_wake + d_ns + 1000, int(st.book.t))
        s.t_wake = t_place + d_ns + 1000
        self.stats["orders"] += 1
        q = int(size)
        if q <= 0:
            self.stats["noop_zero"] += 1
            return None
        side = 1 if direction != -1 else -1
        if typ == 1:
            return from_api.Action.limit(t_place, side, int(price), q)
        if typ == 3:
            return from_api.Action.delete(t_place, int(oid))
        if typ == 4:
            # placeOrder type 4: is_buy_order = not (direction != -1) for the flipped direction
            return from_api.Action.market(t_place, -side, q)
        return None


class _Cached:
    def __init__(self, fn):
        self.fn, self.v = fn, None

    def __call__(self):
        if self.v is None:
            self.v = np.asarray(self.fn())
        return self.v


def _match_cancel(l3, price, size, want_side):
    """WorldAgent.py:566-578 / 589-601: an order at exactly `price` (any side) with the size
    closest to the generated one; else, if the wanted side has any order, the order closest in
    (price, size) over the whole book; else None. Iteration order = ABIDES' (asks then bids,
    best level first, FIFO), and min() keeps the first minimum, as upstream."""
    if l3 is None or len(l3) == 0:
        return None
    l3 = np.asarray(l3)
    same = np.nonzero(l3[:, 2] == price)[0]
    if len(same):
        k = same[int(np.argmin(np.abs(l3[same, 3] - size)))]
        return int(l3[k, 0])
    if not np.any(l3[:, 1] == want_side):
        return None
    key_p = np.abs(l3[:, 2].astype(np.float64) - float(price))
    key_q = np.abs(l3[:, 3].astype(np.float64) - float(size))
    k = int(np.lexsort((key_q, key_p))[0])   # lexsort is stable: first minimum in book order
    return int(l3[k, 0])


_API = None


def _api():
    global _API
    if _API is None:
        from lobkit import api as _a
        _API = _a
    return _API
