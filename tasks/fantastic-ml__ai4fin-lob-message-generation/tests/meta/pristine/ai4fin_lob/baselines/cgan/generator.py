"""CGAN baseline arm: port of DeepMarket @ 8f1f89b, models/gan + WorldAgent.

Conditional Wasserstein GAN of the arXiv 2210.09897 lineage (Coletta et al., "Learning to simulate
realistic limit order book markets from data as a World Agent", ICAIF 2022) as implemented in
github.com/LeonardoBerti00/DeepMarket @ 8f1f89b7285c79a73f528b88b60f74ce58faadc4 (MIT), the
implementation behind the CGAN rows of the TRADES paper (TSLA 3.453, INTC 0.699) and LOB-Bench.
The networks (models/gan/cgan.py), the training engine (models/gan/gan_engine.py: WGAN critic with
weight clipping, generator step, order post-processing) are imported from the read-only upstream
checkout at $LOB_UPSTREAM/deepmarket. The world-agent loop (ABIDES/agent/WorldAgent.py: gamma
inter-arrival offsets, depth -> price, cancel matching, wakeup timing) is ported here on top of the
trusted engine. Every ported line and every deviation is listed in PROVENANCE.md.

Representation (utils/utils_data.py preprocess_data, CGAN branch): per LOBSTER message of type
1 / 3 / 4, order features [event -1/0/1, size, direction (aggressor for executions), depth,
cancel_depth, quantity_100, quantity_type] and 9 market features of the book before it
[vol_imbalance_1, vol_imbalance_5, abs_volume_1, abs_volume_5, spread, order_sign_imbalance_256,
order_sign_imbalance_128, returns_1, returns_50]. The generator maps (LSTM summary of the last 256
market-feature rows, noise) to the next order.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
import types

import numpy as np

UPSTREAM_NAME = "deepmarket"
UPSTREAM_COMMIT = "8f1f89b7285c79a73f528b88b60f74ce58faadc4"
_UP_TOPLEVEL = ("constants", "configuration", "utils", "models", "preprocessing")
RTH_OPEN_S = 34200.0
ASK_DUMMY = 9999999999
BID_DUMMY = -9999999999
SEQ = 256
LEN_ORDER_CGAN = 7
N_MKT = 9
DEPTH_UNIT = 100
MAX_ROWS_PER_TICKER_DAY = 400_000
VAL_BATCHES, VAL_BATCH = 100, 512
CKPT_BATCH_IDX = 8000                 # gan_engine.py:102 (checkpoint at batch_idx == 8000)
CKPT_EVERY_S = 900.0
MAX_RESAMPLE_ROUNDS = 32
GAMMA_MAX_DIFFS = 200_000


# ----------------------------------------------------------------------------- upstream import
_UP = None


def _upstream_dir():
    root = os.environ.get("LOB_UPSTREAM", "/opt/upstream")
    return os.path.join(root, UPSTREAM_NAME)


def _up():
    global _UP
    if _UP is not None:
        return _UP
    path = _upstream_dir()
    os.environ.setdefault("MPLBACKEND", "Agg")
    if "wandb" not in sys.modules:
        sys.modules["wandb"] = types.ModuleType("wandb")   # only used when IS_WANDB
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in _UP_TOPLEVEL}
    sys.path.insert(0, path)
    try:
        import constants as cst
        import configuration
        from models.gan.gan_engine import GANEngine
        from models.gan.CGAN_hparam import HP_CGAN_FIXED
    finally:
        sys.path.remove(path)
        mods = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in _UP_TOPLEVEL}
        sys.modules.update(saved)
    _UP = types.SimpleNamespace(cst=cst, Configuration=configuration.Configuration, GANEngine=GANEngine,
                                HP_FIXED=HP_CGAN_FIXED, mods=mods)
    return _UP


def _make_config(up):
    """configuration.Configuration() for CHOSEN_MODEL = CGAN with run.run()'s HP_CGAN_FIXED."""
    cfg = up.Configuration()
    cst = up.cst
    cfg.CHOSEN_MODEL = cst.Models.CGAN
    HP = cst.LearningHyperParameter
    for p in HP:
        if p.value in up.HP_FIXED:
            cfg.HYPER_PARAMETERS[p] = up.HP_FIXED[p.value]
    # GANEngine.post_process_order has TSLA thresholds (0.1, 0.35) and one generic branch
    # (0.15, 0.95) for every other stock; a pooled model of non-TSLA stocks takes the generic one.
    cfg.CHOSEN_STOCK = [cst.Stocks.INTC]
    cfg.FILENAME_CKPT = "CGAN_lobgen"
    cfg.IS_WANDB = False
    return cfg


# ----------------------------------------------------------------------------- representation
def _tick_at(px_abs):
    return 100 if px_abs >= 10000 else 1


def kept_mask(types_):
    t = np.asarray(types_)
    return (t == 1) | (t == 3) | (t == 4)


def _empty_px(p, s):
    return (p == ASK_DUMMY) | (p == BID_DUMMY) | ((p == 0) & (s == 0))


def order_base(t_ns, typ, size, price, dirn, books_after):
    """Common part of preprocess_data (utils_data.py:237-301) on KEPT rows: depth, then drop row 0.
    Returns per-row (typ, size, price, dir_raw, depth) and books_after for rows 1..n-1."""
    typ = np.asarray(typ)
    dirn = np.asarray(dirn, dtype=np.int64)
    price = np.asarray(price, dtype=np.int64)
    books_after = np.asarray(books_after, dtype=np.int64)
    n = len(typ)
    idx = np.arange(n)
    idx = np.where(typ == 1, idx, idx - 1)
    idx[idx < 0] = 0
    bid = books_after[idx, 2]
    ask = books_after[idx, 0]
    depth = np.maximum(np.where(dirn == 1, (bid - price) // DEPTH_UNIT, (price - ask) // DEPTH_UNIT), 0)
    s = slice(1, None)
    return typ[s], np.asarray(size, np.int64)[s], price[s], dirn[s], depth[s], books_after[s]


def _book_feats(bb):
    """vi1, vi5, av1, av5, spread, mid of books (utils_data.py:322-342 / WorldAgent.py:822-828)."""
    bb = np.asarray(bb, dtype=np.float64)
    sz = bb[:, 1::2]
    px = bb[:, 0::2]
    with np.errstate(divide="ignore", invalid="ignore"):
        vi1 = sz[:, 1] / (sz[:, 1] + sz[:, 0])
        b5 = sz[:, 1:10:2].sum(1)
        a5 = sz[:, 0:10:2].sum(1)
        vi5 = b5 / (b5 + a5)
    av1 = sz[:, 1] + sz[:, 0]
    av5 = sz[:, :10].sum(1)
    spread = px[:, 0] - px[:, 1]
    mid = (px[:, 0] + px[:, 1]) / 2
    return vi1, vi5, av1, av5, spread, mid


def _pct_change(x, k):
    out = np.full(len(x), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[k:] = x[k:] / x[:-k] - 1.0
    return out


def _shift(x, k, fill=np.nan):
    out = np.full(len(x), fill, dtype=np.float64)
    if k > 0:
        out[k:] = x[:-k]
    elif k < 0:
        out[:k] = x[-k:]
    else:
        out[:] = x
    return out


def cgan_features(t_ns, typ, size, price, dirn, books_after, price_offset=0.0):
    """Port of preprocess_data (CGAN branch, utils_data.py:302-373) on KEPT rows (types 1/3/4).
    Returns (orders [m, 7], market [m, 9]) raw (before the z-scores of normalize_order_cgan /
    z_score_market_features), m = n - 1 - 256. `price_offset` is added to book prices for the
    returns only (0 for training data, which is absolute)."""
    typ, size, price, d_raw, depth, ba = order_base(t_ns, typ, size, price, dirn, books_after)
    m = len(typ)
    # cancel_depth: interleaved level index of the price in the previous book (utils_data.py:303-314)
    prev = np.empty_like(ba)
    prev[1:] = ba[:-1]
    prev[0] = ba[0]                                      # shift(1).fillna(method='bfill')
    pp = prev[:, 0::2]                                   # [ask1, bid1, ask2, bid2, ...]
    cd = np.zeros(m, dtype=np.float64)
    rows3 = np.nonzero(typ == 3)[0]
    if len(rows3):
        hit = pp[rows3] == price[rows3, None]
        # dict(zip(row, ...)) keeps the LAST position of a repeated price
        last = 19 - np.argmax(hit[:, ::-1], axis=1)
        cd[rows3] = np.where(hit.any(1), last, 0.0)      # missing -> NaN -> fillna(0)
    q100 = np.where(size % 100 == 0, size // 100, 0).astype(np.float64)
    qtype = np.where(size % 100 == 0, -1.0, 1.0)
    # books shifted by one row, first row zeros (utils_data.py:320)
    bb = np.zeros_like(ba)
    bb[1:] = ba[:-1]
    vi1, vi5, av1, av5, spread, mid = _book_feats(bb)
    mid = np.where(np.arange(m) > 0, mid + price_offset, mid)
    cum = np.cumsum(d_raw).astype(np.float64)
    osi256 = cum - _shift(cum, 256, 0.0)
    osi128 = _shift(cum, 128, 0.0) - _shift(cum, 256, 0.0)
    r1 = _shift(_pct_change(mid, 1), -1)
    r50 = _shift(_pct_change(mid, 50), -50)
    ev = np.select([typ == 1, typ == 3, typ == 4], [-1.0, 0.0, 1.0], 0.0)
    d = d_raw * np.where(typ == 4, -1, 1)
    orders = np.stack([ev, size.astype(np.float64), d.astype(np.float64), depth.astype(np.float64),
                       cd, q100, qtype], 1)[256:]
    market = np.stack([vi1, vi5, av1, av5, spread, osi256, osi128, r1, r50], 1)[256:]
    market = np.where(np.isnan(market), 0.0, market)     # fillna(0)
    market = np.where(np.isfinite(market), market, 0.0)  # (+-inf only from a zero mid)
    return orders, market


_STAT_KEYS = ("size", "depth", "cancel_depth", "size_100", "spread", "returns", "vol_imb", "abs_vol")


STAT_SAMPLE_ROWS = 20_000
CLIP_Q = 0.001


def _stat_samples(orders, market, n_max=STAT_SAMPLE_ROWS, seed=0):
    idx = np.arange(len(orders))
    if len(idx) > n_max:
        idx = np.sort(np.random.default_rng(seed).choice(idx, n_max, replace=False))
    o, m = orders[idx], market[idx]
    return {"size": o[:, 1], "depth": o[:, 3], "cancel_depth": o[:, 4], "size_100": o[:, 5],
            "spread": m[:, 4], "returns": np.concatenate([m[:, 7], m[:, 8]]),
            "vol_imb": np.concatenate([m[:, 0], m[:, 1]]), "abs_vol": np.concatenate([m[:, 2], m[:, 3]])}


def _finish_stats(samples):
    """mean / std (ddof=1) after winsorising at the [0.1%, 99.9%] quantiles (Deviation D7: ITCH
    stub quotes otherwise set the depth/spread scales); the bounds clip every input."""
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


_ST_COLS = tuple(f"{a}_{k}" for k in _STAT_KEYS for a in ("mean", "std", "lo", "hi"))


def _z(v, st, k, xp):
    lo, hi = st["lo_" + k], st["hi_" + k]
    if xp is np:
        v = np.clip(v, lo, hi)
    else:
        v = xp.minimum(xp.maximum(v, lo), hi)
    return (v - st["mean_" + k]) / st["std_" + k]


def normalize(orders, market, st, xp=np):
    """normalize_order_cgan + z_score_market_features + LOBDataset's /256, /128 (lines 58-59)."""
    o = orders.copy() if xp is np else orders.clone()
    mk = market.copy() if xp is np else market.clone()
    o[..., 1] = _z(o[..., 1], st, "size", xp)
    o[..., 3] = _z(o[..., 3], st, "depth", xp)
    o[..., 4] = _z(o[..., 4], st, "cancel_depth", xp)
    o[..., 5] = _z(o[..., 5], st, "size_100", xp)
    mk[..., 0] = _z(mk[..., 0], st, "vol_imb", xp)
    mk[..., 1] = _z(mk[..., 1], st, "vol_imb", xp)
    mk[..., 2] = _z(mk[..., 2], st, "abs_vol", xp)
    mk[..., 3] = _z(mk[..., 3], st, "abs_vol", xp)
    mk[..., 4] = _z(mk[..., 4], st, "spread", xp)
    mk[..., 5] = mk[..., 5] / 256
    mk[..., 6] = mk[..., 6] / 128
    mk[..., 7] = _z(mk[..., 7], st, "returns", xp)
    mk[..., 8] = _z(mk[..., 8], st, "returns", xp)
    return o, mk


def inference_market(books_after_last256, st):
    """WorldAgent._preprocess_market_features_for_cgan (WorldAgent.py:796-867) on the last 256
    book snapshots. Its order-sign-imbalance and return columns are pandas Series indexed 0..255
    assigned with .loc to a frame indexed 255..510, so index alignment leaves them NaN except at
    the single overlapping label (whose value is the Series' unfilled 0) and fillna(0) zeroes them:
    at inference those four inputs are 0 before the z-score (verified against the upstream function
    under pandas 2.2). Kept as upstream runs."""
    vi1, vi5, av1, av5, spread, _ = _book_feats(books_after_last256)
    z = np.zeros(len(vi1))
    mk = np.stack([vi1, vi5, av1, av5, spread, z, z, z, z], 1)
    mk = np.where(np.isnan(mk), 0.0, mk)
    for c, k in ((0, "vol_imb"), (1, "vol_imb"), (2, "abs_vol"), (3, "abs_vol"), (4, "spread"),
                 (7, "returns"), (8, "returns")):
        mk[:, c] = _z(mk[:, c], st, k, np)
    return mk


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
    tv, day, tok, out_dir, cap, seed = args
    try:
        r = np.asarray(tv.rows(day, tok))
        meta = tv.meta(day, tok)
        close_s = float(meta.get("close_s", 57600))
        t_s = r[:, 0] / 1e9
        sel = np.nonzero((t_s >= RTH_OPEN_S) & (t_s < close_s) & kept_mask(r[:, 1]))[0]
        if len(sel) < 2 * SEQ + 2:
            return None
        bk = _books_retry(tv, day, tok, sel)
        rr = r[sel]
        o, mk = cgan_features(rr[:, 0], rr[:, 1], rr[:, 3], rr[:, 4], rr[:, 5], bk)
        sums = _stat_samples(o, mk, seed=seed)
        if len(o) > cap:
            s0 = int(np.random.default_rng(seed).integers(0, len(o) - cap + 1))
            o, mk = o[s0:s0 + cap], mk[s0:s0 + cap]
        f = os.path.join(out_dir, f"{day}_{tok}.npz")
        np.savez(f, o=o.astype(np.float32), m=mk.astype(np.float32))
        return (day, tok, f, len(o), sums)
    except Exception as e:
        return ("ERR", day, tok, repr(e))


def _fork_map(fn, jobs, tmp_dir, nproc=None):
    """map() over forked workers (Pool would pickle `fn` by module name, which fails when the
    harness loads this file under a private module name)."""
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
    pdir = os.path.join(scratch, "prep")
    os.makedirs(pdir, exist_ok=True)
    jobs = [(train, d, tok, pdir, MAX_ROWS_PER_TICKER_DAY, seed * 100003 + i * 1009 + j)
            for i, d in enumerate(days) for j, tok in enumerate(train.tickers(d))]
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
    for x in ok:
        if x[1] not in sums:
            sums[x[1]] = [x[4]]
    stats = {t: _finish_stats(_cat_samples(sums[t])) for t in toks}
    out = {}
    for part, sel in (("train", [x for x in ok if x[0] != val_day]), ("val", [x for x in ok if x[0] == val_day])):
        n = sum(x[3] for x in sel)
        O = np.lib.format.open_memmap(os.path.join(scratch, f"{part}_o.npy"), "w+", np.float32, (n, LEN_ORDER_CGAN))
        M = np.lib.format.open_memmap(os.path.join(scratch, f"{part}_m.npy"), "w+", np.float32, (n, N_MKT))
        K = np.lib.format.open_memmap(os.path.join(scratch, f"{part}_k.npy"), "w+", np.int64, (n,))
        starts, pos = [], 0
        for _, tok, f, m, _ in sel:
            z = np.load(f)
            O[pos:pos + m] = z["o"]
            M[pos:pos + m] = z["m"]
            K[pos:pos + m] = tix[tok]
            starts.append(np.arange(pos, pos + m - SEQ + 1, dtype=np.int64))
            pos += m
            os.remove(f)
        O.flush(); M.flush(); K.flush()
        st = np.concatenate(starts) if starts else np.zeros(0, np.int64)
        np.save(os.path.join(scratch, f"{part}_starts.npy"), st)
        out[part] = (n, len(st))
    log(f"dataset: train rows {out['train'][0]} windows {out['train'][1]}; val day {val_day} rows "
        f"{out['val'][0]} windows {out['val'][1]}; tokens {len(toks)}")
    return {"tokens": toks, "stats": stats, "val_day": val_day}


def _torch_batch(torch, O, M, K, S, s, dev):
    w = s[:, None] + torch.arange(SEQ, device=dev)[None, :]
    st = S[K[s]]
    c = {name: st[:, i][:, None] for i, name in enumerate(_ST_COLS)}
    o, mk = normalize(O[w], M[w], c, xp=torch)
    return mk.contiguous(), o.contiguous()        # LOBDataset returns (market_state, orders)


# ----------------------------------------------------------------------------- training worker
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


def _save_ckpt(torch, eng, path, extra):
    tmp = path + ".tmp"
    with eng.ema.average_parameters():
        sd = {k: v.detach().cpu().clone() for k, v in eng.state_dict().items()}
    torch.save({"state_dict": sd, **extra}, tmp)
    os.replace(tmp, path)


def _train_worker(rank, world, scratch, ckpt_dir, seed, deadline_wall, reserve_s, status_dir):
    """GANEngine.training_step / validation_step / on_validation_epoch_end with run.py's Trainer
    (EarlyStopping patience 6 min_delta 0.005, val_check_interval 0.5). Checkpoint selection as
    world_agent_sim.py:215-227: the lowest value in the checkpoint name wins, where names carry the
    validation critic mean (every validation) or the critic loss (batch_idx == 8000)."""
    import torch
    log = _logger(os.path.join(status_dir, f"rank{rank}.log"))
    try:
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        if world > 1:
            import torch.distributed as dist
            dist.init_process_group("nccl", init_method="file://" + os.path.join(scratch, "ddp_init"),
                                    world_size=world, rank=rank)
        torch.manual_seed(seed + rank)
        np.random.seed((seed + rank) % (2**32))
        random.seed(seed + rank)
        torch.set_default_dtype(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = True      # main.py set_torch()
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        up = _up()
        cfg = _make_config(up)
        HP = up.cst.LearningHyperParameter
        bs = cfg.HYPER_PARAMETERS[HP.BATCH_SIZE]
        eng = up.GANEngine(cfg).to(dev)
        eng.train()
        opt_g, opt_d = (torch.optim.Adam(eng.generator.parameters(), lr=eng.lr),
                        torch.optim.Adam(eng.discriminator.parameters(), lr=eng.lr))
        sj = json.load(open(os.path.join(ckpt_dir, "stats.json")))
        S = torch.tensor([[sj["tokens"][t][c] for c in _ST_COLS] for t in sj["token_list"]],
                         dtype=torch.float32, device=dev)
        O = torch.from_numpy(np.load(os.path.join(scratch, "train_o.npy"))).to(dev)
        M = torch.from_numpy(np.load(os.path.join(scratch, "train_m.npy"))).to(dev)
        K = torch.from_numpy(np.load(os.path.join(scratch, "train_k.npy"))).to(dev)
        starts = np.load(os.path.join(scratch, "train_starts.npy"))
        vO = torch.from_numpy(np.load(os.path.join(scratch, "val_o.npy"))).to(dev)
        vM = torch.from_numpy(np.load(os.path.join(scratch, "val_m.npy"))).to(dev)
        vK = torch.from_numpy(np.load(os.path.join(scratch, "val_k.npy"))).to(dev)
        vst = np.load(os.path.join(scratch, "val_starts.npy"))
        vsel = np.sort(np.random.default_rng(seed + 7).choice(vst, size=min(len(vst), VAL_BATCHES * VAL_BATCH),
                                                              replace=False))[rank::world]
        per_rank = len(starts) // world
        steps_per_epoch = max(1, math.ceil(per_rank / bs))
        val_every = max(1, steps_per_epoch // 2)
        log(f"rank {rank}/{world}: windows {len(starts)} steps/epoch {steps_per_epoch} val every {val_every}")
        hdim = eng.generator_lstm_hidden_state_dim
        gen_params = list(eng.generator.parameters())
        disc_params = list(eng.discriminator.parameters())
        best_saved, es_best, wait, min_val = float("inf"), float("inf"), 0, float("inf")
        step, epoch, stop = 0, 0, False
        last_ck = time.time()
        t_start = time.time()

        def allreduce_grads(params):
            if world > 1:
                for p in params:
                    if p.grad is not None:
                        torch.distributed.all_reduce(p.grad)
                        p.grad /= world

        def maybe_save(value, tag):
            nonlocal best_saved
            if value < best_saved:
                best_saved = value
                if rank == 0:
                    _save_ckpt(torch, eng, os.path.join(ckpt_dir, "model.pt"),
                               {"value": value, "tag": tag, "step": step, "epoch": epoch})
                return True
            return False

        def validate():
            eng.eval()
            vals = []
            with torch.no_grad(), eng.ema.average_parameters():
                for i in range(0, len(vsel), VAL_BATCH):
                    s = torch.from_numpy(vsel[i:i + VAL_BATCH]).to(dev)
                    y, mo = _torch_batch(torch, vO, vM, vK, S, s, dev)
                    noise = torch.randn(y.shape[0], 1, hdim).type_as(y)
                    g = eng(noise, y)
                    mo = torch.cat([mo[:, 1:, :], g], dim=1)
                    vals.append(float(torch.mean(eng.discriminator(y, mo))))
            eng.train()
            v = torch.tensor([sum(vals), len(vals)], dtype=torch.float64, device=dev)
            if world > 1:
                torch.distributed.all_reduce(v)
            return float(v[0] / max(1.0, float(v[1])))

        def on_val(v):
            # gan_engine.py:200-213
            nonlocal min_val, es_best, wait
            if v < min_val:
                min_val = v
            else:
                opt_g.param_groups[0]["lr"] /= 1.5
                opt_d.param_groups[0]["lr"] /= 1.5
            saved = maybe_save(v, "val_ema")
            if v < es_best - 0.005:
                es_best, wait = v, 0
            else:
                wait += 1
            log(f"val step {step} epoch {epoch}: {v:.5f} saved {saved} lr {opt_g.param_groups[0]['lr']:.2e} es_wait {wait}")
            return wait >= 6

        while not stop:
            perm = np.random.default_rng(seed * 7919 + epoch).permutation(len(starts))[rank::world][:per_rank]
            for bi, i in enumerate(range(0, len(perm), bs)):
                s = torch.from_numpy(starts[perm[i:i + bs]]).to(dev)
                y, mo = _torch_batch(torch, O, M, K, S, s, dev)
                # ---- critic step (gan_engine.py:138-160): no toggle, so the generator also
                # receives (and keeps) gradients of the critic loss
                noise = torch.randn(y.shape[0], 1, hdim).type_as(y)
                g = eng.post_process_order(eng(noise, y))
                real = eng.discriminator(y, mo)
                fake = eng.discriminator(y, torch.cat([mo[:, :-1, :], g], dim=1))
                d_loss = -(real.mean() - fake.mean())
                d_loss.backward()
                allreduce_grads(gen_params + disc_params)
                opt_d.step()
                opt_d.zero_grad()
                with torch.no_grad():
                    for p in disc_params:
                        p.data.clamp_(-eng.c, eng.c)
                # ---- generator step (gan_engine.py:118-136): toggle_optimizer freezes the critic
                for p in disc_params:
                    p.requires_grad_(False)
                noise = torch.randn(y.shape[0], 1, hdim).type_as(y)
                g = eng.post_process_order(eng(noise, y))
                fake = eng.discriminator(y, torch.cat([mo[:, :-1, :], g], dim=1))
                g_loss = -fake.mean().view(-1)
                g_loss.backward()
                allreduce_grads(gen_params)
                opt_g.step()
                opt_g.zero_grad()
                for p in disc_params:
                    p.requires_grad_(True)
                eng.ema.update()
                step += 1
                if bi == CKPT_BATCH_IDX:
                    maybe_save(float(d_loss), "d_loss@8000")
                if step % 2000 == 0 and rank == 0:
                    log(f"step {step} d_loss {float(d_loss):.4f} g_loss {float(g_loss):.4f} "
                        f"{(time.time() - t_start) / step * 1e3:.1f} ms/step")
                if step % val_every == 0:
                    if on_val(validate()):
                        stop = True
                        break
                now = time.time()
                if rank == 0 and now - last_ck > CKPT_EVERY_S:
                    _save_ckpt(torch, eng, os.path.join(ckpt_dir, "latest.pt"), {"step": step, "epoch": epoch})
                    last_ck = now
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


# ----------------------------------------------------------------------------- stream state
def _p0_estimate(ctx):
    """Absolute anchor estimate from the context's coarse price features (used only for the
    returns statistics of a ticker without training data): the mid in ticks congruent to
    mid_mod_100 closest to 2**log2_mid_ticks."""
    c = 2.0 ** ctx.log2_mid_ticks
    k = round((c - ctx.mid_mod_100) / 100.0)
    m = max(1, int(k * 100 + ctx.mid_mod_100))
    return float(m * ctx.tick)


class _Stream:
    __slots__ = ("key", "ptr", "k_typ", "k_books", "t_wake", "last_bid", "last_ask", "norm",
                 "gamma")

    def __init__(self, ctx, stats, gamma_fit):
        self.key = ctx.key
        self.ptr = 0
        # speed only: session rows without books, and books only from the first row read below
        # (a ticker with training statistics); the whole-session books only for D4 (no training
        # data), whose statistics read every selected row's book. Same arrays as before.
        try:
            hr = np.asarray(ctx.history_rows())
            hb = None
        except AttributeError:  # an older Context without history_rows
            hr, hb = (np.asarray(x) for x in ctx.history())
        tabs = ctx.tod_s + hr[:, 0] / 1e9
        rth = tabs >= RTH_OPEN_S
        sel = np.nonzero(rth & kept_mask(hr[:, 1]))[0]
        if len(sel) < SEQ + 1:
            sel = np.nonzero(kept_mask(hr[:, 1]))[0]
        if hb is None and ctx.token not in stats:
            hr, hb = (np.asarray(x) for x in ctx.history())
        if ctx.token in stats:
            self.norm = stats[ctx.token]
        else:
            # Deviation D4: no training data for this ticker -> its own same-day statistics
            st = None
            if len(sel) >= SEQ + 64:
                o, mk = cgan_features(hr[sel, 0], hr[sel, 1], hr[sel, 3], hr[sel, 4], hr[sel, 5], hb[sel],
                                      price_offset=_p0_estimate(ctx))
                st = _finish_stats(_stat_samples(o, mk))
            self.norm = st if st is not None else _mean_stats(stats)
        tail = sel[-(SEQ + 8):]
        off = 0
        if hb is None:  # books from the first tail row to the cut (hb[-1] = the last pre-cut book)
            lo = int(tail[0]) if len(tail) else len(hr) - 1
            hr2, hb = (np.asarray(x) for x in ctx.history(-float(hr[lo, 0]) / 1e9 + 1e-6))
            off = len(hr) - len(hr2)
            if off > lo:  # rounding left the window short: the whole session
                hr2, hb = (np.asarray(x) for x in ctx.history())
                off = len(hr) - len(hr2)
        self.k_typ = list(hr[tail, 1])
        self.k_books = list(hb[tail - off])
        self.t_wake = 0
        b = hb[-1]
        self.last_bid = int(b[2]) if b[2] != BID_DUMMY else None
        self.last_ask = int(b[0]) if b[0] != ASK_DUMMY else None
        self.gamma = gamma_fit(hr, rth)

    def absorb(self, state):
        n = len(state.rows)
        if n <= self.ptr:
            return
        r = np.asarray(state.rows[self.ptr:n])
        b = np.asarray(state.books[self.ptr:n])
        for i in np.nonzero(kept_mask(r[:, 1]))[0]:
            self.k_typ.append(r[i, 1])
            self.k_books.append(b[i])
        self.ptr = n
        if len(self.k_books) > 4 * (SEQ + 8):
            self.k_typ = self.k_typ[-(SEQ + 8):]
            self.k_books = self.k_books[-(SEQ + 8):]


def _mean_stats(stats):
    keys = list(next(iter(stats.values())).keys())
    return {k: float(np.mean([v[k] for v in stats.values()])) for k in keys}


def _gamma_fit(hr, rth):
    """WorldAgent.py:151-157 on the events the market-replay phase would hold
    (_preprocess_events_for_market_replay, lines 739-763: drop types 5-7, then non-new rows of
    orders not added in the file), restricted to the pre-cut part of the day (Deviation D6)."""
    from scipy import stats as sst
    r = hr[rth]
    r = r[(r[:, 1] >= 1) & (r[:, 1] <= 4)]
    new_ids = set(r[r[:, 1] == 1, 2].tolist())
    keep = (r[:, 1] == 1) | np.array([x in new_ids for x in r[:, 2].tolist()], dtype=bool)
    r = r[keep]
    dt = np.diff(r[:, 0].astype(np.float64) / 1e9)
    dt = dt[dt > 0][-GAMMA_MAX_DIFFS:]
    if len(dt) < 10:
        return (1.0, 0.0, 0.01)
    return tuple(float(x) for x in sst.gamma.fit(dt))


# ----------------------------------------------------------------------------- generator
class Generator:
    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir
        self._model = None
        self._streams = {}
        self.stats = {"none_cancel_depth": 0, "none_depth": 0, "none_cancel": 0, "noop_zero": 0,
                      "rounds": 0, "calls": 0, "orders": 0}

    # -------------------------------------------------------------- fit
    def fit(self, train, meter, seed: int) -> None:
        t0 = time.time()
        deadline_wall = t0 + meter.remaining()
        ckpt_dir = meter.ckpt_dir or self.ckpt_dir
        scratch = os.path.join(meter.scratch_dir, "cgan")
        status = os.path.join(scratch, "status")
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(status, exist_ok=True)
        log = _logger(os.path.join(status, "fit.log"))
        np.random.seed(seed % (2**32))
        random.seed(seed)
        ds = _build_dataset(train, scratch, seed, log)
        json.dump({"token_list": ds["tokens"], "tokens": ds["stats"], "val_day": ds["val_day"]},
                  open(os.path.join(ckpt_dir, "stats.json"), "w"), indent=1)
        json.dump({"arm": "CGAN", "upstream": f"DeepMarket@{UPSTREAM_COMMIT}", "seed": seed},
                  open(os.path.join(ckpt_dir, "meta.json"), "w"))
        log(f"prep took {time.time() - t0:.0f}s")
        world = max(1, int(getattr(meter, "n_gpus", 1) or 1))
        reserve = 60.0 + 120.0 / world
        ok = self._run_ranks(world, scratch, ckpt_dir, seed, deadline_wall, reserve, status, log)
        if not ok and world > 1:
            log("multi-GPU training failed to start; falling back to one GPU")
            ok = self._run_ranks(1, scratch, ckpt_dir, seed, deadline_wall, reserve, status, log)
        if not ok:
            log("forked training failed; training in-process")
            _train_worker(0, 1, scratch, ckpt_dir, seed, deadline_wall, reserve, status)
        if not os.path.exists(os.path.join(ckpt_dir, "model.pt")) and os.path.exists(os.path.join(ckpt_dir, "latest.pt")):
            os.replace(os.path.join(ckpt_dir, "latest.pt"), os.path.join(ckpt_dir, "model.pt"))
        log(f"fit done in {time.time() - t0:.0f}s")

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
        return done or os.path.exists(os.path.join(ckpt_dir, "model.pt"))

    # -------------------------------------------------------------- sampling
    def _load(self):
        if self._model is not None:
            return
        import torch
        up = _up()
        cfg = _make_config(up)
        self._torch = torch
        eng = up.GANEngine(cfg)
        sd = torch.load(os.path.join(self.ckpt_dir, "model.pt"), map_location="cpu", weights_only=True)
        eng.load_state_dict(sd["state_dict"])
        eng = eng.to(up.cst.DEVICE)
        # load_from_checkpoint leaves the module in train mode (no .eval() in ABIDES/), so the
        # generator's BatchNorm layers normalise with the statistics of the batch, which upstream
        # always is one order: see _gen_forward.
        eng.train()
        for p in eng.parameters():
            p.requires_grad = False
        self._eng = eng
        self._dev = up.cst.DEVICE
        self._stats = json.load(open(os.path.join(self.ckpt_dir, "stats.json")))["tokens"]
        self._model = True

    def begin_cut(self, contexts) -> None:
        self._load()
        keep = {c.key for c in contexts}
        self._streams = {k: v for k, v in self._streams.items() if k in keep}

    def _gen_forward(self, noise, y):
        """Generator.forward (cgan.py:54-66) for a batch of independent streams. Upstream calls it
        with batch 1 in train mode, so each BatchNorm1d normalises one sample over its length with
        biased variance; F.instance_norm computes exactly that per sample, keeping the math of
        batch-1 calls while batching streams."""
        torch = self._torch
        F = torch.nn.functional
        from einops import rearrange
        gen = self._eng.generator
        _, hidden = gen.lstm(y)
        h_T, _ = hidden
        h_T = rearrange(h_T, 'l b h -> b l h')
        x = gen.fc_layers(torch.cat([h_T, noise], dim=1))
        for layer in gen.conv_layers:
            if isinstance(layer, torch.nn.BatchNorm1d):
                x = F.instance_norm(x, weight=layer.weight, bias=layer.bias, use_input_stats=True,
                                    eps=layer.eps)
            else:
                x = layer(x)
        return gen.tanh(x)

    def _postprocess(self, g, s: _Stream, top, l3, rng):
        """WorldAgent._postprocess_generated_gan (WorldAgent.py:360-489) in the relative frame;
        empty book levels are tested explicitly instead of ABIDES' price == 0."""
        from scipy import stats as sst
        n = s.norm
        offset = float(sst.gamma.rvs(*s.gamma, random_state=rng))
        direction = g[2]
        quantity_type = g[6]
        order_type = g[0] + 2
        if order_type == 3 or order_type == 2:
            order_type += 1
        depth = int(g[3] * n["std_depth"] + n["mean_depth"])
        cancel_depth = int(g[4] * n["std_cancel_depth"] + n["mean_cancel_depth"])
        if cancel_depth > 9:
            self.stats["none_cancel_depth"] += 1
            return None
        size_100 = g[5] * n["std_size_100"] + n["mean_size_100"]
        size = int(g[1] * n["std_size"] + n["mean_size"])
        if quantity_type == -1:
            size = int(size_100) * 100
        ask_p, bid_p = top[0::4], top[2::4]
        ask_ok, bid_ok = ask_p != ASK_DUMMY, bid_p != BID_DUMMY
        order_id, price = 0, 0
        if order_type == 1:
            if direction == 1:
                if bid_ok[0]:
                    s.last_bid = int(bid_p[0])
                price = (s.last_bid if s.last_bid is not None else 0) - depth * DEPTH_UNIT
                if bid_ok[-1] and price < bid_p[-1]:
                    self.stats["none_depth"] += 1
                    return None
            else:
                if ask_ok[0]:
                    s.last_ask = int(ask_p[0])
                price = (s.last_ask if s.last_ask is not None else 0) + depth * DEPTH_UNIT
                if ask_ok[-1] and price > ask_p[-1]:
                    self.stats["none_depth"] += 1
                    return None
        elif order_type == 3:
            if cancel_depth < -10:            # bid_side[cancel_depth] would raise IndexError upstream
                self.stats["none_cancel_depth"] += 1
                return None
            if direction == 1:
                if not bid_ok[0]:
                    self.stats["none_cancel"] += 1
                    return None
                s.last_bid = int(bid_p[0])
                price = int(bid_p[cancel_depth]) if bid_ok[cancel_depth] else None
                want = 1
            else:
                if not ask_ok[0]:
                    self.stats["none_cancel"] += 1
                    return None
                s.last_ask = int(ask_p[0])
                price = int(ask_p[cancel_depth]) if ask_ok[cancel_depth] else None
                want = -1
            order_id = _match_cancel(l3(), price, size, want)
            if order_id is None:
                self.stats["none_cancel"] += 1
                return None
        elif order_type == 4:
            price = ask_p[0] if direction == 1 else bid_p[0]
            order_id = 0
            direction = -direction
        return (offset, order_type, order_id, size, price, direction)

    def propose(self, states, max_rows, rng):
        self._load()
        torch = self._torch
        self.stats["calls"] += 1
        if not hasattr(rng, "integers"):
            rng = np.random.default_rng(int(rng.random() * 2**62))
        torch.manual_seed(int(rng.integers(0, 2**62)))
        out = [[] for _ in states]
        streams = []
        for st in states:
            s = self._streams.get(st.context.key)
            if s is None or len(st.rows) < s.ptr:
                s = _Stream(st.context, self._stats, _gamma_fit)
                self._streams[st.context.key] = s
            s.absorb(st)
            streams.append(s)
        tops = [st.book.top(10) for st in states]
        y_all = np.stack([inference_market(np.asarray(s.k_books[-SEQ:]), s.norm) for s in streams])
        hdim = self._eng.generator_lstm_hidden_state_dim
        live = list(range(len(states)))
        rounds = 0
        while live and rounds < MAX_RESAMPLE_ROUNDS:
            rounds += 1
            with torch.no_grad():
                y = torch.from_numpy(y_all[live].astype(np.float32)).to(self._dev)
                noise = torch.randn(len(live), 1, hdim).to(self._dev, torch.float32)
                g = self._eng.post_process_order(self._gen_forward(noise, y))
            g = g[:, 0, :].float().cpu().numpy()
            nxt = []
            for j, i in enumerate(live):
                s, st = streams[i], states[i]
                o = self._postprocess(g[j], s, tops[i], st.book.l3, rng)
                if o is None:
                    nxt.append(i)
                    continue
                a = self._place(o, s, st)
                if a is None:
                    nxt.append(i)
                    continue
                out[i].append(a)
            live = nxt
        self.stats["rounds"] += rounds
        return out

    def _place(self, o, s: _Stream, st):
        """WorldAgent.wakeup / placeOrder timing (WorldAgent.py:148-191, 225-272): consecutive
        generated orders are d_k + d_{k+1} + 2us apart (each offset is waited twice)."""
        A = _api().Action
        off, typ, oid, size, price, direction = o
        d_ns = int(round(off * 1e9))
        t_place = max(s.t_wake + d_ns + 1000, int(st.book.t))
        s.t_wake = t_place + d_ns + 1000
        self.stats["orders"] += 1
        q = int(size)
        if q <= 0:                         # placeOrder ignores quantity <= 0; time still passes
            self.stats["noop_zero"] += 1
            return None
        side = 1 if direction != -1 else -1
        if typ == 1:
            return A.limit(t_place, side, int(price), q)
        if typ == 3:
            return A.delete(t_place, int(oid))
        if typ == 4:
            return A.market(t_place, -side, q)
        return None


def _match_cancel(l3, price, size, want_side):
    """WorldAgent.py:442-453 / 465-475. `price` None = an empty level (ABIDES price 0, matched by
    nothing; the nearest order is then the lowest-priced one)."""
    if l3 is None or len(l3) == 0:
        return None
    l3 = np.asarray(l3)
    if price is not None:
        same = np.nonzero(l3[:, 2] == price)[0]
        if len(same):
            k = same[int(np.argmin(np.abs(l3[same, 3] - size)))]
            return int(l3[k, 0])
    if not np.any(l3[:, 1] == want_side):
        return None
    key_p = l3[:, 2].astype(np.float64) - (float(price) if price is not None else -1e18)
    key_q = np.abs(l3[:, 3].astype(np.float64) - float(size))
    k = int(np.lexsort((key_q, np.abs(key_p)))[0])
    return int(l3[k, 0])


_API = None


def _api():
    global _API
    if _API is None:
        from lobkit import api as _a
        _API = _a
    return _API
