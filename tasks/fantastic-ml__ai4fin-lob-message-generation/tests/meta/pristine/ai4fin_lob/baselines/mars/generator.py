"""MarS order model (Li et al., ICLR 2025, arXiv 2409.07486) as a generator arm.

Port of microsoft/MarS @ f04dd87a4d56342a6a2fc271cdb158fbacd83674 (MIT). The upstream checkout is
imported read-only from $LOB_UPSTREAM/mars:
  * model      market_simulation/models/order_model.py  OrderModel / OrderTokenizer (imported)
  * converters market_simulation/utils/bin_converter.py BinConverter (imported; refit on TrainView)
  * features   market_simulation/states/order_state.py  OrderInfo/OrderState (ported, vectorised)
  * sampler    market_simulation/rollout/order_model_serving.py -> OrderModel.sample (same math)
  * decoding   market_simulation/agents/background_agent.py + mlib/core/base_agent.py (ported)
Every deviation is listed in PROVENANCE.md next to this file.

One MarS token = one ORDER (type in {S, B, C} x 32 price-level bins x 32 volume bins x 16
inter-arrival bins = 49,152 classes) with the book after it folded into the same token.
LOBSTER rows <-> MarS orders (the representation map this port needs):
  * a type-1 row not absorbed below          -> B/S limit order at its price/size
  * a run of type-4 rows with the same t and resting side (+ the aggressor's type-1 remainder
    at the same t on the other side)           -> one marketable B/S order (MarS 'B'/'S' that
                                                 crosses; volume = fills + remainder)
  * a run of type-2/3 rows with the same t and price -> one C order (OrderState merges
    consecutive same-time same-price cancels, order_state.py:261-295)
  * type 5/6/7 rows are not orders in MarS (no hidden liquidity) and are dropped.
Generation maps back: B/S -> Action.limit (a marketable one emits its fills + remainder as the
engine rows above); C -> the MarS agent's cancel construction (closest resting price, orders in
time priority, base_agent.py:234-301) -> one Action.cancel per order touched.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import threading
import time

import numpy as np

NS = 1_000_000_000
ASK_DUMMY = 9999999999
BID_DUMMY = -9999999999

# --- constants diffed against upstream (see PROVENANCE.md) -------------------------------------
SEQ_LEN = 1024            # market_simulation/conf.py:38  OrderModel.seq_len
TOKEN_DIM = 15            # market_simulation/conf.py:39  OrderModel.token_dim
TEMPERATURE = 1.0         # market_simulation/conf.py:13  ModelServing.temperature
FP16_SERVING = True       # market_simulation/conf.py:20  ModelServing.fp16
# HF Don-Don/mars-order-10m/config.json (the default repo_id, conf.py:10)
MODEL_CFG = dict(emb_dim=64, num_layers=2, num_heads=2, num_bins_price_level=32,
                 num_bins_pred_order_volume=32, num_bins_order_interval=16,
                 num_max_orders=SEQ_LEN, dropout=0.1)
# bin counts of the released converters (Don-Don/mars-order-assets converters/*.zstd)
N_BINS = dict(price_level=32, order_volume=32, order_interval=16, lob_volume=32)
NUM_RATIO_SLOTS = 10      # order_state.py:43
NUM_LOB_VOLUMES = 10      # order_state.py:44
TIME_EMB_SPAN_S = 14400   # order_model.py:39 emb_time_to_open has 14400//5+1 rows
N_TYPES = 3               # ["S", "B", "C"], order_state.py:118
TYPE_S, TYPE_B, TYPE_C = 0, 1, 2
OPEN_S = 34200            # 09:30, session open (US)

# --- training recipe (no loop was released; paper App. B.3 + choices documented in PROVENANCE) --
TRAIN = dict(
    global_batch_seqs=4096,   # paper App. B.3: "sequence length 1024, batch size 4096"
    micro_batch=32,           # per-GPU micro-batch (memory), gradient accumulation fills the rest
    lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, grad_clip=1.0,
    warmup_steps=100, min_lr_frac=0.1,
    val_every_s=600.0, val_windows=512, val_frac=0.04,
    conv_values=1_000_000,    # BinConverter.init keeps 1M values (bin_converter.py:20)
    end_margin_s=150.0,
)

TRAIN.update(json.loads(os.environ.get("MARS_TRAIN_JSON", "{}")))  # dev-only overrides (smoke tests)

_UP = None


def _upstream():
    """Import OrderModel and BinConverter from the read-only upstream checkout."""
    global _UP
    if _UP is not None:
        return _UP
    root = os.path.join(os.environ.get("LOB_UPSTREAM", "/opt/upstream"), "mars")
    if root not in sys.path:
        sys.path.insert(0, root)
    import logging
    before = list(logging.getLogger().handlers)
    lvl = logging.getLogger().level
    from market_simulation.models.order_model import OrderModel  # noqa: E402
    from market_simulation.utils.bin_converter import BinConverter  # noqa: E402
    # market_simulation/__init__.py installs an INFO stdout handler on the root logger; undo it
    root_log = logging.getLogger()
    for h in list(root_log.handlers):
        if h not in before:
            root_log.removeHandler(h)
    root_log.setLevel(lvl)
    _UP = (OrderModel, BinConverter)
    return _UP


# ================================================================================ converters
class Conv:
    """Vectorised view of a fitted upstream BinConverter (bins, bin_values, bin_probs)."""

    def __init__(self, bins, values, probs):
        self.bins = np.asarray(bins, dtype=np.float64)
        self.num_bins = len(self.bins) - 1
        self.values = [np.asarray(v, dtype=np.float64) for v in values]
        self.probs = [np.asarray(p, dtype=np.float64) for p in probs]
        self._cum = [np.cumsum(p) for p in self.probs]

    @classmethod
    def from_upstream(cls, bc):
        return cls(bc.bins, bc.bin_values, bc.bin_probs)

    def index(self, v):
        """BinConverter.get_bin_index (bin_converter.py:87-95), vectorised."""
        i = np.digitize(np.asarray(v, dtype=np.float64), self.bins, right=True) - 1
        return np.clip(i, 0, self.num_bins - 1)

    def sample(self, idx, rng):
        """BinConverter.sample (bin_converter.py:77-85): a value drawn from the bin's top-100
        values with their empirical frequencies; vectorised, driven by `rng`."""
        idx = np.asarray(idx, dtype=np.int64)
        u = rng.random(len(idx))
        out = np.empty(len(idx), dtype=np.float64)
        for b in np.unique(idx):
            m = idx == b
            c = self._cum[b]
            j = np.minimum(np.searchsorted(c, u[m] * c[-1], side="right"), len(c) - 1)
            out[m] = self.values[b][j]
        return out

    def to_arrays(self, name):
        d = {f"{name}__bins": self.bins}
        lens = np.array([len(v) for v in self.values])
        d[f"{name}__lens"] = lens
        d[f"{name}__values"] = np.concatenate(self.values) if lens.sum() else np.zeros(0)
        d[f"{name}__probs"] = np.concatenate(self.probs) if lens.sum() else np.zeros(0)
        return d

    @classmethod
    def from_arrays(cls, z, name):
        lens = z[f"{name}__lens"]
        cut = np.cumsum(lens)[:-1]
        return cls(z[f"{name}__bins"], np.split(z[f"{name}__values"], cut),
                   np.split(z[f"{name}__probs"], cut))


CONV_NAMES = ("price_level", "order_volume", "order_interval", "lob_volume")


# ================================================================================ features
def mars_mid(ask0, bid0, tick):
    """LobSnapshot.mid_price (mlib/core/lob_snapshot.py:30-48): a valid tick at or below the mid;
    MarS hard-codes real_price_interval = 100 (one CNY cent), here the context's tick."""
    ask_ok = ask0 != ASK_DUMMY
    bid_ok = bid0 != BID_DUMMY
    both = ask_ok & bid_ok
    mid = np.where(both, bid0 + ((ask0 - bid0) // tick // 2) * tick,
                   np.where(ask_ok, ask0, np.where(bid_ok, bid0, 0)))
    return mid.astype(np.int64), (ask_ok | bid_ok)


def segment(t, typ, dr, price, gid):
    """Group kept LOBSTER rows (types 1-4) into MarS orders; returns segment start indices."""
    n = len(t)
    cont = np.zeros(n, dtype=bool)
    if n > 1:
        same = (gid[1:] == gid[:-1]) & (t[1:] == t[:-1])
        p4 = typ[:-1] == 4
        ex = p4 & (typ[1:] == 4) & (dr[1:] == dr[:-1])
        ab = (p4 & (typ[1:] == 1) & (dr[1:] == -dr[:-1])
              & np.where(dr[1:] > 0, price[1:] >= price[:-1], price[1:] <= price[:-1]))
        pc = (typ[:-1] == 2) | (typ[:-1] == 3)
        cc = pc & ((typ[1:] == 2) | (typ[1:] == 3)) & (price[1:] == price[:-1])
        cont[1:] = same & (ex | ab | cc)
    return np.flatnonzero(~cont)


def featurize_raw(t, typ, size, price, dr, gid, bb, ba, g_prev_t, g_open_px, g_open_t, g_scale,
                  g_tick, g_toff, chunk=1 << 18):
    """Per-order raw features (OrderInfo, order_state.py:46-104 / update_order_info :250-317).

    Rows are kept rows (types 1-4) of one or more streams `gid` in order; bb(i)/ba(i) return the
    top-10 books before/after rows i (callables, so a full day's books are only gathered at order
    boundaries, `chunk` orders at a time). g_* are per-gid arrays: time of the order preceding the first
    row (or a value < -2**62 for none), opening trade price/time, price scale used for the
    change-to-open feature, tick, and the time of the session's first order (OrderState.open_time).
    Returns a dict of per-order arrays (+ 'start', 'end' row indices, 'gid', 'valid')."""
    n = len(t)
    if n == 0:
        return None
    st = segment(t, typ, dr, price, gid)
    en = np.r_[st[1:] - 1, n - 1]
    m = len(st)
    sg = gid[st]
    tick = g_tick[sg]
    vol = np.add.reduceat(size, st)
    exv = np.add.reduceat(np.where(typ == 4, size, 0), st)
    ts = typ[st]
    kind = np.where(ts == 4, np.where(dr[st] < 0, TYPE_B, TYPE_S),
                    np.where(ts == 1, np.where(dr[st] > 0, TYPE_B, TYPE_S), TYPE_C))
    px = price[en]
    t_s = t[st]
    prev = np.empty(m, dtype=np.int64)
    prev[1:] = t_s[:-1]
    first = np.ones(m, dtype=bool)
    first[1:] = sg[1:] != sg[:-1]
    prev[first] = g_prev_t[sg[first]]
    has_prev = prev > -(2 ** 62)
    # (order.time - prev_order.time).total_seconds(): pandas Timedelta truncates to microseconds
    interval = np.where(has_prev, ((t_s - prev) // 1000) / 1e6, 0.0)
    parts = [_book_feats(bb(st[a:a + chunk]), ba(en[a:a + chunk]), px[a:a + chunk], vol[a:a + chunk],
                         tick[a:a + chunk]) for a in range(0, m, chunk)]
    mid0, ok0, mid1, ok1, vr, lob_raw = (np.concatenate([q[i] for q in parts]) for i in range(6))
    tr = np.where(kind == TYPE_C, 1.0, exv / np.maximum(vol, 1))
    # change of the (after-order) mid since the opening trade, in 1e-4 (update_order_info :256-258)
    pc = np.clip((mid1 - g_open_px[sg]) / g_scale[sg], -0.2, 0.2)
    pc = np.where(t_s >= g_open_t[sg], pc, 0.0)  # open_trans_price is None before the first trade
    chg = np.trunc(pc * 10000).astype(np.int64)
    # get_seconds_to_open (:174-183): int(total_seconds) since the first order of the session
    tsec = np.trunc(((t_s - g_toff[sg]) // 1000) / 1e6).astype(np.int64)
    return dict(start=st, end=en, gid=sg, kind=kind, price_rel=px - mid0, vol=vol,
                interval=interval, vr=vr, tr=tr, chg=chg, tsec=tsec, lob_raw=lob_raw,
                valid=ok0 & ok1 & has_prev, t=t_s)


def _book_feats(B0, B1, px, vol, tick):
    """Book-dependent parts of OrderInfo for a chunk of orders (B0 before, B1 after)."""
    B0 = np.asarray(B0, dtype=np.int64)
    B1 = np.asarray(B1, dtype=np.int64)
    m = len(px)
    mid0, ok0 = mars_mid(B0[:, 0], B0[:, 2], tick)
    mid1, ok1 = mars_mid(B1[:, 0], B1[:, 2], tick)
    # volume ratio vs the level of the book BEFORE the order (OrderInfo.get_volume_ratio)
    P = px[:, None]
    ea = B0[:, 0::4] == P
    eb = B0[:, 2::4] == P
    fa = ea.any(1)
    fb = eb.any(1)
    lv = np.where(fa, (B0[:, 1::4] * ea).sum(1), (B0[:, 3::4] * eb).sum(1))
    vr = np.where(fa | fb, vol / np.maximum(lv + vol, 1), 1.0)
    # LOB volume slots of the book AFTER the order (get_lob_volume_slots :233-248)
    lob_raw = np.zeros((m, NUM_LOB_VOLUMES), dtype=np.int64)
    off = NUM_LOB_VOLUMES // 2
    rr = np.arange(m)
    for pcol, dummy in ((0, ASK_DUMMY), (2, BID_DUMMY)):  # asks first, then bids (as upstream)
        for lvl in range(10):
            p = B1[:, 4 * lvl + pcol]
            v = B1[:, 4 * lvl + pcol + 1]
            s = (p - mid1) // tick + off
            ok = (p != dummy) & (s >= 0) & (s < NUM_LOB_VOLUMES) & (v > 0)
            lob_raw[rr[ok], s[ok]] = v[ok]
    return mid0, ok0, mid1, ok1, vr, lob_raw


def bin_features(raw, conv):
    """OrderInfo.to_vector (order_state.py:87-99) with get_order_index (:200-216)."""
    m = len(raw["kind"])
    out = np.zeros((m, TOKEN_DIM), dtype=np.int32)
    nb_p, nb_v, nb_i = N_BINS["price_level"], N_BINS["order_volume"], N_BINS["order_interval"]
    idx = (raw["kind"] * (nb_p * nb_v * nb_i)
           + conv["price_level"].index(raw["price_rel"]) * (nb_v * nb_i)
           + conv["order_volume"].index(raw["vol"]) * nb_i
           + conv["order_interval"].index(raw["interval"]))
    out[:, 0] = idx
    out[:, 1] = np.floor(raw["vr"] * 0.99 * NUM_RATIO_SLOTS)
    out[:, 2] = np.floor(raw["tr"] * 0.99 * NUM_RATIO_SLOTS)
    out[:, 3] = raw["chg"]
    out[:, 4] = raw["tsec"]
    lr = raw["lob_raw"]
    lb = conv["lob_volume"].index(lr) + 1
    out[:, 5:15] = np.where(lr > 0, lb, 0)
    return out


def clamp_window_time(w):
    """Re-base change-to-open (col 3) and time (col 4) on the window's first order, as
    OrderTokenizer.forward intends (order_model.py:52-53), and keep dt inside the time table
    (14400 // 5 + 1 rows, order_model.py:39,67).

    Upstream does the re-base in place with an aliased operand
    (`features[:, :, 3] -= features[:, 0, 3].unsqueeze(1)`): on CPU element 0 is zeroed first and
    nothing else is re-based; on CUDA 7/8 of the tokens are re-based (a race). Passing windows
    already re-based makes that upstream line an exact no-op (it subtracts the zero first entry),
    so the model sees the intended, device-independent relative features."""
    w[..., 3] -= w[..., :1, 3]
    w[..., 4] -= w[..., :1, 4]
    np.clip(w[..., 4], 0, TIME_EMB_SPAN_S, out=w[..., 4])
    return w


# ================================================================================ fit helpers
_TV = None  # TrainView for forked workers


def _day_arrays(day, tok):
    """Absolute-frame kept rows + books before/after for one ticker-day, plus per-day constants."""
    rows = np.asarray(_TV.rows(day, tok))
    for attempt in range(5):  # TrainView's size-capped book cache may evict a file under a sibling
        try:
            books = _TV.books(day, tok)
            break
        except FileNotFoundError:
            if attempt == 4:
                raise
            time.sleep(0.5 + random.random())
    meta = _TV.meta(day, tok)
    close_s = float(meta.get("close_s", 57600))
    typ = rows[:, 1]
    keep = np.flatnonzero((typ >= 1) & (typ <= 4))
    keep = keep[keep >= 1]
    if len(keep) < SEQ_LEN + 2:
        return None
    t = rows[:, 0]
    tr_idx = np.flatnonzero(((typ == 4) | (typ == 5)) & (t >= OPEN_S * NS))
    if len(tr_idx) == 0:
        return None
    open_px = int(rows[tr_idx[0], 4])
    open_t = int(t[tr_idx[0]])
    tick = int(meta.get("tick", 100))
    scale = float(tick * 2.0 ** round(math.log2(max(open_px, 1) / tick)))
    fo = keep[t[keep] >= OPEN_S * NS]
    first_t = int(t[fo[0]]) if len(fo) else OPEN_S * NS
    bb = lambda i, _b=books, _k=keep: _b[_k[i] - 1]
    ba = lambda i, _b=books, _k=keep: _b[_k[i]]
    r = rows[keep]
    return dict(t=r[:, 0].astype(np.int64), typ=r[:, 1].astype(np.int64), size=r[:, 3].astype(np.int64),
                price=r[:, 4].astype(np.int64), dr=r[:, 5].astype(np.int64), bb=bb, ba=ba,
                open_px=open_px, open_t=open_t, scale=scale, tick=tick, close_s=close_s, first_t=first_t)


def _raw_for_day(day, tok):
    a = _day_arrays(day, tok)
    if a is None:
        return None
    n = len(a["t"])
    g = np.zeros(n, dtype=np.int64)
    raw = featurize_raw(a["t"], a["typ"], a["size"], a["price"], a["dr"], g, a["bb"], a["ba"],
                        np.array([-(2 ** 63)]), np.array([a["open_px"]]), np.array([a["open_t"]]),
                        np.array([a["scale"]]), np.array([a["tick"]]), np.array([a["first_t"]]))
    sess = (raw["t"] >= OPEN_S * NS) & (raw["t"] < int(a["close_s"] * NS))
    keep = raw["valid"] & sess
    return {k: v[keep] for k, v in raw.items() if isinstance(v, np.ndarray) and len(v) == len(keep)}


def _sample_job(args):
    day, tok, frac, seed = args
    raw = _raw_for_day(day, tok)
    if raw is None:
        return None
    rng = np.random.default_rng(seed)
    m = len(raw["kind"])
    k = max(1, int(m * frac))
    i = rng.choice(m, size=min(k, m), replace=False)
    lr = raw["lob_raw"][i]
    return dict(price_rel=raw["price_rel"][i], vol=raw["vol"][i], interval=raw["interval"][i],
                lob=lr[lr > 0], n=m)


def _feat_job(args):
    day, tok, conv_path, out_path = args
    if os.path.exists(out_path):  # same converters (keyed dir) and same data: reuse
        return (out_path, int(np.load(out_path, mmap_mode="r").shape[0]))
    z = np.load(conv_path)
    conv = {k: Conv.from_arrays(z, k) for k in CONV_NAMES}
    raw = _raw_for_day(day, tok)
    if raw is None or len(raw["kind"]) < SEQ_LEN + 1:
        return None
    f = bin_features(raw, conv)
    tmp = out_path + ".tmp.npy"
    np.save(tmp, f)
    os.replace(tmp, out_path)
    return (out_path, int(len(f)))


def _fit_converters(samples, seed):
    _, BinConverter = _upstream()
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    cat = {k: np.concatenate([s[k] for s in samples if s is not None]) for k in
           ("price_rel", "vol", "interval", "lob")}
    rng = np.random.default_rng(seed)
    conv = {}
    src = dict(price_level="price_rel", order_volume="vol", order_interval="interval", lob_volume="lob")
    for name, key in src.items():
        v = cat[key]
        if len(v) > TRAIN["conv_values"]:
            v = rng.choice(v, size=TRAIN["conv_values"], replace=False)
        vals = [float(x) for x in v] if name == "order_interval" else [int(x) for x in v]
        bc = BinConverter.create_from_values(vals, num_bins=N_BINS[name])
        if name == "order_interval":
            # BinConverter keeps, per bin, the 100 most common values of a SORTED list
            # (bin_converter.py:26,71). MarS's intervals have 10 ms resolution, so a bin rarely has
            # more than 100 distinct values and the table is the bin's true distribution (only the
            # open last bin is clipped). ITCH intervals are microsecond-exact, so every value is
            # unique and the table became the 100 SMALLEST values of each bin: decoded inter-order
            # times were ~0.5x real with a perfect model. Same edges, tables rebuilt with upstream's
            # own method from the values at 2 significant digits (the same regime as upstream's data).
            bc._create_sample_probs(sorted(float(x) for x in _two_sig(np.asarray(v, dtype=np.float64))), 100)
        conv[name] = Conv.from_upstream(bc)
    return conv


def _two_sig(v):
    out = v.copy()
    nz = v > 0
    e = np.floor(np.log10(v[nz]))
    out[nz] = np.round(v[nz] / 10.0 ** (e - 1)) * 10.0 ** (e - 1)
    return out


def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ================================================================================ train worker
def _parent_watchdog(parent_pid):
    """Exit as soon as the fit process is gone (the trusted parent kills it at the cap)."""
    def run():
        while True:
            if os.getppid() != parent_pid:
                os._exit(3)
            time.sleep(2.0)
    threading.Thread(target=run, daemon=True).start()


def _train_entry(rank, world, port, cfg_path):
    """torch.multiprocessing (spawn) target: one DDP rank."""
    with open(cfg_path) as f:
        cfg = json.load(f)
    if os.getppid() != cfg["parent_pid"]:
        return
    _parent_watchdog(cfg["parent_pid"])
    out = os.open(os.path.join(cfg["log_dir"], f"worker{rank}.out"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(out, 1)
    os.dup2(out, 2)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), OMP_NUM_THREADS="2")
    _train_worker(cfg)


def _train_worker(cfg):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.set_num_threads(2)
    dev = torch.device("cuda", rank) if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    if world > 1:
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo", rank=rank, world_size=world)
    OrderModel, _ = _upstream()
    torch.manual_seed(cfg["seed"] + rank)
    model = OrderModel(**MODEL_CFG).to(dev)
    # OrderModel.forward never touches linear_head, the decoder's token embedding (it feeds
    # inputs_embeds) nor the tokenizer's emb_volume_ratio / emb_trans_ratio: they get no gradient.
    # Find every such parameter with one probe backward and freeze it (DDP needs all params used).
    probe = torch.zeros((1, SEQ_LEN, TOKEN_DIM), dtype=torch.int32, device=dev)
    model(probe).float().sum().backward()
    unused = [n_ for n_, p in model.named_parameters() if p.grad is None]
    print(json.dumps(dict(frozen_unused=unused)), flush=True)
    for n_, p in model.named_parameters():
        if p.grad is None:
            p.requires_grad_(False)
        p.grad = None
    ddp = model
    if world > 1:
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank] if dev.type == "cuda" else None)
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 and "emb" not in n_ else no_decay).append(p)
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=TRAIN["weight_decay"]),
                             dict(params=no_decay, weight_decay=0.0)],
                            lr=TRAIN["lr"], betas=TRAIN["betas"], eps=TRAIN["eps"],
                            fused=dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    files = cfg["files"]
    tr_files = [(p, n) for p, n, s in files if s == "train"]
    va_files = [(p, n) for p, n, s in files if s == "val"] or tr_files[:1]
    mm = {}

    def arr(p):
        a = mm.get(p)
        if a is None:
            a = mm[p] = np.load(p, mmap_mode="r")
        return a

    W = SEQ_LEN + 1
    tr_w = np.array([max(n - W + 1, 0) for _, n in tr_files], dtype=np.float64)
    tr_p = tr_w / tr_w.sum()
    rng = np.random.default_rng(cfg["seed"] * 1000 + rank)
    micro = TRAIN["micro_batch"]
    accum = max(1, TRAIN["global_batch_seqs"] // (micro * world))

    def make_batch(r, fl, probs, k):
        fi = r.choice(len(fl), size=k, p=probs)
        out = np.empty((k, W, TOKEN_DIM), dtype=np.int32)
        for j, i in enumerate(fi):
            p, n = fl[i]
            o = int(r.integers(0, n - W + 1))
            out[j] = arr(p)[o:o + W]
        return clamp_window_time(out)

    import queue
    q = queue.Queue(maxsize=8)
    stop_flag = [False]

    def producer():
        r = np.random.default_rng(cfg["seed"] * 7919 + rank)
        while not stop_flag[0]:
            b = torch.from_numpy(make_batch(r, tr_files, tr_p, micro))
            if dev.type == "cuda":
                b = b.pin_memory()
            q.put(b)

    for _ in range(3):
        threading.Thread(target=producer, daemon=True).start()

    # fixed validation windows, split across ranks
    vr = np.random.default_rng(12345)
    va_w = np.array([max(n - W + 1, 0) for _, n in va_files], dtype=np.float64)
    va_batch = make_batch(vr, va_files, va_w / va_w.sum(), TRAIN["val_windows"])
    va_mine = va_batch[rank::world]

    V = model.output_dim

    def loss_of(x):
        logits = ddp(x[:, :SEQ_LEN])
        tgt = x[:, 1:, 0].long()
        return F.cross_entropy(logits.float().reshape(-1, V), tgt.reshape(-1))

    def run_val():
        model.eval()
        tot = torch.zeros(2, device=dev, dtype=torch.float64)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            for i in range(0, len(va_mine), micro):
                x = torch.from_numpy(va_mine[i:i + micro]).to(dev)
                logits = model(x[:, :SEQ_LEN])
                l = F.cross_entropy(logits.float().reshape(-1, V), x[:, 1:, 0].long().reshape(-1), reduction="sum")
                tot[0] += l.double()
                tot[1] += x[:, 1:, 0].numel()
        if world > 1:
            dist.all_reduce(tot)
        model.train()
        return float(tot[0] / tot[1])

    def save(tag, extra):
        if rank != 0:
            return
        sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
        tmp = os.path.join(cfg["ckpt_dir"], f".{tag}.pt.tmp")
        torch.save(sd, tmp)
        os.replace(tmp, os.path.join(cfg["ckpt_dir"], f"{tag}.pt"))
        _atomic_json(os.path.join(cfg["ckpt_dir"], f"{tag}.json"), extra)

    deadline = cfg["deadline_wall"]
    t0 = time.time()
    span = max(deadline - t0, 1.0)
    step = 0
    best = float("inf")
    last_val = t0
    log = open(os.path.join(cfg["log_dir"], f"train_rank{rank}.log"), "a") if cfg.get("log_dir") else None
    model.train()
    tok_per_step = TRAIN["global_batch_seqs"] * SEQ_LEN
    while True:
        now = time.time()
        flags = torch.tensor([float(now >= deadline), float(now - last_val >= TRAIN["val_every_s"] or step == 10)],
                             device=dev)
        if world > 1:
            dist.broadcast(flags, 0)
        if flags[1] > 0 or flags[0] > 0:
            vl = run_val()
            last_val = time.time()
            info = dict(step=step, val_loss=vl, tokens=step * tok_per_step, elapsed_s=last_val - t0,
                        world=world, micro=micro, accum=accum)
            if log:
                log.write(json.dumps(info) + "\n")
                log.flush()
            if vl < best:
                best = vl
                save("best", info)
            save("last", info)
        if flags[0] > 0:
            break
        prog = min((time.time() - t0) / span, 1.0)
        lr = TRAIN["lr"] * min(1.0, (step + 1) / TRAIN["warmup_steps"]) * (
            TRAIN["min_lr_frac"] + (1 - TRAIN["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        ltot = 0.0
        for a in range(accum):
            x = q.get().to(dev, non_blocking=True)
            ctx = ddp.no_sync() if (world > 1 and a < accum - 1) else _nullctx()
            with ctx:
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    loss = loss_of(x) / accum
                scaler.scale(loss).backward()
            ltot += float(loss.detach())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad_clip"])
        scaler.step(opt)
        scaler.update()
        step += 1
        if log and step % 20 == 0:
            log.write(json.dumps(dict(step=step, loss=ltot, lr=lr, elapsed_s=time.time() - t0,
                                      tok_s=step * tok_per_step / (time.time() - t0))) + "\n")
            log.flush()
    stop_flag[0] = True
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ================================================================================ sampling state
PLACEHOLDER_ID = 1 << 40   # new-order ids before the engine's first id is known
ORDERS_PER_CALL = 64       # MarS orders generated per stream per propose call (all streams batched)
ROWS_PER_CALL = 32         # ... or until this many type 1-4 rows were gained in the call


def _row_action(r):
    """An accepted LOBSTER row as the engine action that reproduces it (ids are engine ids)."""
    t, ty, oid, sz, p, d = (int(x) for x in r[:6])
    if ty == 1:
        return ("LIMIT", t, d, p, sz)
    if ty == 2:
        return ("CANCEL", t, oid, sz)
    if ty == 3:
        return ("DELETE", t, oid)
    if ty == 4:
        return ("EXECUTE", t, oid, sz)
    return None


class _Stream:
    """Per-rollout state: finalised order features, the trailing (still extendable) rows, a local
    replica of the stream's engine (lobkit.lobengine, rebuilt from the context's L3 and kept in
    lock-step with the driver's engine: actions are deterministic), and the MarS agent clock."""

    def __init__(self, base, ctx):
        from lobkit.lobengine import Engine
        self.feats = base["feats"].copy()
        self.buf_rows = base["buf_rows"].copy()
        self.buf_ba = base["buf_ba"].copy()
        self.bb0 = base["bb0"].copy()
        self.prev_t = int(base["prev_t"])
        self.k = base["k"]
        self.eng = Engine.from_l3([tuple(int(v) for v in r) for r in np.asarray(ctx.l3).reshape(-1, 4)], t=0,
                                  tick=100, first_id=PLACEHOLDER_ID)
        self.eng.p0 = base["p0_est"]  # grid/positivity checks: P0 is a tick multiple (estimate)
        self.p0_lo, self.p0_hi = base["p0_lo"], base["p0_hi"]
        self.id_known = False
        self.n_drv = 0          # driver rows verified against this replica
        self.spec = []          # rows this replica emitted in the last call (not yet seen from the driver)
        self.clock = 0
        self.pending = []       # rows/books not yet folded into the features

    def replay(self, rows, books):
        """Bring a fresh replica up to the driver's accepted rows (rare resync path)."""
        news = [int(r[2]) for r in rows if int(r[1]) == 1]
        if news:
            self.eng.next_id = min(news)
            self.id_known = True
        for r in rows:
            a = _row_action(r)
            if a is None:
                continue
            if a[0] == "LIMIT":
                self.eng.next_id = int(r[2])
            self.eng.apply(a)
        if news:
            self.eng.next_id = max(news) + 1
        self.n_drv = len(rows)
        self.pending.append((np.asarray(rows, dtype=np.int64).reshape(-1, 6),
                             np.asarray(books, dtype=np.int64).reshape(-1, 40)))
        if self.eng.t < (int(rows[-1][0]) if len(rows) else 0):
            self.eng.t = int(rows[-1][0])


class Generator:
    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir
        self.model = None
        self.conv = None
        self.ctx_base = {}
        self.streams = {}
        self.dev = None
        self.stats = dict(calls=0, orders=0, steps=0, pad_windows=0, resyncs=0, local_rejects=0,
                          fwd_s=0.0, feat_s=0.0, act_s=0.0)

    # ------------------------------------------------------------------ fit
    def fit(self, train, meter, seed: int) -> None:
        global _TV
        t_start = time.monotonic()
        _TV = train
        if __name__ not in sys.modules:  # loaded via spec_from_file_location: let forked workers
            import types                  # resolve the pool's job functions by module name
            _m = types.ModuleType(__name__)
            _m.__dict__.update(globals())
            sys.modules[__name__] = _m
        os.makedirs(self.ckpt_dir, exist_ok=True)
        scratch = meter.scratch_dir
        feat_dir = os.path.join(scratch, "mars_feats")
        os.makedirs(feat_dir, exist_ok=True)
        log_dir = os.path.join(scratch, "mars_logs")
        os.makedirs(log_dir, exist_ok=True)
        logf = open(os.path.join(log_dir, "fit.log"), "a")

        def log(**kw):
            kw["t"] = round(time.monotonic() - t_start, 1)
            kw["remaining"] = round(meter.remaining(), 1)
            logf.write(json.dumps(kw) + "\n")
            logf.flush()

        pairs = [(d, tok) for d, _ in train.days() for tok in train.tickers(d)]
        rng = np.random.default_rng(seed)
        n_val = max(2, int(round(TRAIN["val_frac"] * len(pairs))))
        val_set = set(int(i) for i in rng.choice(len(pairs), size=min(n_val, len(pairs) - 1), replace=False))
        n_proc = max(1, min(int(os.environ.get("MARS_FIT_PROCS", "0")) or (os.cpu_count() or 8) - 2, 24))
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        # pass 1: converter values from a random quarter of the ticker-days
        sub = [pairs[i] for i in rng.permutation(len(pairs))[: max(4, len(pairs) // 4)]]
        jobs = [(d, tok, 0.05, seed * 1000 + i) for i, (d, tok) in enumerate(sub)]
        with ctx.Pool(n_proc) as pool:
            samples = pool.map(_sample_job, jobs, chunksize=1)
        log(stage="pass1", n=len(jobs), segs=int(sum(s["n"] for s in samples if s)))
        conv = _fit_converters(samples, seed)
        del samples
        za = {}
        for k in CONV_NAMES:
            za.update(conv[k].to_arrays(k))
        conv_path = os.path.join(self.ckpt_dir, "converters.npz")
        np.savez(conv_path + ".tmp.npz", **za)
        os.replace(conv_path + ".tmp.npz", conv_path)
        _atomic_json(os.path.join(self.ckpt_dir, "config.json"),
                     dict(model=MODEL_CFG, n_bins=N_BINS, train=TRAIN, seed=seed,
                          upstream="microsoft/MarS@f04dd87a4d56342a6a2fc271cdb158fbacd83674"))
        log(stage="converters")
        # pass 2: all ticker-days -> int32 [n, 15] order features
        import hashlib
        with open(conv_path, "rb") as f:
            feat_dir = os.path.join(feat_dir, hashlib.sha256(f.read()).hexdigest()[:12])
        os.makedirs(feat_dir, exist_ok=True)
        jobs = [(d, tok, conv_path, os.path.join(feat_dir, f"{d}__{tok}.npy")) for d, tok in pairs]
        with ctx.Pool(n_proc) as pool:
            res = pool.map(_feat_job, jobs, chunksize=1)
        files = []
        for i, r in enumerate(res):
            if r is not None:
                files.append((r[0], r[1], "val" if i in val_set else "train"))
        if not any(s == "train" for _, _, s in files):
            files = [(p, n, "train") for p, n, _ in files]
        log(stage="pass2", files=len(files), orders=int(sum(n for _, n, _ in files)),
            train_orders=int(sum(n for _, n, s in files if s == "train")))
        # DDP training in spawned child processes (daemonic, parent-pid watchdog, own deadline)
        n_gpu = max(1, int(getattr(meter, "n_gpus", 1) or 1))
        try:
            import torch
            if not torch.cuda.is_available():
                n_gpu = 1
            else:
                n_gpu = min(n_gpu, torch.cuda.device_count())
        except Exception:
            n_gpu = 1
        n_gpu = int(os.environ.get("MARS_WORLD", n_gpu))  # dev-only: e.g. 2 CPU ranks over gloo
        deadline_wall = time.time() + meter.remaining() - TRAIN["end_margin_s"]
        cfg = dict(files=files, ckpt_dir=self.ckpt_dir, seed=int(seed), deadline_wall=deadline_wall,
                   parent_pid=os.getpid(), log_dir=log_dir)
        cfg_path = os.path.join(scratch, "mars_train_cfg.json")
        _atomic_json(cfg_path, cfg)
        port = 29500 + (os.getpid() % 2000)
        # spawn pickles the target by module name: make this file importable under its own stem
        # in the children (spawn hands them our sys.path) and point the target at that name
        here = os.path.dirname(os.path.abspath(__file__))
        stem = os.path.splitext(os.path.basename(__file__))[0]
        import torch.multiprocessing as tmp
        if sys.modules.get(stem) not in (None, sys.modules[__name__]):
            # an unrelated module owns the stem: fork instead (no pickling; this process has not
            # initialised CUDA, it only counted devices)
            mctx = tmp.get_context("fork")
        else:
            sys.modules[stem] = sys.modules[__name__]
            _train_entry.__module__ = stem
            if here not in sys.path:
                sys.path.insert(0, here)
            mctx = tmp.get_context("spawn")
        procs = []
        for r in range(n_gpu):
            p = mctx.Process(target=_train_entry, args=(r, n_gpu, port, cfg_path), daemon=True)
            p.start()
            procs.append(p)
        log(stage="train_start", n_gpu=n_gpu, deadline_in=round(deadline_wall - time.time(), 1))
        while any(p.is_alive() for p in procs):
            if meter.remaining() < 30:
                for p in procs:
                    p.kill()
                break
            time.sleep(5)
        log(stage="train_end", codes=[p.exitcode for p in procs])
        for p in procs:
            if p.is_alive():
                p.kill()

    # ------------------------------------------------------------------ sampling
    def _load(self):
        if self.model is not None:
            return
        import torch
        OrderModel, _ = _upstream()
        z = np.load(os.path.join(self.ckpt_dir, "converters.npz"))
        self.conv = {k: Conv.from_arrays(z, k) for k in CONV_NAMES}
        path = os.path.join(self.ckpt_dir, "best.pt")
        if not os.path.exists(path):
            path = os.path.join(self.ckpt_dir, "last.pt")
        m = OrderModel(**MODEL_CFG)
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        if FP16_SERVING and self.dev.type == "cuda":
            m = m.half()
        self.model = m.to(self.dev).eval()

    def _ctx_constants(self, ctx, hrows):
        t_cut = int(round(ctx.tod_s * NS))
        tr = np.flatnonzero(((hrows[:, 1] == 4) | (hrows[:, 1] == 5)) & (hrows[:, 0] + t_cut >= OPEN_S * NS))
        if len(tr):
            open_px, open_t = int(hrows[tr[0], 4]), int(hrows[tr[0], 0])
        else:  # no trade since the open in the history: open_trans_price stays None (feature 0)
            open_px, open_t = 0, 2 ** 62
        scale = float(ctx.tick * 2.0 ** ctx.log2_mid_ticks)
        fo = np.flatnonzero((hrows[:, 1] >= 1) & (hrows[:, 1] <= 4) & (hrows[:, 0] + t_cut >= OPEN_S * NS))
        first_t = int(hrows[fo[0], 0]) if len(fo) else OPEN_S * NS - t_cut
        return dict(open_px=open_px, open_t=open_t, scale=scale, tick=int(ctx.tick), toff=first_t)

    def begin_cut(self, contexts) -> None:
        self._load()
        todo = [c for c in contexts if c.key not in self.ctx_base]
        t0 = time.time()
        for c in todo:
            # rows since 09:29:59 hold the opening trade and the session's first order; the whole
            # day is fetched only when that window has too few orders for one 1,024-order window
            since_open = max(c.tod_s - OPEN_S + 1.0, 1.0)
            hrows = np.asarray(c.history_rows(since_open), dtype=np.int64)
            whole = None
            nk = int(np.sum((hrows[:, 1] >= 1) & (hrows[:, 1] <= 4)))
            if nk < 2 * SEQ_LEN + 8:
                hrows, whole = np.asarray(c.history_rows(), dtype=np.int64), True
            k = self._ctx_constants(c, hrows)
            keep = np.flatnonzero((hrows[:, 1] >= 1) & (hrows[:, 1] <= 4))
            keep = keep[keep >= 1]
            tail = 3 * SEQ_LEN
            # books only from the first row the features read (speed only: the same books as the
            # whole-window rebuild, without materialising a book for every earlier row)
            hb, off = np.zeros((0, 40), np.int64), len(hrows)
            while True:
                sel = keep[-tail:]
                lo = int(sel[0]) - 1 if len(sel) else len(hrows)
                if lo < off:
                    hr2, hb = c.history(-float(hrows[lo, 0]) / 1e9 + 1e-6)
                    off = len(hrows) - len(hr2)
                    if off > lo:  # rounding left the window short: the full window
                        hr2, hb = c.history(None if whole else since_open)
                        off = len(hrows) - len(hr2)
                    hb = np.asarray(hb)
                g = np.zeros(len(sel), dtype=np.int64)
                r = hrows[sel]
                raw = featurize_raw(r[:, 0], r[:, 1], r[:, 3], r[:, 4], r[:, 5], g,
                                    lambda i, _s=sel, _o=off, _b=hb: _b[_s[i] - 1 - _o],
                                    lambda i, _s=sel, _o=off, _b=hb: _b[_s[i] - _o],
                                    np.array([-(2 ** 63)]), np.array([k["open_px"]]), np.array([k["open_t"]]),
                                    np.array([k["scale"]]), np.array([k["tick"]]), np.array([k["toff"]]))
                ok = raw["valid"]
                if ok.sum() >= SEQ_LEN + 1 or len(sel) == len(keep):
                    break
                tail *= 2
            f = bin_features(raw, self.conv)
            ls = raw["start"][-1]
            p0_est = int(round(c.tick * 2.0 ** c.log2_mid_ticks / c.tick)) * c.tick
            # bounds on the hidden anchor P0 (log2_mid_ticks is rounded): prices whose absolute
            # positivity the replica cannot decide end the stream's call (the driver decides)
            p0_lo = int(c.tick * 2.0 ** (c.log2_mid_ticks - 0.5))
            p0_hi = int(c.tick * 2.0 ** (c.log2_mid_ticks + 0.5)) + c.tick
            self.ctx_base[c.key] = dict(
                feats=f[:-1][ok[:-1]][-(SEQ_LEN + 64):],
                buf_rows=r[ls:, :6].copy(), buf_ba=np.asarray(hb[sel[ls:] - off], dtype=np.int64),
                bb0=np.asarray(hb[sel[ls] - 1 - off], dtype=np.int64),
                prev_t=int(raw["t"][-2]) if len(raw["t"]) > 1 else -(2 ** 63), k=k, p0_est=p0_est, p0_lo=p0_lo, p0_hi=p0_hi)
        self.stats["feat_s"] += time.time() - t0

    def _stream_for(self, st):
        """The stream's state, verified against the rows the driver's engine accepted."""
        s = self.streams.get(id(st))
        ctx = st.context
        if s is None or s.k is not self.ctx_base.get(ctx.key, {}).get("k"):
            if ctx.key not in self.ctx_base:
                self.begin_cut([ctx])
            s = self.streams[id(st)] = _Stream(self.ctx_base[ctx.key], ctx)
        rows = np.asarray(st.rows, dtype=np.int64).reshape(-1, 6)
        new = rows[s.n_drv:]
        spec = np.asarray(s.spec, dtype=np.int64).reshape(-1, 6)
        if len(new) == len(spec) and (len(new) == 0 or np.array_equal(new, spec)):
            s.n_drv = len(rows)
            s.spec = []
            return s
        # the driver's engine and the replica disagree (first engine id learnt, or a reject the
        # replica did not predict): rebuild from the context and the driver's rows
        self.stats["resyncs"] += 1
        s = self.streams[id(st)] = _Stream(self.ctx_base[ctx.key], ctx)
        s.replay(rows, np.asarray(st.books, dtype=np.int64).reshape(-1, 40))
        s.clock = int(rows[-1][0]) if len(rows) else 0
        return s

    def _windows(self, strs):
        """Fold each stream's pending rows into its order features (batched featurize over all
        streams) and return the 1,024-order model windows, latest order last."""
        G = len(strs)
        cat_rows, cat_ba, cat_bb, cat_g = [], [], [], []
        for g, s in enumerate(strs):
            for rr, bk in s.pending:
                kp = (rr[:, 1] >= 1) & (rr[:, 1] <= 4)
                if kp.any():
                    s.buf_rows = np.concatenate([s.buf_rows, rr[kp]])
                    s.buf_ba = np.concatenate([s.buf_ba, bk[kp]])
            s.pending = []
            rr = s.buf_rows
            bb = np.concatenate([s.bb0[None], s.buf_ba[:-1]]) if len(rr) else np.zeros((0, 40), np.int64)
            cat_rows.append(rr)
            cat_ba.append(s.buf_ba)
            cat_bb.append(bb)
            cat_g.append(np.full(len(rr), g, dtype=np.int64))
        R = np.concatenate(cat_rows)
        BB, BA = np.concatenate(cat_bb), np.concatenate(cat_ba)
        K = [s.k for s in strs]
        raw = featurize_raw(R[:, 0], R[:, 1], R[:, 3], R[:, 4], R[:, 5], np.concatenate(cat_g),
                            lambda i: BB[i], lambda i: BA[i],
                            np.array([s.prev_t for s in strs], dtype=np.int64),
                            np.array([k["open_px"] for k in K], dtype=np.int64),
                            np.array([k["open_t"] for k in K], dtype=np.int64),
                            np.array([k["scale"] for k in K], dtype=np.float64),
                            np.array([k["tick"] for k in K], dtype=np.int64),
                            np.array([k["toff"] for k in K], dtype=np.int64))
        F_ = bin_features(raw, self.conv)
        sg = raw["gid"]
        bounds = np.searchsorted(sg, np.arange(G + 1))
        offs = np.concatenate([[0], np.cumsum([len(r) for r in cat_rows])])
        windows = np.empty((G, SEQ_LEN, TOKEN_DIM), dtype=np.int32)
        for g, s in enumerate(strs):
            a, b = bounds[g], bounds[g + 1]
            if b - a >= 2:  # all but the last order are final: fold them in, keep the last open
                s.feats = np.concatenate([s.feats, F_[a:b - 1]])[-(SEQ_LEN + 64):]
                ls = raw["start"][b - 1] - offs[g]
                s.bb0 = s.buf_ba[ls - 1].copy()
                s.prev_t = int(raw["t"][b - 2])
                s.buf_rows = s.buf_rows[ls:]
                s.buf_ba = s.buf_ba[ls:]
            tail = F_[b - 1:b] if b > a else np.zeros((0, TOKEN_DIM), np.int32)
            w = np.concatenate([s.feats[-(SEQ_LEN - len(tail)):], tail])
            if len(w) < SEQ_LEN:  # fewer than 1,024 orders since 04:00: repeat the first one
                self.stats["pad_windows"] += 1
                w = np.concatenate([np.repeat(w[:1], SEQ_LEN - len(w), 0), w])
            windows[g] = w
        return clamp_window_time(windows)

    def _sample(self, windows, rng):
        """OrderModel.sample (order_model.py:158-165) as OrderModelServing.batch_inference calls it
        (fp16, temperature 1, use_cache=False); only the last position's logits are materialised
        (logits_to_keep=1: the same numbers as logits[:, -1, :])."""
        import torch
        G = len(windows)
        idx = np.empty(G, dtype=np.int64)
        gen = torch.Generator(device=self.dev)
        gen.manual_seed(int(rng.integers(1 << 62)))
        mb = int(os.environ.get("MARS_SAMPLE_BATCH", "512"))
        with torch.no_grad():
            for i in range(0, G, mb):
                x = torch.from_numpy(windows[i:i + mb]).to(self.dev)
                tokens = self.model.tokenize(x)
                out = self.model.decoder(inputs_embeds=tokens, use_cache=False, logits_to_keep=1)
                logits = out.logits[:, -1, :] / TEMPERATURE
                probs = torch.nn.functional.softmax(logits, dim=1)
                idx[i:i + mb] = torch.multinomial(probs, 1, replacement=True, generator=gen)[:, 0].cpu().numpy()
        return idx

    def propose(self, states, max_rows, rng):
        from lobkit.api import Action
        self._load()
        if not isinstance(rng, np.random.Generator):
            rng = np.random.default_rng(rng)
        strs = [self._stream_for(st) for st in states]
        G = len(states)
        cap = ACTION_CAP_FACTOR * max(int(max_rows), 1)
        out = [[] for _ in range(G)]
        gained = np.zeros(G, dtype=np.int64)
        need = np.array([max(st.target - st.n_new, 0) for st in states])
        quota = np.minimum(need, ROWS_PER_CALL)
        live = np.ones(G, dtype=bool)
        nb_p, nb_v, nb_i = N_BINS["price_level"], N_BINS["order_volume"], N_BINS["order_interval"]
        for step in range(ORDERS_PER_CALL):
            act = np.flatnonzero(live)
            if not len(act):
                break
            t0 = time.time()
            sub = [strs[g] for g in act]
            windows = self._windows(sub)
            t1 = time.time()
            idx = self._sample(windows, rng)
            t2 = time.time()
            # decode (BackgroundAgent.get_action, background_agent.py:72-91)
            kind = idx // (nb_p * nb_v * nb_i)
            dt = np.rint(self.conv["order_interval"].sample(idx % nb_i, rng) * NS).astype(np.int64)
            dp = np.rint(self.conv["price_level"].sample((idx % (nb_p * nb_v * nb_i)) // (nb_v * nb_i), rng)).astype(np.int64)
            dv = np.rint(self.conv["order_volume"].sample((idx % (nb_v * nb_i)) // nb_i, rng)).astype(np.int64)
            for j, g in enumerate(act):
                s = strs[g]
                e = s.eng
                bb_, ba_ = e.best_bid(), e.best_ask()
                if bb_ is None or ba_ is None:  # cannot happen in a strict engine; stay safe
                    live[g] = False
                    continue
                mid = bb_ + ((ba_ - bb_) // s.k["tick"] // 2) * s.k["tick"]  # LobSnapshot.mid_price
                t_new = max(s.clock + max(int(dt[j]), 0), e.t)
                s.clock = t_new
                price = int(mid) + int(dp[j])
                vol = max(int(dv[j]), 1)
                if kind[j] == TYPE_C:
                    acts = self._cancel(s, t_new, price, vol, rng, cap - len(out[g]))
                else:
                    acts = [Action.limit(t_new, 1 if kind[j] == TYPE_B else -1, price, vol)]
                # the replica cannot tell whether the driver accepts a price near zero (P0 hidden)
                stop = kind[j] != TYPE_C and -s.p0_hi < price <= -s.p0_lo
                for a in acts:
                    rows, why = e.apply(_ENGINE_TUPLE(a))
                    out[g].append(a)
                    if why is not None:
                        self.stats["local_rejects"] += 1
                        continue
                    if rows:
                        bk = e.top(10)
                        rows = [tuple(int(v) for v in r) for r in rows]
                        s.spec.extend(rows)
                        s.pending.append((np.array(rows, dtype=np.int64), np.repeat(bk[None], len(rows), 0)))
                        gained[g] += sum(1 for r in rows if 1 <= r[1] <= 4)
                        if not s.id_known and any(r[1] == 1 for r in rows):
                            stop = True  # the engine's id for this new order is unknown until the driver replies
                self.stats["orders"] += 1
                if (stop or gained[g] >= quota[g] or len(out[g]) >= cap):
                    live[g] = False
            self.stats["steps"] += 1
            self.stats["feat_s"] += t1 - t0
            self.stats["fwd_s"] += t2 - t1
            self.stats["act_s"] += time.time() - t2
        self.stats["calls"] += 1
        return out

    def _cancel(self, s, t, price, vol, rng, budget):
        """BaseAgent._construct_valid_cancel_orders (base_agent.py:252-301): the closest price
        holding resting orders (ties broken at random, :234-250), then its orders in time priority
        until `vol` is used up. Every resting order counts as the agent's own (MarS's init agent
        replays the session, so all book orders belong to the background agent)."""
        from lobkit.api import Action
        e = s.eng
        ps = np.array(e.bids.prices + e.asks.prices, dtype=np.int64)
        if not len(ps) or budget <= 0:
            return []
        d = np.abs(ps - price)
        best = np.flatnonzero(d == d.min())
        p = int(ps[best[int(rng.integers(len(best)))]])
        q = (e.bids if p in e.bids.queues else e.asks).queues[p]
        if not CANCEL_SPLIT:
            # one row per predicted cancel (MarS tokenises one order event per
            # token, App. B.2.1, and trains on one-row ITCH cancels): keep the snap and the FIFO
            # head, cancel min(vol, its size). `mars-split` (MARS_CANCEL_SPLIT=1) keeps upstream's
            # simulator glue, which spills a C token over several orders.
            oid = next(iter(q))
            return [Action.cancel(t, oid, min(e.orders[oid][2], vol))]
        acts = []
        left = vol
        for oid in list(q.keys()):
            if left <= 0 or len(acts) >= budget:
                break
            n = min(e.orders[oid][2], left)
            left -= n
            acts.append(Action.cancel(t, oid, n))
        return acts


ACTION_CAP_FACTOR = 4
CANCEL_SPLIT = os.environ.get("MARS_CANCEL_SPLIT", "0") == "1"


def _ENGINE_TUPLE(a):
    """Action -> lobengine tuple (as lobkit.driver._to_engine)."""
    k = a.kind
    if k == "LIMIT":
        return (k, a.t, a.side, a.price, a.size)
    if k == "CANCEL":
        return (k, a.t, a.order_id, a.size)
    raise ValueError(k)

